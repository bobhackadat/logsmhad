'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { isDerivApiError } from '@deriv/core';
import type {
  BuyResponse,
  DerivWS,
  ProposalResponse,
  Tick,
  TicksHistoryResponse,
} from '@deriv/core';
import { getLastDigit } from '@/lib/digit-stats';
import { EvenOddAIBrain } from '@/lib/even-odd-ai-brain';
import type {
  EvenOddDecision,
  EvenOddRegime,
  EvenOddSide,
  EvenOddTick,
} from '@/lib/even-odd-ai-brain';
import { useSessionStats } from './use-session-stats';
import type { OpenPosition } from './use-open-positions';

export interface UseEvenOddBotParams {
  ws: DerivWS | null;
  isConnected: boolean;
  symbol: string | null;
  baseStake?: number;
  duration?: number;
  martingaleMultiplier?: number;
  maxMartingaleSteps?: number;
  isRunning: boolean;
  onStop?: (reason?: string) => void;
  pipSize?: number;
  currency?: string;
}

export const roundStake = (value: number): number =>
  Math.max(0.35, Math.round(value * 100) / 100);

const DEFAULT_PAYOUT_RATIO = 1.95;
const MIN_PAYOUT_RATIO = 1.85;
const MAX_PAYOUT_RATIO = 2.10;

function clampPayoutRatio(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_PAYOUT_RATIO;
  return Math.min(MAX_PAYOUT_RATIO, Math.max(MIN_PAYOUT_RATIO, value));
}

const EMPTY_DECISION: EvenOddDecision = {
  side: 'DIGITEVEN',
  confidence: 0,
  calibratedProb: 0,
  rawProb: 0,
  agreeingAgents: 0,
  evenProb: 0.5,
  oddProb: 0.5,
  regime: 'HIGH_ENTROPY_CHAOS',
  shouldTrade: false,
  activeTraps: [],
  ticksTrained: 0,
  livePayout: 0,
  martingaleStep: 0,
  featureVector: [],
};

function toEvenOddTick(tick: Tick, pipSize: number): EvenOddTick {
  return {
    digit: getLastDigit(tick.quote, tick.pip_size ?? pipSize),
    quote: tick.quote,
    epoch: tick.epoch,
  };
}

function terminal(contract: unknown): contract is OpenPosition {
  if (!contract || typeof contract !== 'object') return false;
  const value = contract as Record<string, unknown>;
  return value.is_sold === 1 || value.status === 'won' || value.status === 'lost';
}

function apiError(error: unknown): string {
  if (isDerivApiError(error)) return error.message || error.code || 'Deriv request failed';
  return error instanceof Error ? error.message : 'Even/Odd bot failed';
}

export function useEvenOddBot({
  ws,
  isConnected,
  symbol,
  baseStake = 1,
  duration = 1,
  martingaleMultiplier = 2.1,
  maxMartingaleSteps = 4,
  isRunning,
  onStop,
  pipSize = 2,
  currency = 'USD',
}: UseEvenOddBotParams) {
  const { recordContract } = useSessionStats();
  const brainRef = useRef<EvenOddAIBrain | null>(null);
  if (!brainRef.current) brainRef.current = new EvenOddAIBrain(symbol ?? undefined);

  const [decision, setDecision] = useState<EvenOddDecision>(EMPTY_DECISION);
  const [currentTick, setCurrentTick] = useState<Tick | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastSkipReason, setLastSkipReason] = useState<string | null>(null);
  const [martingaleStep, setMartingaleStep] = useState(0);
  const [currentStake, setCurrentStake] = useState(roundStake(baseStake));
  const [tradeCount, setTradeCount] = useState(0);
  const [status, setStatus] = useState('Idle — Tap ATM to start');

  const stepRef = useRef(0);
  const stakeRef = useRef(roundStake(baseStake));
  const busyRef = useRef(false);
  const cachedPayoutRatioRef = useRef(DEFAULT_PAYOUT_RATIO);
  const payoutConfigRef = useRef({ symbol, duration });
  const lastPayoutRefreshAtRef = useRef(0);
  const proposalInFlightRef = useRef(false);
  const rateLimitUntilRef = useRef(0);
  const rateLimitToastShownRef = useRef(false);
  const isRunningRef = useRef(isRunning);
  const executionIdRef = useRef(0);
  const mountedRef = useRef(true);
  const executeRef = useRef<(aiDecision: EvenOddDecision) => Promise<void>>(async () => undefined);
  const stop = useCallback(() => {
    isRunningRef.current = false;
  }, []);
  const recordRequestError = useCallback((requestError: unknown) => {
    const message = apiError(requestError);
    const rateLimitText = isDerivApiError(requestError)
      ? `${requestError.code} ${requestError.message}`
      : message;
    if (/ratelimit|rate[\s_-]*limit/i.test(rateLimitText)) {
      rateLimitUntilRef.current = Math.max(rateLimitUntilRef.current, Date.now() + 10_000);
      if (!rateLimitToastShownRef.current) {
        rateLimitToastShownRef.current = true;
        setError(message);
      }
      return;
    }
    setError(message);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    isRunningRef.current = isRunning;
    setStatus(isRunning ? 'Scanning (Waiting for ticks...)' : 'Idle — Tap ATM to start');
  }, [isRunning]);

  useEffect(() => {
    stepRef.current = 0;
    stakeRef.current = roundStake(baseStake);
    setMartingaleStep(0);
    setCurrentStake(stakeRef.current);
  }, [baseStake]);

  const waitForSettlement = useCallback(async (
    socket: DerivWS,
    contractId: number,
    initialContract: unknown,
  ): Promise<OpenPosition> => {
    if (terminal(initialContract) &&
      (initialContract as OpenPosition).contract_id === contractId) return initialContract as OpenPosition;

    return new Promise((resolve, reject) => {
      let subscription: { unsubscribe: () => Promise<void> } | null = null;
      let finished = false;
      let timeout: ReturnType<typeof setTimeout>;
      let fallback: ReturnType<typeof setTimeout>;

      const cleanup = () => {
        clearTimeout(timeout);
        clearTimeout(fallback);
        if (subscription) void subscription.unsubscribe();
      };
      const finish = (contract: OpenPosition) => {
        if (finished) return;
        finished = true;
        cleanup();
        resolve(contract);
      };

      timeout = setTimeout(() => {
        if (finished) return;
        finished = true;
        cleanup();
        reject(new Error(`Contract ${contractId} did not settle within 12 seconds`));
      }, 12_000);

      fallback = setTimeout(() => {
        void socket.send<{ proposal_open_contract?: unknown }>({
          proposal_open_contract: 1,
          contract_id: contractId,
        }).then((response) => {
          const contract = response.proposal_open_contract;
          if (contract && terminal(contract) && contract.contract_id === contractId) finish(contract);
        }).catch(() => undefined);
      }, 1500);

      socket.subscribe(
        { proposal_open_contract: 1, contract_id: contractId, subscribe: 1 },
        (data) => {
          const contract = data.proposal_open_contract;
          if (contract && terminal(contract) && (contract as OpenPosition).contract_id === contractId) {
            finish(contract as OpenPosition);
          }
        },
      ).then((created) => {
        subscription = created;
        if (finished) void subscription.unsubscribe();
      }).catch(() => undefined);
    });
  }, []);

  const executeTrade = useCallback(async (aiDecision: EvenOddDecision) => {
    if (!aiDecision.shouldTrade) {
      setLastSkipReason(aiDecision.activeTraps.length
        ? `Entry blocked: ${aiDecision.activeTraps.join(', ')}`
        : 'Entry blocked by the payout guard or conformal consensus.');
      return;
    }
    if (!ws || !isConnected || !symbol || busyRef.current || proposalInFlightRef.current
      || !isRunningRef.current) return;
    if (Date.now() < rateLimitUntilRef.current) {
      setLastSkipReason('Entry paused during the Deriv rate-limit cooldown.');
      setStatus('Skip: Deriv rate-limit cooldown');
      return;
    }
    rateLimitUntilRef.current = 0;
    rateLimitToastShownRef.current = false;
    busyRef.current = true;
    const executionId = ++executionIdRef.current;
    const safetyTimeout = setTimeout(() => {
      if (executionIdRef.current !== executionId) return;
      executionIdRef.current++;
      busyRef.current = false;
      if (mountedRef.current && isRunningRef.current) {
        setError('Even/Odd trade exceeded the 12-second safety timeout.');
      }
    }, 12_000);

    try {
      setLastSkipReason(null);
      const stake = roundStake(stakeRef.current);
      if (!isRunningRef.current) return;
      const contractType = aiDecision.side;
      setStatus(`Buying ${contractType} @ $${stake.toFixed(2)}...`);
      const buy = await ws.send<BuyResponse>({
        buy: 1,
        price: stake,
        parameters: {
          amount: stake,
          basis: 'stake',
          contract_type: contractType,
          currency,
          duration,
          duration_unit: 't',
          symbol,
        },
      });
      if (executionIdRef.current !== executionId) return;
      if (!buy.buy) throw new Error(`Deriv could not buy ${contractType}.`);

      setError(null);
      setStatus(`Monitoring ${contractType} contract...`);
      const settlement = await waitForSettlement(ws, buy.buy.contract_id, buy.buy);
      if (executionIdRef.current !== executionId) return;

      recordContract(settlement);
      const won = settlement.status === 'won'
        || (!settlement.status || settlement.status === 'open'
          ? Number(settlement.profit ?? 0) > 0
          : false);
      brainRef.current?.recordTradeOutcome(contractType, won);
      setTradeCount((count) => count + 1);

      if (won) {
        stepRef.current = 0;
        stakeRef.current = roundStake(baseStake);
      } else {
        stepRef.current += 1;
        const maxSteps = Number.isFinite(maxMartingaleSteps)
          ? Math.max(0, Math.floor(maxMartingaleSteps))
          : 4;
        if (stepRef.current <= maxSteps) {
          stakeRef.current = roundStake(stakeRef.current * martingaleMultiplier);
        } else {
          stepRef.current = 0;
          stakeRef.current = roundStake(baseStake);
        }
      }
      setMartingaleStep(stepRef.current);
      setCurrentStake(stakeRef.current);
    } catch (tradeError) {
      if (mountedRef.current && executionIdRef.current === executionId) {
        recordRequestError(tradeError);
      }
    } finally {
      clearTimeout(safetyTimeout);
      if (executionIdRef.current === executionId) busyRef.current = false;
    }
  }, [
    baseStake,
    currency,
    duration,
    isConnected,
    maxMartingaleSteps,
    martingaleMultiplier,
    recordRequestError,
    recordContract,
    symbol,
    waitForSettlement,
    ws,
  ]);

  useEffect(() => {
    executeRef.current = executeTrade;
  }, [executeTrade]);

  useEffect(() => {
    if (!ws || !isConnected || !symbol || !isRunning) return;

    if (payoutConfigRef.current.symbol !== symbol ||
      payoutConfigRef.current.duration !== duration) {
      cachedPayoutRatioRef.current = DEFAULT_PAYOUT_RATIO;
      payoutConfigRef.current = { symbol, duration };
    }

    const socket = ws;
    let disposed = false;
    let refreshTimeout: ReturnType<typeof setTimeout>;

    const scheduleRefresh = (delay: number) => {
      refreshTimeout = setTimeout(() => { void refreshPayoutRatio(); }, delay);
    };

    const refreshPayoutRatio = async () => {
      if (disposed) return;
      const nextAllowedAt = Math.max(
        lastPayoutRefreshAtRef.current + 15_000,
        rateLimitUntilRef.current,
      );
      if (Date.now() < nextAllowedAt) {
        scheduleRefresh(nextAllowedAt - Date.now());
        return;
      }
      if (busyRef.current || proposalInFlightRef.current) {
        scheduleRefresh(250);
        return;
      }

      rateLimitUntilRef.current = 0;
      rateLimitToastShownRef.current = false;
      proposalInFlightRef.current = true;
      lastPayoutRefreshAtRef.current = Date.now();
      try {
        const response = await socket.send<ProposalResponse>({
          proposal: 1,
          amount: roundStake(stakeRef.current),
          basis: 'stake',
          contract_type: 'DIGITEVEN',
          underlying_symbol: symbol,
          duration,
          duration_unit: 't',
          currency,
        });
        if (disposed) return;
        const { ask_price: askPrice, payout } = response.proposal;
        if (!Number.isFinite(askPrice) || askPrice <= 0 ||
          !Number.isFinite(payout) || payout <= 0) {
          throw new Error('Deriv returned incomplete Even/Odd proposal data.');
        }
        cachedPayoutRatioRef.current = clampPayoutRatio(payout / askPrice);
      } catch (proposalError) {
        if (!disposed) recordRequestError(proposalError);
      } finally {
        proposalInFlightRef.current = false;
        if (!disposed) scheduleRefresh(15_000);
      }
    };

    void refreshPayoutRatio();
    return () => {
      disposed = true;
      clearTimeout(refreshTimeout);
    };
  }, [currency, duration, isConnected, isRunning, recordRequestError, symbol, ws]);

  useEffect(() => {
    if (!ws || !isConnected || !symbol) {
      setDecision(EMPTY_DECISION);
      setCurrentTick(null);
      return;
    }

    const socket = ws;
    const brain = brainRef.current;
    if (!brain) return;
    brain.setSymbol(symbol);
    setDecision(EMPTY_DECISION);
    setCurrentTick(null);
    setError(null);
    let disposed = false;
    let bootstrapped = false;
    const queuedTicks: Tick[] = [];
    let tickUnsubscribe: (() => Promise<void>) | null = null;
    const dedupe = new Set<string>();

    const handleTick = (tick: Tick) => {
      if (disposed || tick.symbol !== symbol) return;
      if (!bootstrapped) {
        if (!isRunningRef.current) {
          queuedTicks.push(tick);
          if (queuedTicks.length > 500) queuedTicks.shift();
          return;
        }
        brain.bootstrap([]);
        bootstrapped = true;
        queuedTicks.push(tick);
        queuedTicks.sort((a, b) => a.epoch - b.epoch).forEach(handleTick);
        queuedTicks.length = 0;
        return;
      }
      const key = `${tick.epoch}:${tick.quote}`;
      if (dedupe.has(key)) return;
      dedupe.add(key);
      if (dedupe.size > 1000) dedupe.clear();
      const aiTick = toEvenOddTick(tick, pipSize);
      setCurrentTick(tick);
      cachedPayoutRatioRef.current = clampPayoutRatio(cachedPayoutRatioRef.current);
      const next = brain.onTick(aiTick, cachedPayoutRatioRef.current, stepRef.current);
      setDecision(next);
      if (isRunningRef.current && !busyRef.current) {
        const trapLabels: Record<string, string> = {
          EXPECTED_VALUE_GUARD: 'Low Expected Value',
          CONFORMAL_CONSENSUS: 'Low Agent Consensus',
          MATRIX_PROFILE_ANOMALY: 'Matrix-Profile Anomaly',
          FALSE_BREAKOUT_PARITY_TRAP: 'False Breakout',
          HIGH_ENTROPY_CHAOS: 'High Chaos',
        };
        const trap = next.shouldTrade ? undefined : next.activeTraps[0];
        setStatus(trap
          ? `Skip: ${trapLabels[trap] ?? trap}`
          : `Scanning (Ticks: ${next.ticksTrained} | Next: ${next.side === 'DIGITEVEN' ? 'EVEN' : 'ODD'} ${(next.calibratedProb * 100).toFixed(1)}% | ${next.agreeingAgents}/15 agents)`);
      }
      if (isRunningRef.current) {
        void executeRef.current(next);
      }
    };

    const unsubscribeMessages = socket.onMessage((data) => {
      if (data.msg_type !== 'tick') return;
      const tick = data.tick as Tick | undefined;
      if (tick) handleTick(tick);
    });

    socket.send<TicksHistoryResponse>({
      ticks_history: symbol,
      count: 500,
      end: 'latest',
      style: 'ticks',
    }).then((response) => {
      if (disposed || bootstrapped) return;
      const prices = response.history?.prices ?? [];
      const times = response.history?.times ?? [];
      const history: EvenOddTick[] = prices.map((quote, index) => ({
        digit: getLastDigit(quote, pipSize),
        quote,
        epoch: times[index] ?? 0,
      }));
      brain.bootstrap(history);
      for (const item of history) dedupe.add(`${item.epoch}:${item.quote}`);
      bootstrapped = true;
      queuedTicks.sort((a, b) => a.epoch - b.epoch).forEach(handleTick);
      queuedTicks.length = 0;
    }).catch((historyError: unknown) => {
      if (disposed) return;
      setError(`Historical tick bootstrap failed: ${apiError(historyError)}`);
      if (!bootstrapped) {
        brain.bootstrap([]);
        bootstrapped = true;
        queuedTicks.sort((a, b) => a.epoch - b.epoch).forEach(handleTick);
        queuedTicks.length = 0;
      }
    });

    socket.subscribe({ ticks: symbol }, () => undefined).then((subscription) => {
      if (disposed) void subscription.unsubscribe();
      else tickUnsubscribe = subscription.unsubscribe;
    }).catch((subscriptionError: unknown) => {
      if (disposed) return;
      if (isDerivApiError(subscriptionError) && subscriptionError.code === 'AlreadySubscribed') return;
      setError(`Live tick subscription failed: ${apiError(subscriptionError)}`);
    });

    return () => {
      disposed = true;
      unsubscribeMessages();
      if (tickUnsubscribe) void tickUnsubscribe();
    };
  }, [isConnected, pipSize, symbol, ws]);

  return {
    decision,
    currentTick,
    error,
    lastSkipReason,
    martingaleStep,
    currentStake,
    tradeCount,
    status,
    isRunning,
    stop,
    regime: decision.regime as EvenOddRegime,
    side: decision.side,
  };
}
