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
import { EvenOddSatelliteBrain } from '@/lib/even-odd-satellite-brain';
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
  takeProfit?: number;
  stopLoss?: number;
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
  satelliteInfluence: 0,
  satelliteTag: '',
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
  takeProfit,
  stopLoss,
  isRunning,
  onStop,
  pipSize = 2,
  currency = 'USD',
}: UseEvenOddBotParams) {
  const { recordContract } = useSessionStats();
  const brainRef = useRef<EvenOddAIBrain | null>(null);
  if (!brainRef.current) brainRef.current = new EvenOddAIBrain(symbol ?? undefined);
  const satelliteRef = useRef<EvenOddSatelliteBrain | null>(null);
  if (!satelliteRef.current) satelliteRef.current = new EvenOddSatelliteBrain();

  const [decision, setDecision] = useState<EvenOddDecision>(EMPTY_DECISION);
  const [satelliteTicks, setSatelliteTicks] = useState(0);
  const [satelliteError, setSatelliteError] = useState<string | null>(null);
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
  const rateLimitUntilRef = useRef(0);
  const rateLimitToastShownRef = useRef(false);
  const isRunningRef = useRef(isRunning);
  const sessionProfitRef = useRef(0);
  const protectedStopStatusRef = useRef<string | null>(null);
  const executionIdRef = useRef(0);
  const mountedRef = useRef(true);
  const executeRef = useRef<(aiDecision: EvenOddDecision) => Promise<void>>(async () => undefined);
  const resetBrain = useCallback(() => {
    satelliteRef.current?.resetMemory();
    brainRef.current?.resetMemory();
    setSatelliteTicks(0);
    setSatelliteError(null);
    setDecision(EMPTY_DECISION);
  }, []);
  const stop = useCallback(() => {
    isRunningRef.current = false;
  }, []);
  const stopForProtection = useCallback((message: string) => {
    isRunningRef.current = false;
    stepRef.current = 0;
    stakeRef.current = roundStake(baseStake);
    setMartingaleStep(0);
    setCurrentStake(stakeRef.current);
    protectedStopStatusRef.current = message;
    setStatus(message);
    onStop?.();
  }, [baseStake, onStop]);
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
    const satellite = satelliteRef.current;
    const brain = brainRef.current;
    if (!satellite || !brain || !ws || !isConnected || !symbol) {
      satellite?.stop();
      setSatelliteTicks(0);
      return;
    }
    brain.setSymbol(symbol);
    satellite.start(ws, symbol, pipSize, {
      onAtlas: (atlas) => {
        brain.ingestSatelliteAtlas(atlas);
        setSatelliteError(null);
      },
      onCount: setSatelliteTicks,
      onError: setSatelliteError,
    });
    return () => satellite.stop();
  }, [isConnected, pipSize, symbol, ws]);

  useEffect(() => {
    const started = isRunning && !isRunningRef.current;
    isRunningRef.current = isRunning;
    if (started) {
      sessionProfitRef.current = 0;
      protectedStopStatusRef.current = null;
      setStatus('Scanning (Waiting for ticks...)');
    } else if (!isRunning) {
      if (protectedStopStatusRef.current) {
        setStatus(protectedStopStatusRef.current);
        protectedStopStatusRef.current = null;
      } else {
        setStatus('Idle — Tap ATM to start');
      }
    }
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
    tradeDuration: number,
    safetyTimeoutMs: number,
  ): Promise<OpenPosition> => {
    if (terminal(initialContract) &&
      (initialContract as OpenPosition).contract_id === contractId) return initialContract as OpenPosition;

    return new Promise((resolve, reject) => {
      let subscription: { unsubscribe: () => Promise<void> } | null = null;
      let finished = false;
      let timeout: ReturnType<typeof setTimeout>;
      let fallback: ReturnType<typeof setTimeout>;
      let fallbackInterval: ReturnType<typeof setInterval> | null = null;

      const cleanup = () => {
        clearTimeout(timeout);
        clearTimeout(fallback);
        if (fallbackInterval) clearInterval(fallbackInterval);
        if (subscription) void subscription.unsubscribe();
      };
      const finish = (contract: OpenPosition) => {
        if (finished) return;
        finished = true;
        cleanup();
        resolve(contract);
      };

      timeout = setTimeout(async () => {
        if (finished) return;
        try {
          const response = await socket.send<{ proposal_open_contract?: unknown }>({
            proposal_open_contract: 1,
            contract_id: contractId,
          });
          const contract = response.proposal_open_contract;
          if (contract && terminal(contract) && contract.contract_id === contractId) {
            finish(contract);
          }
        } catch {
          // Keep the settlement timeout as the reported error if the final check fails.
        }
        if (finished) return;
        finished = true;
        cleanup();
        reject(new Error(
          `Contract ${contractId} did not settle within ${Math.ceil(safetyTimeoutMs / 1_000)} seconds`,
        ));
      }, safetyTimeoutMs);

      const pollSettlement = () => {
        void socket.send<{ proposal_open_contract?: unknown }>({
          proposal_open_contract: 1,
          contract_id: contractId,
        }).then((response) => {
          const contract = response.proposal_open_contract;
          if (contract && terminal(contract) && contract.contract_id === contractId) finish(contract);
        }).catch(() => undefined);
      };
      fallback = setTimeout(() => {
        pollSettlement();
        fallbackInterval = setInterval(pollSettlement, 2_000);
      }, Math.max(2_500, Math.round(tradeDuration * 2_200 + 1_000)));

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
    if (!ws || !isConnected || !symbol || busyRef.current || !isRunningRef.current) return;
    if (Date.now() < rateLimitUntilRef.current) {
      setLastSkipReason('Entry paused during the Deriv rate-limit cooldown.');
      setStatus('Skip: Deriv rate-limit cooldown');
      return;
    }
    rateLimitUntilRef.current = 0;
    rateLimitToastShownRef.current = false;
    busyRef.current = true;
    const executionId = ++executionIdRef.current;
    const tradeDuration = Number.isFinite(duration) ? Math.max(1, Math.floor(duration)) : 1;
    const safetyTimeoutMs = Math.max(18_000, Math.round(tradeDuration * 3_500 + 8_000));
    const safetyTimeout = setTimeout(() => {
      if (executionIdRef.current !== executionId) return;
      executionIdRef.current++;
      busyRef.current = false;
      if (mountedRef.current && isRunningRef.current) {
        setError(
          `Even/Odd trade exceeded the ${Math.ceil(safetyTimeoutMs / 1_000)}-second safety timeout.`,
        );
      }
    }, safetyTimeoutMs);

    try {
      setLastSkipReason(null);
      if (stopLoss && stopLoss > 0) {
        const remainingBudget = Math.abs(stopLoss) + sessionProfitRef.current;
        const maxStake = Math.floor(remainingBudget * 100) / 100;
        if (maxStake < 0.35) {
          stopForProtection('Stop Loss budget below $0.35 — bot stopped.');
          return;
        }
        if (stakeRef.current > maxStake) {
          stakeRef.current = maxStake;
          setCurrentStake(stakeRef.current);
        }
      }
      const stake = roundStake(stakeRef.current);
      const tradeCurrency = currency.trim() || 'USD';
      if (!isRunningRef.current) return;
      const contractType = aiDecision.side;
      setStatus(`Buying ${contractType} @ $${stake.toFixed(2)}...`);
      const proposalResponse = await ws.send<ProposalResponse>({
        proposal: 1,
        amount: stake,
        basis: 'stake',
        contract_type: contractType,
        underlying_symbol: symbol,
        duration: tradeDuration,
        duration_unit: 't',
        currency: tradeCurrency,
      });
      if (executionIdRef.current !== executionId) return;
      const proposal = proposalResponse.proposal;
      if (!proposal.id || !Number.isFinite(proposal.ask_price) || proposal.ask_price <= 0 ||
        !Number.isFinite(proposal.payout) || proposal.payout <= 0) {
        throw new Error(`Deriv returned incomplete ${contractType} proposal data.`);
      }
      cachedPayoutRatioRef.current = clampPayoutRatio(proposal.payout / proposal.ask_price);

      const buy = await ws.send<BuyResponse>({
        buy: proposal.id,
        price: stake,
      });
      if (executionIdRef.current !== executionId) return;
      if (!buy.buy) throw new Error(`Deriv could not buy ${contractType}.`);

      setError(null);
      setStatus(`Monitoring ${contractType} contract...`);
      clearTimeout(safetyTimeout);
      const settlement = await waitForSettlement(
        ws,
        buy.buy.contract_id,
        buy.buy,
        tradeDuration,
        safetyTimeoutMs,
      );
      if (executionIdRef.current !== executionId) return;

      recordContract(settlement);
      const won = settlement.status === 'won'
        || (!settlement.status || settlement.status === 'open'
          ? Number(settlement.profit ?? 0) > 0
          : false);
      brainRef.current?.recordTradeOutcome(contractType, won);
      setTradeCount((count) => count + 1);
      const contractProfit = Number(settlement.profit ?? 0);
      if (Number.isFinite(contractProfit)) {
        sessionProfitRef.current += contractProfit;
      }

      if (takeProfit && takeProfit > 0 && sessionProfitRef.current >= takeProfit) {
        stopForProtection(`Take Profit reached (+$${sessionProfitRef.current.toFixed(2)})!`);
        return;
      }
      if (stopLoss && stopLoss > 0 &&
        sessionProfitRef.current <= -Math.abs(stopLoss)) {
        stopForProtection(`Stop Loss triggered (-$${Math.abs(sessionProfitRef.current).toFixed(2)})!`);
        return;
      }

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
      if (stopLoss && stopLoss > 0) {
        const remainingBudget = Math.abs(stopLoss) + sessionProfitRef.current;
        const maxStake = Math.floor(remainingBudget * 100) / 100;
        if (maxStake < 0.35) {
          stopForProtection('Stop Loss budget below $0.35 — bot stopped.');
          return;
        }
        stakeRef.current = Math.min(stakeRef.current, maxStake);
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
    onStop,
    recordRequestError,
    recordContract,
    stopForProtection,
    stopLoss,
    takeProfit,
    symbol,
    waitForSettlement,
    ws,
  ]);

  useEffect(() => {
    executeRef.current = executeTrade;
  }, [executeTrade]);

  useEffect(() => {
    cachedPayoutRatioRef.current = DEFAULT_PAYOUT_RATIO;
  }, [duration, symbol]);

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
    satelliteTicks,
    satelliteError,
    satelliteTag: decision.satelliteTag,
    resetBrain,
    isRunning,
    stop,
    regime: decision.regime as EvenOddRegime,
    side: decision.side,
  };
}
