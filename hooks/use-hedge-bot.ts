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
import { useSessionStats } from './use-session-stats';
import type { OpenPosition } from './use-open-positions';
import { getLastDigit } from '@/lib/digit-stats';
import { HedgeAIBrain } from '@/lib/hedge-ai-brain';
import type { HedgeDecision, HedgeRegime, HedgeTick } from '@/lib/hedge-ai-brain';

export type HedgeCycleOutcome = 'DOUBLE_WIN' | 'EDGE_HEDGE';

export interface HedgeCycleLog {
  id: string;
  cycleNumber: number;
  digit: number;
  outcome: HedgeCycleOutcome;
  netProfit: number;
  confidence: number;
  timestamp: number;
}

export interface UseHedgeBotParams {
  ws: DerivWS | null;
  isConnected: boolean;
  symbol: string | null;
  /** Existing duration control, in ticks. */
  duration?: number;
  /** Decimal places used to extract the last digit; live ticks can refine it. */
  pipSize?: number;
  currency?: string;
  /** Total stake per hedge cycle, divided evenly between its two contracts. */
  baseStake?: number;
  /** Current account balance, required when auto-compound is enabled. */
  balance?: number | null;
  confidenceThreshold?: number;
  autoCompound?: boolean;
  /** Percent of live balance used as the total cycle stake. */
  autoCompoundPercent?: number;
  maxRecoverySteps?: number;
  /** Positive account-currency thresholds; omitted/zero disables the breaker. */
  takeProfit?: number;
  stopLoss?: number;
  maxLatencyMs?: number;
}

interface HedgeProposal {
  id: string;
  askPrice: number;
  payout: number;
}

interface HedgeBotParamsRef {
  duration: number;
  pipSize: number;
  currency: string;
  baseStake: number;
  balance: number | null | undefined;
  confidenceThreshold: number;
  autoCompound: boolean;
  autoCompoundPercent: number;
  maxRecoverySteps: number;
  takeProfit: number;
  stopLoss: number;
  maxLatencyMs: number;
}

const EMPTY_DECISION: HedgeDecision = {
  confidence: 0,
  regime: 'SCANNING',
  activeTraps: [],
  shouldTrade: false,
  middleZoneRate: 0,
  ticksTrained: 0,
};

const roundStake = (val: number) => Math.max(0.35, Math.round(val * 100) / 100);

function toHedgeTick(tick: Tick, pipSize: number): HedgeTick {
  return {
    digit: getLastDigit(tick.quote, tick.pip_size ?? pipSize),
    quote: tick.quote,
    epoch: tick.epoch,
  };
}

function toApiErrorMessage(error: unknown): string {
  if (isDerivApiError(error)) return error.message || error.code || 'Deriv request failed';
  return error instanceof Error ? error.message : 'Hedge cycle failed';
}

type HedgeSettlement = OpenPosition & {
  exit_tick_display_value?: string;
  exit_tick?: number | string;
};

function isTerminalContract(contract: unknown): contract is HedgeSettlement {
  if (!contract || typeof contract !== 'object') return false;
  const candidate = contract as Record<string, unknown>;
  return candidate.is_sold === 1 ||
    candidate.status === 'won' ||
    candidate.status === 'lost';
}

function settledProfit(contract: HedgeSettlement): number {
  const profit = Number(contract.profit ?? 0);
  return Number.isFinite(profit) ? profit : 0;
}

export function useHedgeBot({
  ws,
  isConnected,
  symbol,
  duration = 1,
  pipSize = 2,
  currency = 'USD',
  baseStake = 1,
  balance,
  confidenceThreshold = 75,
  autoCompound = false,
  autoCompoundPercent = 1,
  maxRecoverySteps = 3,
  takeProfit = 0,
  stopLoss = 0,
  maxLatencyMs = 1000,
}: UseHedgeBotParams) {
  const { recordContract } = useSessionStats();
  const brainRef = useRef<HedgeAIBrain | null>(null);
  if (!brainRef.current) brainRef.current = new HedgeAIBrain();
  const paramsRef = useRef<HedgeBotParamsRef>({
    duration,
    pipSize,
    currency,
    baseStake,
    balance,
    confidenceThreshold,
    autoCompound,
    autoCompoundPercent,
    maxRecoverySteps,
    takeProfit,
    stopLoss,
    maxLatencyMs,
  });
  paramsRef.current = {
    duration,
    pipSize,
    currency,
    baseStake,
    balance,
    confidenceThreshold,
    autoCompound,
    autoCompoundPercent,
    maxRecoverySteps,
    takeProfit,
    stopLoss,
    maxLatencyMs,
  };

  const [decision, setDecision] = useState<HedgeDecision>(EMPTY_DECISION);
  const [currentTick, setCurrentTick] = useState<Tick | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [stopReason, setStopReason] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastSkipReason, setLastSkipReason] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [cycleLogs, setCycleLogs] = useState<HedgeCycleLog[]>([]);
  const [netProfit, setNetProfit] = useState(0);
  const [recoveryStep, setRecoveryStep] = useState(0);
  const [recoveryTarget, setRecoveryTarget] = useState(0);

  const isRunningRef = useRef(false);
  const cycleBusyRef = useRef(false);
  const executionIdRef = useRef(0);
  const cycleNumberRef = useRef(0);
  const netProfitRef = useRef(0);
  const recoveryStepRef = useRef(0);
  const recoveryTargetRef = useRef(0);
  const mountedRef = useRef(true);
  const executeCycleRef = useRef<(d: HedgeDecision, tick: Tick) => Promise<void>>(async () => undefined);

  useEffect(() => {
    brainRef.current?.activate();
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      isRunningRef.current = false;
      brainRef.current?.dispose();
    };
  }, []);

  const setRunning = useCallback((running: boolean) => {
    isRunningRef.current = running;
    setIsRunning(running);
  }, []);

  const startBot = useCallback(() => {
    if (!stopReason) setRunning(true);
  }, [setRunning, stopReason]);

  const stopBot = useCallback((reason?: string) => {
    setRunning(false);
    if (reason) setStopReason(reason);
  }, [setRunning]);

  const resetStopReason = useCallback(() => setStopReason(null), []);

  const waitForSettlement = useCallback(async (
    socket: DerivWS,
    contractId: number,
    initialContract: unknown,
    fallbackDelay: number,
  ): Promise<HedgeSettlement> => {
    if (
      isTerminalContract(initialContract) &&
      initialContract.contract_id === contractId
    ) return initialContract;

    return new Promise((resolve, reject) => {
      let subscription: { unsubscribe: () => Promise<void> } | null = null;
      let monitorError: unknown;
      let finished = false;
      let timeout: ReturnType<typeof setTimeout>;
      let fallback: ReturnType<typeof setTimeout>;

      const cleanup = () => {
        clearTimeout(timeout);
        clearTimeout(fallback);
        if (subscription) void subscription.unsubscribe().catch(() => undefined);
      };
      const finish = (contract: HedgeSettlement) => {
        if (finished) return;
        finished = true;
        cleanup();
        resolve(contract);
      };

      timeout = setTimeout(() => {
        if (finished) return;
        finished = true;
        cleanup();
        const detail = monitorError ? `: ${toApiErrorMessage(monitorError)}` : '';
        reject(new Error(`Contract ${contractId} did not settle within 12 seconds${detail}`));
      }, 12_000);
      fallback = setTimeout(() => {
        void socket.send<{ proposal_open_contract?: unknown }>({
          proposal_open_contract: 1,
          contract_id: contractId,
        }).then((response) => {
          const contract = response.proposal_open_contract;
          if (
            contract &&
            typeof contract === 'object' &&
            (contract as Record<string, unknown>).contract_id === contractId &&
            isTerminalContract(contract)
          ) {
            finish(contract);
          }
        }).catch((pollError: unknown) => {
          monitorError = pollError;
        });
      }, fallbackDelay);

      socket.subscribe(
        { proposal_open_contract: 1, contract_id: contractId, subscribe: 1 },
        (data) => {
          const contract = data.proposal_open_contract;
          if (
            contract &&
            typeof contract === 'object' &&
            (contract as Record<string, unknown>).contract_id === contractId &&
            isTerminalContract(contract)
          ) {
            finish(contract);
          }
        },
      ).then((createdSubscription) => {
        subscription = createdSubscription;
        if (finished) void subscription.unsubscribe(        ).catch((subscriptionError: unknown) => {
          monitorError = subscriptionError;
        });
      }).catch(() => undefined);
    });
  }, []);

  const executeCycle = useCallback(async (tickDecision: HedgeDecision, tick: Tick) => {
    if (!ws || !isConnected || !symbol || cycleBusyRef.current) return;
    const settings = paramsRef.current;
    if (
      !isRunningRef.current ||
      !tickDecision.shouldTrade ||
      tickDecision.confidence < settings.confidenceThreshold
    ) return;

    const configuredMaxSteps = Number.isFinite(settings.maxRecoverySteps)
      ? Math.floor(settings.maxRecoverySteps)
      : 3;
    const maxSteps = Math.max(1, configuredMaxSteps);
    const liveBaseStake = settings.autoCompound
      ? roundStake(((settings.balance ?? 0) * settings.autoCompoundPercent) / 100)
      : settings.baseStake;
    if (!Number.isFinite(liveBaseStake) || liveBaseStake <= 0) {
      setLastSkipReason('A positive base stake or live balance is required.');
      return;
    }
    if (settings.autoCompound && (!Number.isFinite(settings.balance) || (settings.balance ?? 0) <= 0)) {
      setLastSkipReason('Auto-compound is waiting for a valid live account balance.');
      return;
    }

    const remainingRecoverySteps = Math.max(1, maxSteps - recoveryStepRef.current);
    const cycleStake = liveBaseStake + recoveryTargetRef.current / remainingRecoverySteps;
    const legStake = roundStake(cycleStake / 2);
    cycleBusyRef.current = true;
    setError(null);
    setLastSkipReason(null);
    const executionId = ++executionIdRef.current;
    const isExecutionActive = () => executionIdRef.current === executionId;
    const safetyTimeout = setTimeout(() => {
      if (!isExecutionActive()) return;
      executionIdRef.current += 1;
      cycleBusyRef.current = false;
      if (mountedRef.current) setError('Hedge cycle exceeded the 12-second safety timeout.');
    }, 12_000);

    try {
      const proposalStarted = Date.now();
      const [overResponse, underResponse] = await Promise.all([
        ws.send<ProposalResponse>({
          proposal: 1,
          amount: roundStake(legStake),
          basis: 'stake',
          contract_type: 'DIGITOVER',
          underlying_symbol: symbol,
          duration: settings.duration,
          duration_unit: 't',
          barrier: 1,
          currency: settings.currency,
        }),
        ws.send<ProposalResponse>({
          proposal: 1,
          amount: roundStake(legStake),
          basis: 'stake',
          contract_type: 'DIGITUNDER',
          underlying_symbol: symbol,
          duration: settings.duration,
          duration_unit: 't',
          barrier: 8,
          currency: settings.currency,
        }),
      ]);
      if (!isExecutionActive()) return;
      const proposalLatency = Date.now() - proposalStarted;
      setLatencyMs(proposalLatency);
      if (proposalLatency > settings.maxLatencyMs) {
        setLastSkipReason(`Entry skipped: WebSocket proposal latency was ${proposalLatency} ms.`);
        return;
      }

      const overProposal: HedgeProposal = {
        id: overResponse.proposal.id,
        askPrice: overResponse.proposal.ask_price,
        payout: overResponse.proposal.payout,
      };
      const underProposal: HedgeProposal = {
        id: underResponse.proposal.id,
        askPrice: underResponse.proposal.ask_price,
        payout: underResponse.proposal.payout,
      };
      if (
        !overProposal.id ||
        !underProposal.id ||
        !Number.isFinite(overProposal.askPrice) ||
        !Number.isFinite(underProposal.askPrice) ||
        !Number.isFinite(overProposal.payout) ||
        !Number.isFinite(underProposal.payout)
      ) {
        throw new Error('Deriv returned incomplete hedge proposal data.');
      }

      const minimumPayout = legStake * 1.12;
      if (overProposal.payout < minimumPayout || underProposal.payout < minimumPayout) {
        setLastSkipReason('Entry skipped: a hedge leg payout is below 1.12x its stake.');
        return;
      }

      const buyResults = await Promise.all([
        ws.send<BuyResponse>({ buy: overProposal.id, price: String(roundStake(overProposal.askPrice)) })
          .then((response) => ({ response }), (buyError: unknown) => ({ buyError })),
        ws.send<BuyResponse>({ buy: underProposal.id, price: String(roundStake(underProposal.askPrice)) })
          .then((response) => ({ response }), (buyError: unknown) => ({ buyError })),
      ]);
      if (!isExecutionActive()) return;
      const bought = buyResults
        .map((result) => 'response' in result && result.response.buy
          ? result.response.buy
          : null);
      const purchased = bought.filter((contract): contract is NonNullable<typeof contract> => !!contract);
      if (purchased.length !== 2) {
        if (purchased.length > 0) {
          const partialSettlements = await Promise.all(
            purchased.map((contract) => waitForSettlement(
              ws,
              contract.contract_id,
              contract,
              settings.duration * 1500 + 1500,
            )),
          );
          if (!isExecutionActive()) return;
          for (const settlement of partialSettlements) recordContract(settlement);
        }
        const failed = buyResults.find((result) => 'buyError' in result);
        throw new Error(failed && 'buyError' in failed
          ? `One or both hedge legs failed to buy: ${toApiErrorMessage(failed.buyError)}`
          : 'One or both hedge legs failed to buy.');
      }

      const [overSettlement, underSettlement] = await Promise.all([
        waitForSettlement(
          ws,
          purchased[0].contract_id,
          purchased[0],
          settings.duration * 1500 + 1500,
        ),
        waitForSettlement(
          ws,
          purchased[1].contract_id,
          purchased[1],
          settings.duration * 1500 + 1500,
        ),
      ]);
      if (!isExecutionActive()) return;
      recordContract(overSettlement);
      recordContract(underSettlement);

      const wasDoubleWin = overSettlement.status === 'won' && underSettlement.status === 'won';
      const outcome: HedgeCycleOutcome = wasDoubleWin ? 'DOUBLE_WIN' : 'EDGE_HEDGE';
      const cycleProfit = settledProfit(overSettlement) + settledProfit(underSettlement);
      brainRef.current?.recordCycleOutcome(wasDoubleWin, tickDecision.confidence);

      if (wasDoubleWin) {
        recoveryStepRef.current = 0;
        recoveryTargetRef.current = 0;
      } else {
        recoveryTargetRef.current += Math.max(0, -cycleProfit);
        recoveryStepRef.current += 1;
        if (recoveryStepRef.current >= maxSteps) {
          recoveryStepRef.current = 0;
          recoveryTargetRef.current = 0;
        }
      }
      setRecoveryStep(recoveryStepRef.current);
      setRecoveryTarget(recoveryTargetRef.current);

      cycleNumberRef.current += 1;
      const exitQuote = [
        overSettlement.exit_tick_display_value,
        overSettlement.exit_tick,
        underSettlement.exit_tick_display_value,
        underSettlement.exit_tick,
        overSettlement.exit_spot,
        underSettlement.exit_spot,
        overSettlement.tick_stream?.[overSettlement.tick_stream.length - 1]?.tick,
        underSettlement.tick_stream?.[underSettlement.tick_stream.length - 1]?.tick,
      ]
        .filter((value) => value !== undefined && value !== null && value !== '')
        .map(Number)
        .find(Number.isFinite) ?? tick.quote;
      const cycleLog: HedgeCycleLog = {
        id: `${purchased[0].contract_id}-${purchased[1].contract_id}`,
        cycleNumber: cycleNumberRef.current,
        digit: getLastDigit(exitQuote, tick.pip_size ?? settings.pipSize),
        outcome,
        netProfit: cycleProfit,
        confidence: tickDecision.confidence,
        timestamp: Date.now(),
      };
      setCycleLogs((previous) => [...previous, cycleLog].slice(-50));
      netProfitRef.current += cycleProfit;
      setNetProfit(netProfitRef.current);

      if (settings.takeProfit > 0 && netProfitRef.current >= settings.takeProfit) {
        stopBot(`Take profit reached: ${netProfitRef.current.toFixed(2)} ${settings.currency}.`);
      } else if (settings.stopLoss > 0 && netProfitRef.current <= -Math.abs(settings.stopLoss)) {
        stopBot(`Stop loss reached: ${netProfitRef.current.toFixed(2)} ${settings.currency}.`);
      }
    } catch (cycleError) {
      if (mountedRef.current && isExecutionActive()) setError(toApiErrorMessage(cycleError));
    } finally {
      clearTimeout(safetyTimeout);
      if (isExecutionActive()) cycleBusyRef.current = false;
    }
  }, [isConnected, recordContract, stopBot, symbol, waitForSettlement, ws]);

  useEffect(() => {
    executeCycleRef.current = executeCycle;
  }, [executeCycle]);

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
    const dedupeKeys = new Set<string>();

    const handleLiveTick = (tick: Tick) => {
      if (disposed || tick.symbol !== symbol) return;
      if (!bootstrapped) {
        queuedTicks.push(tick);
        return;
      }
      const key = `${tick.epoch}:${tick.quote}`;
      if (dedupeKeys.has(key)) return;
      dedupeKeys.add(key);
      if (dedupeKeys.size > 1000) dedupeKeys.clear();
      const tickSize = tick.pip_size ?? paramsRef.current.pipSize;
      const hedgeTick = toHedgeTick(tick, tickSize);
      const nextDecision = brain.onTick(hedgeTick, paramsRef.current.confidenceThreshold);
      setCurrentTick(tick);
      setDecision(nextDecision);
      if (isRunningRef.current && nextDecision.shouldTrade) {
        void executeCycleRef.current(nextDecision, tick);
      }
    };

    const unsubscribeMessages = socket.onMessage((data) => {
      if (data.msg_type !== 'tick') return;
      const tick = data.tick as Tick | undefined;
      if (tick) handleLiveTick(tick);
    });

    socket.send<TicksHistoryResponse>({
      ticks_history: symbol,
      count: 500,
      end: 'latest',
      style: 'ticks',
    }).then((response) => {
      if (disposed) return;
      const prices = response.history?.prices ?? [];
      const times = response.history?.times ?? [];
      const history: HedgeTick[] = prices.map((quote, index) => ({
        digit: getLastDigit(quote, paramsRef.current.pipSize),
        quote,
        epoch: times[index] ?? 0,
      }));
      brain.bootstrap(history);
      for (const item of history) dedupeKeys.add(`${item.epoch}:${item.quote}`);
      bootstrapped = true;
      setDecision({
        ...EMPTY_DECISION,
        ticksTrained: brain.getHistory().length,
        middleZoneRate: history.length
          ? history.filter((item) => item.digit >= 2 && item.digit <= 7).length / history.length
          : 0,
      });
      queuedTicks
        .sort((a, b) => a.epoch - b.epoch)
        .forEach(handleLiveTick);
      queuedTicks.length = 0;
    }).catch((historyError: unknown) => {
      if (!disposed) setError(`Historical tick bootstrap failed: ${toApiErrorMessage(historyError)}`);
    });

    socket.subscribe({ ticks: symbol }, () => undefined).then((subscription) => {
      if (disposed) {
        void subscription.unsubscribe();
      } else {
        tickUnsubscribe = subscription.unsubscribe;
      }
    }).catch((subscriptionError: unknown) => {
      if (disposed) return;
      if (isDerivApiError(subscriptionError) && subscriptionError.code === 'AlreadySubscribed') return;
      setError(`Live tick subscription failed: ${toApiErrorMessage(subscriptionError)}`);
    });

    return () => {
      disposed = true;
      unsubscribeMessages();
      if (tickUnsubscribe) void tickUnsubscribe();
    };
  }, [isConnected, symbol, ws]);

  return {
    isRunning,
    startBot,
    stopBot,
    stopReason,
    resetStopReason,
    error,
    lastSkipReason,
    latencyMs,
    currentTick,
    confidence: decision.confidence,
    regime: decision.regime as HedgeRegime,
    activeTraps: decision.activeTraps,
    shouldTrade: decision.shouldTrade,
    middleZoneRate: decision.middleZoneRate,
    ticksTrained: decision.ticksTrained,
    cycleLogs,
    cycleNumber: cycleNumberRef.current,
    netProfit,
    recoveryStep,
    recoveryTarget,
  };
}
