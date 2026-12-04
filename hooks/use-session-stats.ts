'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import type { OpenPosition } from './use-open-positions';
import { parseAmount } from '@/lib/locale-format';

/**
 * Unified "Session Performance" statistics for every digit trade mode
 * (Matches/Differs, Over/Under and Even/Odd).
 *
 * The state lives in a single module-level store rather than inside a React
 * component so that:
 *  - all three trade modes (and every mounted copy of the panel, e.g. the two
 *    columns of the no-code desktop layout) share one set of numbers;
 *  - settlement counting survives remounts and page refreshes through the
 *    localStorage mirror below.
 */
export interface SessionStats {
  totalTrades: number;
  wins: number;
  losses: number;
  /** Settled profit accumulated across the session, in account currency. */
  netProfit: number;
  /** Contract IDs already counted — guarantees each settle is booked once. */
  countedIds: string[];
  /** Highest contract ID seen when the stats were last reset (the reset marker). */
  lastResetId: number;
}

/**
 * Storage key version — bumped from `v1` to `v2` together with the realized
 * profit/loss fix below. v1 sessions could persist a corrupted tally (a lost
 * trade booked as a positive gain because its potential `payout` was used), so
 * reading under a fresh key makes every browser drop that stale data on load
 * and start from a clean, correctly-computed session.
 */
const STORAGE_KEY = 'digits.session-performance.v2';

const EMPTY_STATS: SessionStats = {
  totalTrades: 0,
  wins: 0,
  losses: 0,
  netProfit: 0,
  countedIds: [],
  lastResetId: 0,
};

/** Counted-ID history cap: keeps the persisted payload small on long sessions. */
const MAX_COUNTED_IDS = 500;

function readStoredStats(): SessionStats | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SessionStats> | null;
    if (!parsed || typeof parsed !== 'object') return null;
    const toNumber = (value: unknown, fallback: number) =>
      typeof value === 'number' && Number.isFinite(value) ? value : fallback;
    return {
      totalTrades: Math.max(0, Math.round(toNumber(parsed.totalTrades, 0))),
      wins: Math.max(0, Math.round(toNumber(parsed.wins, 0))),
      losses: Math.max(0, Math.round(toNumber(parsed.losses, 0))),
      netProfit: toNumber(parsed.netProfit, 0),
      countedIds: Array.isArray(parsed.countedIds)
        ? parsed.countedIds.filter((id) => id != null).map(String).slice(-MAX_COUNTED_IDS)
        : [],
      lastResetId: Math.max(0, Math.round(toNumber(parsed.lastResetId, 0))),
    };
  } catch {
    // Corrupt / unavailable storage starts the session clean rather than throwing.
    return null;
  }
}

function writeStoredStats(stats: SessionStats) {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  } catch {
    // Storage disabled (private mode / quota) — the in-memory numbers still work.
  }
}

let stats: SessionStats = readStoredStats() ?? EMPTY_STATS;
const listeners = new Set<(stats: SessionStats) => void>();

/**
 * Deriv's authoritative realized profit/loss for a settled contract, or `null`
 * when the payload does not carry a usable one.
 *
 * The bug this fixes: on a LOST trade the `proposal_open_contract` response
 * still includes the potential `payout` (e.g. `'76.92'`) alongside
 * `sell_price: 0`, so computing `payout - buy_price` booked the lost trade as
 * a large positive gain (`+$66.92`). `contract.profit` is what Deriv itself
 * reports as the realized result (`+66.92` on a win, `-10.00` on a loss), so it
 * is always preferred when present.
 */
function realizedProfit(contract: OpenPosition): number | null {
  const buyPrice = parseAmount(contract.buy_price);
  // `parseAmount` maps anything non-numeric (null/undefined/'') to NaN, so a
  // missing profit never sneaks through as 0.
  const profit = parseAmount(contract.profit ?? NaN);
  if (typeof contract.profit === 'number' && !Number.isNaN(contract.profit)) return contract.profit;
  if (Number.isFinite(profit)) return profit;

  // Fallback when `profit` is absent: derive the result from the settlement
  // fields — never from the potential `payout`, which stays populated on losses.
  const sellPrice = parseAmount(contract.sell_price ?? NaN);
  const hasSellPrice = Number.isFinite(sellPrice);
  const won = contract.status === 'won' || (hasSellPrice && sellPrice > 0);
  if (won) {
    // A real win settles with proceeds: prefer `sell_price`, then `payout`.
    const proceeds = hasSellPrice && sellPrice > 0 ? sellPrice : parseAmount(contract.payout);
    return Number.isFinite(proceeds) && Number.isFinite(buyPrice) ? proceeds - buyPrice : null;
  }
  // Lost (status 'lost', or no sale proceeds): the whole stake is gone.
  return Number.isFinite(buyPrice) ? -Math.abs(buyPrice) : null;
}

function commit(next: SessionStats) {
  stats = next;
  writeStoredStats(next);
  listeners.forEach((listener) => listener(next));
}

/** Book one settled contract. Idempotent per contract ID. */
function recordSettledContract(contract: OpenPosition) {
  const id = String(contract.contract_id);
  if (!id || id === 'undefined' || stats.countedIds.includes(id)) return;

  // Contracts that had already settled when the stats were last reset are
  // history — never re-count them, even if the stream replays them (or a fresh
  // mount subscribes to still-open contracts from before the reset).
  const numericId = Number(contract.contract_id);
  if (Number.isFinite(numericId) && numericId <= stats.lastResetId) return;

  const profit = realizedProfit(contract);
  // Terminal signal: Deriv's `status`, or the contract flags that it is over.
  const settled = contract.status === 'won' || contract.status === 'lost'
    || !!contract.is_sold || !!contract.is_expired;
  if (!settled) return;
  // Win/loss classification follows the SAME value that feeds Net Profit/Loss,
  // so Wins, Losses and Net Profit/Loss can never disagree:
  //  - primary signal: Deriv's terminal `status` ('won' / 'lost');
  //  - fallback when status is missing/stale: the sign of the realized profit;
  //  - final fallback: a settled contract with no resolvable result counts as
  //    a loss (the stake is gone).
  const won = contract.status === 'won' || (contract.status !== 'lost' && profit !== null && profit > 0);
  const lost = !won;

  const countedIds = [...stats.countedIds, id].slice(-MAX_COUNTED_IDS);

  commit({
    totalTrades: stats.totalTrades + 1,
    wins: stats.wins + (won ? 1 : 0),
    losses: stats.losses + (lost ? 1 : 0),
    // A loss books the negative profit (equivalent to subtracting the stake);
    // an unresolvable value falls back to losing the full buy price.
    netProfit:
      profit !== null && Number.isFinite(profit)
        ? stats.netProfit + profit
        : stats.netProfit - Math.abs(parseAmount(contract.buy_price)),
    countedIds,
    // Keep the "highest contract ID seen" watermark moving so the next reset
    // can mark everything up to it as non-recountable history.
    lastResetId: Number.isFinite(numericId) && numericId > stats.lastResetId ? numericId : stats.lastResetId,
  });
}

/**
 * Reset the session permanently: every counter goes back to zero in UI state
 * and localStorage immediately. The counted-ID list is emptied, but the reset
 * marker (`lastResetId`) is kept — and raised to the highest contract ID seen
 * on the stream — so contracts that already settled (or were still running)
 * before the reset cannot be re-counted afterwards even if the open-positions
 * stream replays them; only contracts bought after the reset (higher IDs) count.
 */
function resetStats() {
  commit({ ...EMPTY_STATS, lastResetId: Math.max(stats.lastResetId, maxSeenContractId) });
}

/**
 * Highest contract ID ever observed on the `proposal_open_contract` stream in
 * this page session. Kept module-level (independent of what has been *counted*)
 * so a Reset can mark everything bought so far as history even when some of it
 * was never booked into the stats (e.g. trades settled while logged out of the
 * view, or contracts skipped because they settled before an earlier reset).
 */
let maxSeenContractId = Number.isFinite(stats.lastResetId) ? stats.lastResetId : 0;

/** Track the ID watermark from every payload, settled or not. */
function noteContractSeen(contract: OpenPosition) {
  const numericId = Number(contract.contract_id);
  if (Number.isFinite(numericId) && numericId > maxSeenContractId) maxSeenContractId = numericId;
}

/** Subscribe a component to the shared session stats. */
export function useSessionStats(): {
  stats: SessionStats;
  resetStats: () => void;
  recordContract: (contract: OpenPosition) => void;
} {
  // Render from a ref rather than state initialised at module scope: the very
  // first client render must not hydrate numbers read from localStorage that the
  // server-rendered HTML does not contain. The post-mount effect below syncs the
  // persisted values in, and every later commit re-renders through it.
  const statsRef = useRef(EMPTY_STATS);
  const [, forceRender] = useState(0);

  useEffect(() => {
    const listener = (next: SessionStats) => {
      statsRef.current = next;
      forceRender((n) => n + 1);
    };
    listeners.add(listener);
    // Pick up anything committed between the first render and the subscription
    // (and the persisted session on the very first mount after a refresh).
    if (statsRef.current !== stats) listener(stats);
    return () => {
      listeners.delete(listener);
    };
  }, []);

  const recordContract = useCallback((contract: OpenPosition) => {
    recordSettledContract(contract);
  }, []);

  return { stats: statsRef.current, resetStats, recordContract };
}

/**
 * Wire the settled-contract lifecycle into the session stats. Feed it the open
 * positions stream (`hooks/use-open-positions.ts` keeps just-closed contracts
 * around for a short TTL, which is exactly what this needs to observe them).
 * The counting itself lives in module scope (see `recordSettledContract`), so
 * every mounted consumer shares one tally and each contract settles once —
 * fast consecutive trades, tab switches between Matches/Differs, Over/Under and
 * Even/Odd, or remounts can never miss, double-count, or drop a settlement.
 */
export function useSessionTradeTracking(positions: OpenPosition[] | undefined) {
  // Latest positions without re-subscribing anything; the effect below only
  // depends on the array identity coming from useOpenPositions.
  useEffect(() => {
    if (!positions) return;
    for (const position of positions) {
      noteContractSeen(position);
      const settled = !!position.is_sold || !!position.is_expired || position.status === 'won' || position.status === 'lost';
      if (settled) recordSettledContract(position);
    }
  }, [positions]);
}
