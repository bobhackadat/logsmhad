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

const STORAGE_KEY = 'digits.session-performance.v1';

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

/** `payout - buy_price`, falling back to the contract's own profit field. */
function settledProfit(contract: OpenPosition): number {
  const payout = parseAmount(contract.payout);
  const buyPrice = parseAmount(contract.buy_price);
  if (Number.isFinite(payout) && Number.isFinite(buyPrice)) return payout - buyPrice;
  const profit = parseAmount(contract.profit);
  return Number.isFinite(profit) ? profit : 0;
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

  const won = contract.status === 'won';
  const lost = contract.status === 'lost';
  if (!won && !lost) return;

  // Contracts that had already settled when the stats were last reset are
  // history — never re-count them, even if the stream replays them (or a fresh
  // mount subscribes to still-open contracts from before the reset).
  const numericId = Number(contract.contract_id);
  if (Number.isFinite(numericId) && numericId <= stats.lastResetId) return;

  const profit = settledProfit(contract);
  const countedIds = [...stats.countedIds, id].slice(-MAX_COUNTED_IDS);

  commit({
    totalTrades: stats.totalTrades + 1,
    wins: stats.wins + (won ? 1 : 0),
    losses: stats.losses + (lost ? 1 : 0),
    // A loss books the negative profit (equivalent to subtracting the stake);
    // an unparseable value falls back to losing the full buy price.
    netProfit: Number.isFinite(profit)
      ? stats.netProfit + profit
      : stats.netProfit - parseAmount(contract.buy_price),
    countedIds,
    // Keep the "highest contract ID seen" watermark moving so the next reset
    // can mark everything up to it as non-recountable history.
    lastResetId: Number.isFinite(numericId) && numericId > stats.lastResetId ? numericId : stats.lastResetId,
  });
}

/**
 * Reset the session permanently: every counter goes back to zero in UI state
 * and localStorage immediately. The counted-ID list is emptied, but the reset
 * marker (`lastResetId`) is kept, so contracts that already settled before the
 * reset cannot be re-counted afterwards even if the open-positions stream
 * replays them — only contracts bought after the reset (higher IDs) count.
 */
function resetStats() {
  commit({ ...EMPTY_STATS, lastResetId: stats.lastResetId });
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
 * every mounted consumer shares one tally and each contract settles once.
 */
export function useSessionTradeTracking(positions: OpenPosition[] | undefined) {
  // Latest positions without re-subscribing anything; the effect below only
  // depends on the array identity coming from useOpenPositions.
  useEffect(() => {
    if (!positions) return;
    for (const position of positions) {
      const settled = !!position.is_sold || position.status === 'won' || position.status === 'lost';
      if (settled) recordSettledContract(position);
    }
  }, [positions]);
}
