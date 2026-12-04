'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { DerivWS } from '@deriv/core';
import type { OpenPosition } from './use-open-positions';

/**
 * Session performance statistics (Total Trades / Wins / Losses / Net
 * Profit-Loss) for the Digits templates (Matches/Differs, Over/Under,
 * Even/Odd).
 *
 * ## The realized P/L rule (the bug this file fixes)
 *
 * On a LOST trade Deriv's `proposal_open_contract` response still carries the
 * potential `payout` of the contract alongside `sell_price: 0` and
 * `profit: -buy_price`. Computing `payout - buy_price` for a loss therefore
 * falsely ADDS positive profit (e.g. a lost $10 DIGITDIFF with a $66.92
 * potential payout used to be recorded as +$56.92 instead of -$10.00).
 *
 * The authoritative value is `contract.profit`, which Deriv sends on every
 * settled contract (`+66.92` on a win, `-10.00` on a loss). It is used
 * whenever it is a finite number; only when it is missing entirely do we
 * reconstruct it from `status` / `sell_price` / `payout` — and crucially a
 * LOSS then becomes `-|buy_price|`, never `payout - buy_price`.
 */
/** Raw shape of a settled `proposal_open_contract` payload (fields optional). */
export interface SettledContract {
  status?: string | null;
  /** Deriv sends a numeric string here (e.g. `"-10.00"`), sometimes a number. */
  profit?: string | number | null;
  sell_price?: string | number | null;
  payout?: string | number | null;
  buy_price?: string | number | null;
}

/** A settled contract plus the identity fields needed for dedupe/settlement. */
export interface SettledContractLike extends SettledContract {
  contract_id: number;
  is_sold?: number;
  is_expired?: number;
}

export function computeRealizedProfit(contract: SettledContract): number {
  const toNum = (v: string | number | null | undefined): number => {
    if (v == null) return NaN;
    const n = typeof v === 'number' ? v : parseFloat(v);
    return Number.isFinite(n) ? n : NaN;
  };

  // 1. Deriv's authoritative realized profit/loss — always preferred.
  const profit = toNum(contract.profit);
  if (!Number.isNaN(profit)) return profit;

  // 2. Fallback reconstruction when `profit` is absent.
  const buyPrice = toNum(contract.buy_price);
  const sellPrice = toNum(contract.sell_price);
  const payout = toNum(contract.payout);
  const effectiveSell = Number.isNaN(sellPrice) ? 0 : sellPrice;
  const won = contract.status === 'won' || effectiveSell > 0;

  if (won) {
    // Won: what came back minus what went in. A zero/negative reconstruction
    // would contradict "won", so fall back to the potential payout.
    const raw = effectiveSell > 0 ? effectiveSell : Number.isNaN(payout) ? 0 : payout;
    const net = (raw ?? 0) - (Number.isNaN(buyPrice) ? 0 : buyPrice);
    return net > 0 ? net : 0;
  }

  // Lost (`status === 'lost'` or `sell_price === 0`): the full stake is gone.
  // NEVER `payout - buy_price` here — `payout` on a lost contract is the
  // POTENTIAL payout, not money received.
  return -Math.abs(Number.isNaN(buyPrice) ? 0 : buyPrice);
}

export interface SessionStats {
  totalTrades: number;
  wins: number;
  losses: number;
  /** Sum of realized profit/loss across the session; negative on net loss. */
  netProfit: number;
}

const EMPTY_STATS: SessionStats = { totalTrades: 0, wins: 0, losses: 0, netProfit: 0 };

/**
 * Storage key version — bumped v1 → v2 together with the loss-calculation fix
 * so any previously persisted CORRUPTED totals (e.g. the false `+$66.92`
 * recorded for a lost trade) are discarded automatically on load instead of
 * contaminating fresh sessions.
 */
const STORAGE_KEY = 'digits-session-stats-v2';
const V1_STORAGE_KEY = 'digits-session-stats-v1';

function readStored(): SessionStats | null {
  try {
    // Drop the old corrupted-v1 payload unconditionally (one-time migration).
    window.localStorage.removeItem(V1_STORAGE_KEY);
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SessionStats> | null;
    if (!parsed || typeof parsed !== 'object') return null;
    const num = (v: unknown, fallback = 0) =>
      typeof v === 'number' && Number.isFinite(v) ? v : fallback;
    return {
      totalTrades: Math.max(0, Math.trunc(num(parsed.totalTrades))),
      wins: Math.max(0, Math.trunc(num(parsed.wins))),
      losses: Math.max(0, Math.trunc(num(parsed.losses))),
      netProfit: num(parsed.netProfit),
    };
  } catch {
    return null;
  }
}

function writeStored(stats: SessionStats | null) {
  try {
    if (stats === null) window.localStorage.removeItem(STORAGE_KEY);
    else window.localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  } catch {
    // storage unavailable (private mode / quota) — stats stay in-memory only
  }
}

/** True once the contract has settled (won/lost/expired) — i.e. counted. */
function isSettled(contract: SettledContractLike): boolean {
  return (
    contract.status === 'won' ||
    contract.status === 'lost' ||
    !!(contract as OpenPosition).is_sold ||
    !!(contract as OpenPosition).is_expired
  );
}

/**
 * Tracks per-session performance from the live `proposal_open_contract`
 * stream. Pass the SAME `openPositions` array that `useOpenPositions` returns
 * (it already upserts every POC message by `contract_id`, including trades
 * that settle while another tab is mounted).
 *
 * Guarantees:
 * - No missed settlements: counting is derived from the positions state, and
 *   a direct WS listener re-syncs it, so fast consecutive trades and trades
 *   settled during tab switches (Matches/Differs ↔ Over/Under ↔ Even/Odd) are
 *   picked up even if React render timing skips an intermediate snapshot.
 * - No double counting: each `contract_id` is aggregated at most once
 *   (deduped by ref Set + functional state update).
 * - Reset is permanent: totals clear in React state AND localStorage, and
 *   contracts settled before the reset are added to a baseline so they can
 *   never inflate the numbers again while still sitting in the positions list.
 */
export function useSessionStats(ws: DerivWS | null, openPositions: OpenPosition[]) {
  const [stats, setStats] = useState<SessionStats>(() =>
    typeof window === 'undefined' ? EMPTY_STATS : readStored() ?? EMPTY_STATS
  );
  // Hydration-safe: server renders zeros, client adopts stored totals once.
  const hydratedRef = useRef(false);
  useEffect(() => {
    if (hydratedRef.current) return;
    hydratedRef.current = true;
    if (typeof window === 'undefined') return;
    const stored = readStored();
    if (stored) setStats((prev) => (prev.totalTrades === 0 && prev.netProfit === 0 ? stored : prev));
  }, []);

  // contract_ids already folded into the totals (or baselined away by reset).
  const countedIdsRef = useRef<Set<number>>(new Set());

  // Persist every change (and every reset) so reloads keep honest totals.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    writeStored(stats);
  }, [stats]);

  const ingest = useCallback((contracts: readonly SettledContractLike[]) => {
    for (const c of contracts) {
      if (!isSettled(c)) continue;
      // Dedupe: a contract is folded into the totals exactly once, no matter
      // how many settled POC messages arrive for it (double delivery from the
      // state path + the raw-listener safety net is harmless).
      if (countedIdsRef.current.has(c.contract_id)) continue;
      countedIdsRef.current.add(c.contract_id);

      const realized = computeRealizedProfit(c);
      // Classification derives from the SAME realized number that feeds Net
      // Profit/Loss, and `status` only ever agrees with it — so Wins, Losses
      // and Net Profit/Loss can never disagree. A settled $0 outcome counts as
      // neither win nor loss but still as a trade.
      const isWon = realized > 0 || c.status === 'won';
      const isLost = realized < 0 || c.status === 'lost';

      setStats((prev) => ({
        totalTrades: prev.totalTrades + 1,
        wins: prev.wins + (isWon && !isLost ? 1 : 0),
        losses: prev.losses + (isLost && !isWon ? 1 : 0),
        // Round to cents after every add so float artifacts (-0.004999…) never
        // accumulate into the displayed total.
        netProfit: Math.round((prev.netProfit + realized) * 100) / 100,
      }));
    }
  }, []);

  // Primary path: derive from the shared open-positions state.
  useEffect(() => {
    ingest(openPositions);
  }, [openPositions, ingest]);

  // Safety net: listen to the raw stream too, so a settlement delivered while
  // this hook was between renders (or right around a tab switch) is ingested
  // directly. Dedupe by contract_id makes double delivery harmless.
  useEffect(() => {
    if (!ws) return;
    const unsubscribe = ws.onMessage((data) => {
      if (data.msg_type !== 'proposal_open_contract') return;
      const contract = data.proposal_open_contract as OpenPosition | undefined;
      if (!contract || typeof contract.contract_id !== 'number') return;
      if (isSettled(contract)) ingest([contract]);
    });
    return unsubscribe;
  }, [ws, ingest]);

  const reset = useCallback(() => {
    // Totals clear in React state AND localStorage (EMPTY_STATS write below).
    setStats(EMPTY_STATS);
    if (typeof window !== 'undefined') writeStored(null);
  }, []);

  /**
   * Mark contracts as already handled WITHOUT counting them. Call this with
   * the current positions list right before/after `resetStats()` so trades
   * from the discarded session — including ones still open that will settle
   * seconds later — can never re-inflate the fresh totals.
   */
  const markContractsSeen = useCallback((contracts: readonly SettledContractLike[]) => {
    for (const c of contracts) countedIdsRef.current.add(c.contract_id);
  }, []);

  const derived = useMemo<SessionStats & { winRate: number }>(() => {
    const total = stats.totalTrades;
    return { ...stats, winRate: total > 0 ? (stats.wins / total) * 100 : 0 };
  }, [stats]);

  return {
    totalTrades: derived.totalTrades,
    wins: derived.wins,
    losses: derived.losses,
    netProfit: derived.netProfit,
    winRate: derived.winRate,
    resetStats: reset,
    markContractsSeen,
  };
}

export default useSessionStats;
