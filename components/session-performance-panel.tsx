'use client';

/**
 * "SESSION PERFORMANCE" stats panel for the digit trading view.
 *
 * Renders across every digit trade mode (Matches/Differs, Over/Under and
 * Even/Odd) from a single shared store (`hooks/use-session-stats.ts`), so the
 * four cards always show one unified session tally of real settled trades:
 *
 *   Total Trades | Wins | Losses | Net Profit/Loss
 *
 * The Net Profit/Loss card flips its tint/border between emerald (>= 0) and
 * red (< 0), and "Reset Stats" permanently zeroes the counters in UI state and
 * localStorage without re-counting already-settled contracts.
 */

import { Activity, RefreshCw, TrendingDown, TrendingUp } from 'lucide-react';
import { Localize } from '@deriv-com/translations';
import { cn } from '@/lib/utils';
import { formatAmount } from '@/lib/locale-format';
import { useAppTranslations } from '@/components/custom/i18n-provider';
import { useSessionStats } from '@/hooks/use-session-stats';

/** Slate card surface called for by the design (`#161922`). */
const CARD_CLASS =
  'rounded-xl border border-white/[0.06] bg-[#161922] px-3 py-3 sm:px-4 sm:py-4 flex flex-col gap-1';

function StatDot({ className }: { className: string }) {
  return <span aria-hidden className={cn('h-1.5 w-1.5 shrink-0 rounded-full', className)} />;
}

export function SessionPerformancePanel({ className }: { className?: string }) {
  const { locale } = useAppTranslations();
  const { stats, resetStats } = useSessionStats();

  const isProfit = stats.netProfit >= 0;
  // Currency figure exactly as specified: `+$66.92` / `-$10.00` — the minus
  // sign sits BEFORE the `$`, and the value is rounded to two decimals by
  // `formatAmount` (which formats the magnitude, so `-0` or a sub-half-cent
  // float artifact like -1e-14 can never print `-0.00`; it shows `+$0.00`).
  const netLabel = `${isProfit ? '+' : '-'}$${formatAmount(Math.abs(stats.netProfit), locale)}`;

  return (
    <section className={cn('space-y-3', className)} aria-label="Session performance">
      {/* Header row: muted uppercase label + dark outlined reset button */}
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
          <Localize i18n_default_text="Session Performance" />
        </h3>
        <button
          type="button"
          onClick={resetStats}
          className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-background/40 px-2.5 py-1.5 text-xs font-medium text-foreground transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <Localize i18n_default_text="Reset Stats" />
        </button>
      </div>

      {/* 4-card horizontal grid — 4 columns on desktop, 2x2 on mobile */}
      <div className="grid grid-cols-2 gap-2 sm:gap-3 lg:grid-cols-4">
        {/* Card 1 — Total Trades */}
        <div className={CARD_CLASS}>
          <span className="text-xs text-muted-foreground">
            <Localize i18n_default_text="Total Trades" />
          </span>
          <div className="flex items-end justify-between gap-2">
            <span className="text-2xl font-bold leading-none text-white">{stats.totalTrades}</span>
            <Activity className="h-4 w-4 shrink-0 text-purple-500" aria-hidden />
          </div>
        </div>

        {/* Card 2 — Wins */}
        <div className={CARD_CLASS}>
          <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <StatDot className="bg-emerald-500" />
            <Localize i18n_default_text="Wins" />
          </span>
          <span className="text-2xl font-bold leading-none text-emerald-500">{stats.wins}</span>
        </div>

        {/* Card 3 — Losses */}
        <div className={CARD_CLASS}>
          <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <StatDot className="bg-red-500" />
            <Localize i18n_default_text="Losses" />
          </span>
          <span className="text-2xl font-bold leading-none text-red-500">{stats.losses}</span>
        </div>

        {/* Card 4 — Net Profit/Loss (tint follows the sign) */}
        <div
          className={cn(
            CARD_CLASS,
            isProfit
              ? 'border-emerald-500/40 bg-emerald-500/[0.08]'
              : 'border-red-500/40 bg-red-500/[0.08]'
          )}
        >
          <span className="text-xs text-muted-foreground">
            <Localize i18n_default_text="Net Profit/Loss" />
          </span>
          <div className="flex items-end justify-between gap-2">
            <span
              className={cn(
                'text-2xl font-bold leading-none tabular-nums',
                isProfit ? 'text-emerald-500' : 'text-red-500'
              )}
            >
              {netLabel}
            </span>
            {isProfit ? (
              <TrendingUp className="h-4 w-4 shrink-0 text-emerald-500" aria-hidden />
            ) : (
              <TrendingDown className="h-4 w-4 shrink-0 text-red-500" aria-hidden />
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
