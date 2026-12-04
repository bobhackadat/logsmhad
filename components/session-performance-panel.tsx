'use client';

/**
 * Session Performance panel for the Digits templates (Matches/Differs,
 * Over/Under, Even/Odd): Total Trades / Wins / Losses / Net Profit-Loss plus
 * a Reset Stats action.
 *
 * All numbers come from `useSessionStats`, which is the single owner of the
 * realized-P/L math — see that file for the lost-trade payout bug this panel
 * sits on top of. Display rules:
 * - Negative net P/L renders as `-$10.00` (minus BEFORE the `$`), rounded to
 *   exactly 2 decimals; values that round to zero never show `-0.00`.
 * - `netProfit < 0` → red card (dark-red tint, red border, red amount,
 *   TrendingDown); `netProfit >= 0` → emerald card with TrendingUp.
 */

import { Localize } from '@deriv-com/translations';
import { RotateCcw, TrendingDown, TrendingUp } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { useAppTranslations } from '@/components/custom/i18n-provider';
import type { SessionStats } from '@/hooks/use-session-stats';

/**
 * Money text with the sign in front of the `$`: `-10` → `-$10.00`,
 * `66.920000000001` → `$66.92`. Rounding happens on a cent-integer basis so
 * float artifacts can never print `-0.00` or drift a cent.
 */
export function formatNetProfit(value: number): string {
  const cents = Math.round((Number.isFinite(value) ? value : 0) * 100);
  if (cents === 0) return '$0.00'; // kills both "0" and "-0" / sub-half-cent cases
  const abs = Math.abs(cents) / 100;
  return `${cents < 0 ? '-' : ''}$${abs.toFixed(2)}`;
}

export interface SessionPerformancePanelProps extends SessionStats {
  onReset: () => void;
  className?: string;
}

export function SessionPerformancePanel({
  totalTrades,
  wins,
  losses,
  netProfit,
  onReset,
  className,
}: SessionPerformancePanelProps) {
  const { localize } = useAppTranslations();
  const isLoss = netProfit < 0;

  return (
    <Card
      data-testid="session-performance-panel"
      className={className ?? 'border shadow-sm'}
    >
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium text-muted-foreground">
          <Localize i18n_default_text="Session Performance" />
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-3 gap-2 text-center">
          <div>
            <p className="text-xs text-muted-foreground">
              <Localize i18n_default_text="Total Trades" />
            </p>
            <p className="text-lg font-semibold tabular-nums" data-testid="stat-total-trades">
              {totalTrades}
            </p>
          </div>
          <div>
            <p className="text-xs text-muted-foreground">
              <Localize i18n_default_text="Wins" />
            </p>
            <p className="text-lg font-semibold tabular-nums text-emerald-600 dark:text-emerald-400" data-testid="stat-wins">
              {wins}
            </p>
          </div>
          <div>
            <p className="text-xs text-muted-foreground">
              <Localize i18n_default_text="Losses" />
            </p>
            <p className="text-lg font-semibold tabular-nums text-red-600 dark:text-red-400" data-testid="stat-losses">
              {losses}
            </p>
          </div>
        </div>

        {/* Net Profit/Loss card: red when negative, emerald when >= 0. The
            sign lives before the $ ("-$10.00"), never "-$-…" or "$-…". */}
        <div
          data-testid="stat-net-profit"
          className={`flex items-center justify-between rounded-lg border px-3 py-2 ${
            isLoss
              ? 'border-red-500/60 bg-red-950/40 text-red-600 dark:bg-red-950/60 dark:text-red-400'
              : 'border-emerald-500/60 bg-emerald-950/40 text-emerald-600 dark:bg-emerald-950/60 dark:text-emerald-400'
          }`}
        >
          <span className="text-xs font-medium">
            <Localize i18n_default_text="Net Profit/Loss" />
          </span>
          <span className="flex items-center gap-1 text-base font-bold tabular-nums">
            {isLoss ? (
              <TrendingDown className="h-4 w-4" aria-hidden />
            ) : (
              <TrendingUp className="h-4 w-4" aria-hidden />
            )}
            {formatNetProfit(netProfit)}
          </span>
        </div>

        <Button
          type="button"
          variant="outline"
          size="sm"
          className="w-full"
          data-testid="reset-stats"
          onClick={onReset}
        >
          <RotateCcw className="mr-1 h-3.5 w-3.5" aria-hidden />
          {localize('Reset Stats')}
        </Button>
      </CardContent>
    </Card>
  );
}

export default SessionPerformancePanel;
