'use client';

export interface EvenOddBotControls {
  isRunning: boolean;
  martingaleStep: number;
  martingaleMultiplier: number;
  setMartingaleMultiplier: (value: number) => void;
  maxMartingaleSteps: number;
  setMaxMartingaleSteps: (value: number) => void;
  takeProfit: number | undefined;
  setTakeProfit: (value: number | undefined) => void;
  stopLoss: number | undefined;
  setStopLoss: (value: number | undefined) => void;
  status: string;
  error: string | null;
  satelliteTicks: number;
  satelliteTag?: string;
  satelliteError: string | null;
  canStart: boolean;
  onToggle: () => void;
  onResetBrain: () => void;
}

export function EvenOddBotPanel({
  martingaleMultiplier,
  setMartingaleMultiplier,
  maxMartingaleSteps,
  setMaxMartingaleSteps,
  takeProfit,
  setTakeProfit,
  stopLoss,
  setStopLoss,
  status,
  error,
  satelliteTicks,
  satelliteTag,
  satelliteError,
}: Pick<
  EvenOddBotControls,
  | 'martingaleMultiplier'
  | 'setMartingaleMultiplier'
  | 'maxMartingaleSteps'
  | 'setMaxMartingaleSteps'
  | 'takeProfit'
  | 'setTakeProfit'
  | 'stopLoss'
  | 'setStopLoss'
  | 'status'
  | 'error'
  | 'satelliteTicks'
  | 'satelliteTag'
  | 'satelliteError'
>) {
  return (
    <div className="space-y-2 pt-2">
      <div className="grid grid-cols-2 gap-2">
        <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
          <span>Martingale Multiplier</span>
          <input
            type="number"
            min={1}
            step={0.1}
            value={martingaleMultiplier}
            onChange={(event) => setMartingaleMultiplier(Math.max(1, Number(event.target.value)))}
            className="h-9 min-w-0 rounded-md border border-border bg-background px-2 text-sm text-foreground"
          />
        </label>
        <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
          <span>Max Martingale Steps</span>
          <input
            type="number"
            min={1}
            max={10}
            step={1}
            value={maxMartingaleSteps}
            onChange={(event) => setMaxMartingaleSteps(Math.min(10, Math.max(1, Math.floor(Number(event.target.value)))))}
            className="h-9 min-w-0 rounded-md border border-border bg-background px-2 text-sm text-foreground"
          />
        </label>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
          <span>Take Profit ($)</span>
          <input
            type="number"
            min={0}
            step={0.5}
            placeholder="Off"
            value={takeProfit ?? ''}
            onChange={(event) => setTakeProfit(
              event.target.value === '' ? undefined : Math.max(0, Number(event.target.value)),
            )}
            className="h-9 min-w-0 rounded-md border border-border bg-background px-2 text-sm text-foreground placeholder:text-muted-foreground/60"
          />
        </label>
        <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
          <span>Stop Loss ($)</span>
          <input
            type="number"
            min={0}
            step={0.5}
            placeholder="Off"
            value={stopLoss ?? ''}
            onChange={(event) => setStopLoss(
              event.target.value === '' ? undefined : Math.max(0, Number(event.target.value)),
            )}
            className="h-9 min-w-0 rounded-md border border-border bg-background px-2 text-sm text-foreground placeholder:text-muted-foreground/60"
          />
        </label>
      </div>
      <p
        aria-live="polite"
        className={`col-span-2 truncate text-[11px] ${error || satelliteError ? 'text-destructive' : 'text-muted-foreground'}`}
        title={error ? `Error: ${error}` : satelliteError ? `Satellite: ${satelliteError}` : status}
      >
        {error ? `Error: ${error}` : status}
        {' · Satellite: '}
        {satelliteTicks.toLocaleString()} ticks
        {satelliteTag ? ` · ${satelliteTag}` : ''}
        {satelliteError ? ` · ${satelliteError}` : ''}
      </p>
    </div>
  );
}
