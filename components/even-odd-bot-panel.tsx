'use client';

export interface EvenOddBotControls {
  isRunning: boolean;
  martingaleStep: number;
  martingaleMultiplier: number;
  setMartingaleMultiplier: (value: number) => void;
  maxMartingaleSteps: number;
  setMaxMartingaleSteps: (value: number) => void;
  status: string;
  error: string | null;
  canStart: boolean;
  onToggle: () => void;
  onResetBrain: () => void;
}

export function EvenOddBotPanel({
  martingaleMultiplier,
  setMartingaleMultiplier,
  maxMartingaleSteps,
  setMaxMartingaleSteps,
  status,
  error,
}: Pick<
  EvenOddBotControls,
  | 'martingaleMultiplier'
  | 'setMartingaleMultiplier'
  | 'maxMartingaleSteps'
  | 'setMaxMartingaleSteps'
  | 'status'
  | 'error'
>) {
  return (
    <div className="grid grid-cols-2 gap-2 pt-2">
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
      <p
        aria-live="polite"
        className={`col-span-2 truncate text-[11px] ${error ? 'text-destructive' : 'text-muted-foreground'}`}
        title={error ? `Error: ${error}` : status}
      >
        {error ? `Error: ${error}` : status}
      </p>
    </div>
  );
}
