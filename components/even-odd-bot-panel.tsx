'use client';

import { useEffect, useState } from 'react';
import { Activity, Brain, Zap } from 'lucide-react';
import type { DerivWS } from '@deriv/core';
import { useEvenOddBot } from '@/hooks/use-even-odd-bot';
import { resetEvenOddBrainMemory } from '@/lib/even-odd-ai-brain';

interface EvenOddBotPanelProps {
  ws: DerivWS | null;
  isConnected: boolean;
  canTrade: boolean;
  symbol: string | null;
  duration: number;
  stake: string;
  pipSize: number;
}

export function EvenOddBotPanel({
  ws,
  isConnected,
  canTrade,
  symbol,
  duration,
  stake,
  pipSize,
}: EvenOddBotPanelProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [martingaleMultiplier, setMartingaleMultiplier] = useState(2.1);
  const [maxMartingaleSteps, setMaxMartingaleSteps] = useState(4);
  const bot = useEvenOddBot({
    ws,
    isConnected,
    symbol,
    baseStake: Number.parseFloat(stake) || 1,
    duration,
    martingaleMultiplier,
    maxMartingaleSteps,
    isRunning,
    pipSize,
  });

  useEffect(() => {
    if (!canTrade && isRunning) setIsRunning(false);
  }, [canTrade, isRunning]);

  const status = !canTrade
    ? 'Auto-Bot requires an authenticated trading view.'
    : !isConnected || !symbol
      ? 'Waiting for a connected market...'
      : bot.error
        ? `Bot error: ${bot.error}`
        : isRunning
          ? `${bot.side === 'DIGITEVEN' ? 'DIGITEVEN' : 'DIGITODD'} active | ${bot.regime}`
          : 'Scanning Even/Odd parity flow...';

  return (
    <section aria-label="Even/Odd AI Swarm Bot" className="overflow-hidden rounded-xl border border-white/[0.07] bg-[#161922] text-white shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-3 py-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-violet-500/10 text-violet-300">
            <Brain className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <h2 className="text-xs font-semibold tracking-wide">EVEN / ODD 15-AGENT AI SWARM</h2>
            <p className="text-[10px] text-slate-500">{symbol ?? 'No market selected'} | {bot.martingaleStep >= 1 ? `Recovery step ${bot.martingaleStep}` : 'Base step'}</p>
          </div>
        </div>
        <div className="flex shrink-0 gap-2">
          <button
            type="button"
            onClick={() => setIsRunning((running) => !running)}
            disabled={!canTrade || !isConnected || !symbol}
            className={`inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-[11px] font-semibold disabled:cursor-not-allowed disabled:opacity-40 ${
              isRunning ? 'bg-red-500/15 text-red-300' : 'bg-violet-500 text-white'
            }`}
          >
            <Zap className="h-3.5 w-3.5" />
            {isRunning ? 'STOP BOT' : 'START AUTO-BOT'}
          </button>
          <button
            type="button"
            onClick={() => symbol && resetEvenOddBrainMemory(symbol)}
            disabled={!symbol}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 px-2.5 text-[11px] text-slate-300"
          >
            <Activity className="h-3.5 w-3.5" />
            Reset Brain
          </button>
        </div>
      </div>
      <div className="space-y-3 p-3 sm:p-4">
        <div role="status" className="rounded-md border border-white/[0.06] bg-[#10131a] px-2.5 py-2 text-[11px] text-slate-300">
          {status}
          {bot.lastSkipReason && <span className="mt-1 block text-[10px] text-amber-300/80">{bot.lastSkipReason}</span>}
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <label className="flex flex-col gap-1 text-[11px] text-slate-400">
            <span>Martingale</span>
            <input type="number" min={1} step={0.1} value={martingaleMultiplier} onChange={(event) => setMartingaleMultiplier(Math.max(1, Number(event.target.value)))} className="h-8 rounded-md border border-white/10 bg-[#0f1118] px-2 text-xs text-white" />
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-slate-400">
            <span>Max steps</span>
            <input type="number" min={0} max={12} step={1} value={maxMartingaleSteps} onChange={(event) => setMaxMartingaleSteps(Math.max(0, Math.floor(Number(event.target.value))))} className="h-8 rounded-md border border-white/10 bg-[#0f1118] px-2 text-xs text-white" />
          </label>
          <div className="rounded-md border border-white/[0.06] px-2 py-1.5 text-[10px] text-slate-400">
            <span className="block">Confidence</span>
            <strong className="text-sm text-white">{bot.decision.confidence.toFixed(1)}%</strong>
          </div>
          <div className="rounded-md border border-white/[0.06] px-2 py-1.5 text-[10px] text-slate-400">
            <span className="block">Current stake</span>
            <strong className="text-sm text-white">{bot.currentStake.toFixed(2)}</strong>
          </div>
        </div>
      </div>
    </section>
  );
}
