'use client';

import { useEffect, useState } from 'react';
import { Activity, Brain, ShieldAlert, Zap } from 'lucide-react';
import type { DerivWS } from '@deriv/core';
import { useHedgeBot } from '@/hooks/use-hedge-bot';
import { resetBrainMemory } from '@/lib/hedge-ai-brain';

const SHIELD_TRAPS = [
  'EDGE_Z_SPIKE',
  'SINGLE_TICK_FAKEOUT',
  'WHIPSAW_CHOP',
  'BOUNDARY_MAGNET',
  'POST_DIP_COOLDOWN',
];

const REGIME_STYLES: Record<string, string> = {
  OPTIMAL_FLOW: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
  MEAN_REVERSION: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
  TRAP_SHIELD: 'border-red-500/30 bg-red-500/10 text-red-300',
  SCANNING: 'border-slate-500/30 bg-slate-500/10 text-slate-300',
};

interface HedgeBotPanelProps {
  ws: DerivWS | null;
  isConnected: boolean;
  canTrade: boolean;
  symbol: string | null;
  duration: number;
  balance: number | null;
  currency: string;
  pipSize: number;
}

function NumberControl({
  label,
  value,
  onChange,
  min,
  max,
  step = 0.01,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-[11px] text-slate-400">
      <span>{label}</span>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="h-8 w-full rounded-md border border-white/10 bg-[#0f1118] px-2 text-xs tabular-nums text-white outline-none focus:border-emerald-500/60"
      />
    </label>
  );
}

export function HedgeBotPanel({
  ws,
  isConnected,
  canTrade,
  symbol,
  duration,
  balance,
  currency,
  pipSize,
}: HedgeBotPanelProps) {
  const [baseStakePerLeg, setBaseStakePerLeg] = useState(1);
  const [confidenceThreshold, setConfidenceThreshold] = useState(75);
  const [autoCompound, setAutoCompound] = useState(false);
  const [autoCompoundPercent, setAutoCompoundPercent] = useState(2);
  const [maxRecoverySteps, setMaxRecoverySteps] = useState(3);
  const [takeProfit, setTakeProfit] = useState(0);
  const [stopLoss, setStopLoss] = useState(0);
  const bot = useHedgeBot({
    ws,
    isConnected,
    symbol,
    duration,
    pipSize,
    currency,
    baseStake: baseStakePerLeg * 2,
    balance,
    confidenceThreshold,
    autoCompound,
    autoCompoundPercent,
    maxRecoverySteps,
    takeProfit,
    stopLoss,
  });

  useEffect(() => {
    if (!canTrade && bot.isRunning) {
      bot.stopBot('Auto-Bot stopped: trading is unavailable in this view.');
    }
  }, [bot.isRunning, bot.stopBot, canTrade]);

  const status = bot.stopReason
    ? bot.stopReason
    : bot.error
      ? `Bot error: ${bot.error}`
      : !canTrade
        ? 'Auto-Bot requires an authenticated trading view.'
      : !isConnected || !symbol
        ? 'Waiting for a connected market...'
        : bot.isRunning && bot.shouldTrade
          ? 'Executing Over 1 + Under 8 Hedge...'
          : `Scanning for >= ${confidenceThreshold}% Sniper Entry...`;
  const shieldTraps = bot.activeTraps.filter((trap) => SHIELD_TRAPS.includes(trap));

  return (
    <section
      aria-label="Over 1 + Under 8 AI Hedge Bot"
      className="overflow-hidden rounded-xl border border-white/[0.07] bg-[#161922] text-white shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-3 py-3 sm:px-4">
        <div className="flex min-w-0 items-center gap-2">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-emerald-500/10 text-emerald-300">
            <Brain className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <h2 className="text-xs font-semibold tracking-wide">OVER 1 + UNDER 8 AI HEDGE BOT</h2>
            <p className="text-[10px] text-slate-500">{symbol ?? 'No market selected'}</p>
          </div>
        </div>
        <div className="flex shrink-0 gap-2">
          <button
            type="button"
            onClick={() => {
              if (bot.isRunning) {
                bot.stopBot();
              } else {
                bot.resetStopReason();
                bot.startBot();
              }
            }}
            disabled={!bot.isRunning && (!canTrade || !isConnected || !symbol)}
            className={`inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-[11px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              bot.isRunning
                ? 'bg-red-500/15 text-red-300 hover:bg-red-500/25'
                : 'bg-emerald-500 text-[#07120d] hover:bg-emerald-400'
            }`}
          >
            <Zap className="h-3.5 w-3.5" />
            {bot.isRunning ? 'STOP BOT' : 'START AUTO-BOT'}
          </button>
          <button
            type="button"
            onClick={() => symbol && resetBrainMemory(symbol)}
            disabled={!symbol}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-white/10 px-2.5 text-[11px] text-slate-300 transition-colors hover:bg-white/[0.05] disabled:opacity-40"
          >
            <Activity className="h-3.5 w-3.5" />
            Reset Brain
          </button>
        </div>
      </div>

      <div className="space-y-3 p-3 sm:p-4">
        <div
          role="status"
          className={`rounded-md border px-2.5 py-2 text-[11px] ${
            bot.stopReason
              ? 'border-amber-500/25 bg-amber-500/[0.08] text-amber-200'
              : bot.error
                ? 'border-red-500/25 bg-red-500/[0.08] text-red-200'
                : 'border-white/[0.06] bg-[#10131a] text-slate-300'
          }`}
        >
          {status}
          {bot.lastSkipReason && !bot.stopReason && (
            <span className="mt-1 block text-[10px] text-amber-300/80">{bot.lastSkipReason}</span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <div className="rounded-lg border border-white/[0.06] bg-[#10131a] p-2.5">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="text-[10px] uppercase tracking-wide text-slate-500">AI Confidence</span>
              <span className="text-sm font-bold tabular-nums text-white">{Math.round(bot.confidence)}%</span>
            </div>
            <div
              className="h-1.5 overflow-hidden rounded-full bg-white/10"
              role="progressbar"
              aria-label="AI Confidence"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(bot.confidence)}
            >
              <div
                className="h-full rounded-full bg-emerald-400 transition-[width]"
                style={{ width: `${Math.max(0, Math.min(100, bot.confidence))}%` }}
              />
            </div>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#10131a] p-2.5">
            <span className="mb-1 block text-[10px] uppercase tracking-wide text-slate-500">Market Regime</span>
            <span className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-semibold ${REGIME_STYLES[bot.regime]}`}>
              {bot.regime}
            </span>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#10131a] p-2.5">
            <span className="mb-1 block text-[10px] uppercase tracking-wide text-slate-500">2–7 Double-Win Zone</span>
            <span className="text-sm font-bold tabular-nums text-white">
              {Math.round(bot.middleZoneRate * 100)}%
            </span>
            <span className="ml-1 text-[10px] text-slate-500">rolling</span>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-[#10131a] p-2.5">
            <span className="mb-1 block text-[10px] uppercase tracking-wide text-slate-500">Ticks Trained</span>
            <span className="text-sm font-bold tabular-nums text-white">{bot.ticksTrained}</span>
          </div>
        </div>

        {shieldTraps.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5" aria-label="Active trap shields">
            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
            {shieldTraps.map((trap) => (
              <span
                key={trap}
                className="rounded-full border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[9px] font-medium text-amber-200"
              >
                {trap.replace(/_/g, ' ')}
              </span>
            ))}
          </div>
        )}

        <div className="grid grid-cols-2 gap-x-3 gap-y-2 border-t border-white/[0.06] pt-3 sm:grid-cols-4">
          <div>
            <NumberControl
              label="Base Stake Per Leg ($)"
              value={baseStakePerLeg}
              min={0.35}
              onChange={(value) => setBaseStakePerLeg(Math.max(0.35, value || 0.35))}
            />
            <p className="mt-1 text-[9px] text-slate-500">
              Total Cycle Stake = ${(baseStakePerLeg * 2).toFixed(2)}
            </p>
          </div>
          <label className="flex min-w-0 flex-col gap-1 text-[11px] text-slate-400">
            <span>Min AI Confidence ({confidenceThreshold}%)</span>
            <input
              type="range"
              min={50}
              max={95}
              step={1}
              value={confidenceThreshold}
              onChange={(event) => setConfidenceThreshold(Number(event.target.value))}
              aria-label="Minimum AI Confidence"
              className="mt-2 h-4 accent-emerald-400"
            />
            <span className="flex justify-between text-[9px] text-slate-600"><span>50%</span><span>95%</span></span>
          </label>
          <div className="min-w-0">
            <label className="flex h-8 items-center gap-2 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={autoCompound}
                onChange={(event) => setAutoCompound(event.target.checked)}
                className="accent-emerald-400"
              />
              Auto-Compound
            </label>
            <NumberControl
              label="Auto-Compound (%)"
              value={autoCompoundPercent}
              min={0.1}
              max={100}
              step={0.1}
              onChange={(value) => setAutoCompoundPercent(Math.max(0.1, value || 0.1))}
            />
          </div>
          <NumberControl
            label="Max Recovery Steps"
            value={maxRecoverySteps}
            min={1}
            max={6}
            step={1}
            onChange={(value) => setMaxRecoverySteps(Math.max(1, Math.min(6, Math.floor(value || 1))))}
          />
          <NumberControl
            label={`Take Profit (${currency})`}
            value={takeProfit}
            min={0}
            onChange={(value) => setTakeProfit(Math.max(0, value || 0))}
          />
          <NumberControl
            label={`Stop Loss (${currency})`}
            value={stopLoss}
            min={0}
            onChange={(value) => setStopLoss(Math.max(0, value || 0))}
          />
        </div>

        <div className="border-t border-white/[0.06] pt-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Recent Hedge Cycles</h3>
            <span className="text-[9px] text-slate-600">P/L: {bot.netProfit >= 0 ? '+' : '-'}${Math.abs(bot.netProfit).toFixed(2)}</span>
          </div>
          <div className="max-h-36 space-y-1 overflow-y-auto pr-1">
            {bot.cycleLogs.length === 0 ? (
              <p className="rounded-md bg-[#10131a] px-2.5 py-2 text-[10px] text-slate-500">
                Completed hedge cycles will appear here.
              </p>
            ) : (
              [...bot.cycleLogs].reverse().map((cycle) => (
                <div
                  key={cycle.id}
                  className="grid grid-cols-[auto_1fr_auto_auto] items-center gap-2 rounded-md bg-[#10131a] px-2.5 py-1.5 text-[10px]"
                >
                  <span className="text-slate-500">#{cycle.cycleNumber}</span>
                  <span className="text-slate-300">Digit <b className="text-white">{cycle.digit}</b></span>
                  <span className={`rounded-full px-1.5 py-0.5 text-[8px] font-bold ${
                    cycle.outcome === 'DOUBLE_WIN'
                      ? 'bg-emerald-500/10 text-emerald-300'
                      : 'bg-amber-500/10 text-amber-300'
                  }`}>
                    {cycle.outcome === 'DOUBLE_WIN' ? 'DOUBLE WIN' : 'EDGE HEDGE'}
                  </span>
                  <span className="text-right tabular-nums text-slate-400">{cycle.confidence.toFixed(1)}%</span>
                  <span className={`col-start-2 col-end-5 text-right tabular-nums font-medium ${
                    cycle.netProfit >= 0 ? 'text-emerald-300' : 'text-red-300'
                  }`}>
                    {cycle.netProfit >= 0 ? '+' : '-'}${Math.abs(cycle.netProfit).toFixed(2)}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
