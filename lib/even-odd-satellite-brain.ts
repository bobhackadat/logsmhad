'use client';

import type { DerivWS, Tick, TicksHistoryResponse } from '@deriv/core';
import { getLastDigit } from '@/lib/digit-stats';
import {
  distillSatelliteAtlas,
  type SatelliteTick,
  type SatelliteUplinkAtlas,
} from './even-odd-satellite-analysis';

export type { SatelliteUplinkAtlas } from './even-odd-satellite-analysis';

const MAX_HARVEST_TICKS = 500_000;
const ARCHIVE_PAGE_SIZE = 5_000;
const DISTILL_INTERVAL_TICKS = 10_000;
const ARCHIVE_INTERVAL_MS = 2_500;
const TELEMETRY_INTERVAL_MS = 15_000;
const CONSTELLATION = [
  'R_10', 'R_25', 'R_50', 'R_75', 'R_100',
  '1HZ10V', '1HZ15V', '1HZ25V', '1HZ50V', '1HZ75V', '1HZ100V',
];

type WorkerResponse =
  | { type: 'atlas'; id: number; atlas: SatelliteUplinkAtlas }
  | { type: 'error'; id: number; message: string };

function atlasStorageKey(symbol: string): string {
  return `satellite_atlas_v3_${encodeURIComponent(symbol)}`;
}

function validAtlas(value: unknown, symbol: string): value is SatelliteUplinkAtlas {
  if (!value || typeof value !== 'object') return false;
  const atlas = value as Partial<SatelliteUplinkAtlas>;
  return atlas.version === 3 && atlas.symbol === symbol
    && Number.isFinite(atlas.totalTicksHarvested)
    && Array.isArray(atlas.digitTensor) && atlas.digitTensor.length === 2_000
    && atlas.digitTensor.every((count) => Number.isFinite(count) && count >= 0)
    && Array.isArray(atlas.championGenome) && atlas.championGenome.length === 40
    && atlas.championGenome.every(Number.isFinite)
    && Array.isArray(atlas.fiveDigitMotifs) && atlas.fiveDigitMotifs.length <= 512
    && atlas.fiveDigitMotifs.every((row) => row && Array.isArray(row.digits) && row.digits.length === 5
      && row.digits.every((digit) => Number.isInteger(digit) && digit >= 0 && digit <= 9))
    && Array.isArray(atlas.suffixAtlas)
    && atlas.suffixAtlas.every((row) => row && typeof row.key === 'string'
      && Number.isFinite(row.even) && Number.isFinite(row.odd))
    && Array.isArray(atlas.streakHazardCurve) && atlas.streakHazardCurve.length === 20
    && Array.isArray(atlas.spectralSignature) && atlas.spectralSignature.length === 31
    && Array.isArray(atlas.causalQuoteMatrix) && atlas.causalQuoteMatrix.length === 10
    && Array.isArray(atlas.trapVulnerabilityMap)
    && Array.isArray(atlas.circadianHourProfile) && atlas.circadianHourProfile.length === 24
    && Array.isArray(atlas.martingaleRiskCurve) && atlas.martingaleRiskCurve.length === 24
    && typeof atlas.crossIndexSyncScore === 'number'
    && typeof atlas.distilledPriors === 'object' && atlas.distilledPriors !== null;
}

function toSatelliteTick(tick: Tick, pipSize: number): SatelliteTick {
  return {
    digit: getLastDigit(tick.quote, tick.pip_size ?? pipSize),
    quote: tick.quote,
    epoch: tick.epoch,
  };
}

function dedupeKey(tick: SatelliteTick): string {
  return `${tick.epoch}:${tick.quote}`;
}

function historyTicks(response: TicksHistoryResponse, pipSize: number): SatelliteTick[] {
  const prices = response.history?.prices ?? [];
  const times = response.history?.times ?? [];
  const ticks: SatelliteTick[] = [];
  for (let index = 0; index < Math.min(prices.length, times.length); index++) {
    const quote = prices[index];
    const epoch = times[index];
    if (Number.isFinite(quote) && Number.isFinite(epoch)) {
      ticks.push({ digit: getLastDigit(quote, pipSize), quote, epoch });
    }
  }
  return ticks.sort((a, b) => a.epoch - b.epoch);
}

export class EvenOddSatelliteBrain {
  private symbol: string | null = null;
  private ws: DerivWS | null = null;
  private pipSize = 2;
  private ticks: SatelliteTick[] = [];
  private seen = new Set<string>();
  private liveQueue: SatelliteTick[] = [];
  private atlas: SatelliteUplinkAtlas | null = null;
  private cachedHarvestTarget = 0;
  private harvestedCount = 0;
  private worker: Worker | null = null;
  private workerReady = false;
  private awaitingDistillation = false;
  private requestId = 0;
  private lastDistilledCount = -1;
  private lastDistilledBufferSize = 0;
  private sweepsCompleted = 0;
  private archiveTimer: ReturnType<typeof setTimeout> | null = null;
  private telemetryTimer: ReturnType<typeof setInterval> | null = null;
  private unsubscribeMessages: (() => void) | null = null;
  private onAtlas: ((atlas: SatelliteUplinkAtlas) => void) | null = null;
  private onCount: ((count: number) => void) | null = null;
  private onError: ((message: string) => void) | null = null;
  private telemetryCursor = 0;
  private readonly telemetryRates = new Map<string, number>();

  start(
    ws: DerivWS,
    symbol: string,
    pipSize: number,
    handlers: {
      onAtlas: (atlas: SatelliteUplinkAtlas) => void;
      onCount: (count: number) => void;
      onError?: (message: string) => void;
    },
  ): void {
    if (this.symbol === symbol && this.ws === ws && this.unsubscribeMessages) {
      this.onAtlas = handlers.onAtlas;
      this.onCount = handlers.onCount;
      this.onError = handlers.onError ?? null;
      if (this.atlas) handlers.onAtlas(this.atlas);
      return;
    }
    const retainMemory = this.symbol === symbol && this.pipSize === pipSize;
    this.stop();
    if (!retainMemory) {
      this.ticks = [];
      this.seen.clear();
      this.liveQueue = [];
      this.atlas = null;
      this.cachedHarvestTarget = 0;
      this.harvestedCount = 0;
      this.sweepsCompleted = 0;
      this.telemetryRates.clear();
      this.lastDistilledCount = -1;
      this.lastDistilledBufferSize = 0;
      this.requestId++;
      this.awaitingDistillation = false;
    }
    this.symbol = symbol;
    this.ws = ws;
    this.pipSize = pipSize;
    this.onAtlas = handlers.onAtlas;
    this.onCount = handlers.onCount;
    this.onError = handlers.onError ?? null;
    this.hydrate();
    this.createWorker();
    this.unsubscribeMessages = ws.onMessage((data) => {
      if (data.msg_type !== 'tick' || !data.tick || typeof data.tick !== 'object') return;
      const tick = data.tick as Tick;
      if (tick.symbol !== this.symbol) return;
      const converted = toSatelliteTick(tick, this.pipSize);
      if (!this.ticks.length) {
        this.liveQueue.push(converted);
        return;
      }
      this.appendLive(converted);
    });
    void this.loadInitialHistory();
    this.telemetryTimer = setInterval(() => { void this.probeNextIndex(); }, TELEMETRY_INTERVAL_MS);
    void this.probeNextIndex();
  }

  stop(): void {
    if (this.archiveTimer) clearTimeout(this.archiveTimer);
    if (this.telemetryTimer) clearInterval(this.telemetryTimer);
    this.archiveTimer = null;
    this.telemetryTimer = null;
    this.unsubscribeMessages?.();
    this.unsubscribeMessages = null;
    this.worker?.terminate();
    this.worker = null;
    this.workerReady = false;
    this.awaitingDistillation = false;
    this.ws = null;
    this.symbol = null;
  }

  resetMemory(): void {
    if (this.symbol) resetSatelliteBrainMemory(this.symbol);
    this.ticks = [];
    this.seen.clear();
    this.liveQueue = [];
    this.atlas = null;
    this.cachedHarvestTarget = 0;
    this.harvestedCount = 0;
    this.sweepsCompleted = 0;
    this.telemetryRates.clear();
    this.lastDistilledCount = -1;
    this.lastDistilledBufferSize = 0;
    this.requestId++;
    this.awaitingDistillation = false;
    this.worker?.postMessage({ type: 'reset', symbol: this.symbol ?? 'R_100' });
    this.onCount?.(0);
    if (this.symbol && this.ws) {
      void this.loadInitialHistory();
    }
  }

  getTicksHarvested(): number {
    return Math.max(this.harvestedCount, this.ticks.length);
  }

  private hydrate(): void {
    if (typeof window === 'undefined' || !this.symbol) return;
    try {
      const raw = window.localStorage.getItem(atlasStorageKey(this.symbol));
      if (!raw || raw.length > 240 * 1024) return;
      const parsed: unknown = JSON.parse(raw);
      if (!validAtlas(parsed, this.symbol)) return;
      this.atlas = parsed;
      this.cachedHarvestTarget = Math.min(parsed.totalTicksHarvested, MAX_HARVEST_TICKS);
      this.harvestedCount = parsed.totalTicksHarvested;
      this.sweepsCompleted = parsed.sweepsCompleted;
      this.onAtlas?.(parsed);
      this.onCount?.(parsed.totalTicksHarvested);
    } catch (error) {
      this.onError?.(`Satellite cache could not be loaded: ${error instanceof Error ? error.message : 'invalid data'}`);
    }
  }

  private createWorker(): void {
    if (typeof Worker === 'undefined') return;
    try {
      this.worker = new Worker(new URL('../workers/even-odd-satellite.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
        const response = event.data;
        if (response.id !== this.requestId) return;
        this.awaitingDistillation = false;
        if (response.type === 'atlas') this.publishAtlas(response.atlas);
        else {
          this.onError?.(response.message);
          this.worker?.terminate();
          this.worker = null;
          this.workerReady = false;
          setTimeout(() => this.requestDistillation(), 0);
        }
      };
      this.worker.onerror = (event) => {
        this.onError?.(`Satellite worker failed: ${event.message || 'unknown worker error'}`);
        this.worker?.terminate();
        this.worker = null;
        this.workerReady = false;
        this.awaitingDistillation = false;
        setTimeout(() => this.requestDistillation(), 0);
      };
      this.worker.postMessage({
        type: 'reset',
        symbol: this.symbol ?? 'R_100',
        ticks: this.ticks,
      });
      this.workerReady = true;
    } catch (error) {
      this.onError?.(`Satellite worker unavailable; using asynchronous fallback: ${error instanceof Error ? error.message : 'worker startup failed'}`);
      this.worker = null;
    }
  }

  private async loadInitialHistory(): Promise<void> {
    const socket = this.ws;
    const symbol = this.symbol;
    if (!socket || !symbol) return;
    try {
      const response = await socket.send<TicksHistoryResponse>({
        ticks_history: symbol,
        count: ARCHIVE_PAGE_SIZE,
        end: 'latest',
        style: 'ticks',
      });
      if (this.symbol !== symbol || this.ws !== socket) return;
      const initial = historyTicks(response, this.pipSize);
      const additions: SatelliteTick[] = [];
      for (const tick of [...initial, ...this.liveQueue]) {
        if (this.seen.has(dedupeKey(tick))) continue;
        this.remember(tick);
        additions.push(tick);
      }
      this.ticks = [...this.ticks, ...additions]
        .sort((a, b) => a.epoch - b.epoch)
        .slice(-MAX_HARVEST_TICKS);
      this.harvestedCount = Math.max(this.harvestedCount, this.ticks.length);
      this.liveQueue = [];
      if (additions.length) {
        this.worker?.postMessage({ type: 'append', ticks: additions });
      }
      this.onCount?.(this.getTicksHarvested());
      this.requestDistillation();
      this.scheduleArchive(initial.length ? ARCHIVE_INTERVAL_MS : 10_000);
    } catch (error) {
      if (this.symbol !== symbol || this.ws !== socket) return;
      this.onError?.(`Satellite history bootstrap failed: ${error instanceof Error ? error.message : 'Deriv request failed'}`);
      this.scheduleArchive(10_000);
    }
  }

  private scheduleArchive(delay: number): void {
    if (this.archiveTimer) clearTimeout(this.archiveTimer);
    this.archiveTimer = setTimeout(() => { void this.harvestArchivePage(); }, delay);
  }

  private async harvestArchivePage(): Promise<void> {
    const socket = this.ws;
    const symbol = this.symbol;
    if (!socket || !symbol || this.ticks.length >= MAX_HARVEST_TICKS) return;
    const earliestEpoch = this.ticks[0]?.epoch;
    if (!Number.isFinite(earliestEpoch) || (earliestEpoch ?? 0) <= 0) {
      void this.loadInitialHistory();
      return;
    }
    try {
      const response = await socket.send<TicksHistoryResponse>({
        ticks_history: symbol,
        count: Math.min(ARCHIVE_PAGE_SIZE, MAX_HARVEST_TICKS - this.ticks.length),
        end: (earliestEpoch as number) - 1,
        style: 'ticks',
      });
      if (this.symbol !== symbol || this.ws !== socket) return;
      const page: SatelliteTick[] = [];
      for (const tick of historyTicks(response, this.pipSize)) {
        if (this.seen.has(dedupeKey(tick))) continue;
        this.remember(tick);
        page.push(tick);
      }
      if (!page.length) return;
      this.ticks = [...page, ...this.ticks].slice(-MAX_HARVEST_TICKS);
      this.harvestedCount = Math.max(this.harvestedCount, this.ticks.length);
      this.sweepsCompleted++;
      this.worker?.postMessage({ type: 'prepend', ticks: page });
      this.onCount?.(this.getTicksHarvested());
      this.requestDistillation();
      this.scheduleArchive(ARCHIVE_INTERVAL_MS);
    } catch (error) {
      if (this.symbol !== symbol || this.ws !== socket) return;
      const message = error instanceof Error ? error.message : 'Deriv archive request failed';
      const rateLimited = /rate.?limit/i.test(message)
        || (typeof error === 'object' && error !== null && 'code' in error
          && /rate.?limit/i.test(String(error.code)));
      this.onError?.(`Satellite archive sweep failed: ${message}`);
      const retryDelay = rateLimited ? Math.min(60_000, ARCHIVE_INTERVAL_MS * 2 ** Math.min(this.sweepsCompleted, 4)) : 10_000;
      this.scheduleArchive(retryDelay);
    }
  }

  private appendLive(tick: SatelliteTick): void {
    if (this.seen.has(dedupeKey(tick))) return;
    this.remember(tick);
    this.ticks.push(tick);
    if (this.ticks.length > this.cachedHarvestTarget) this.harvestedCount++;
    this.harvestedCount = Math.max(this.harvestedCount, this.ticks.length);
    if (this.ticks.length > MAX_HARVEST_TICKS) {
      const removed = this.ticks.shift();
      if (removed) this.seen.delete(dedupeKey(removed));
    }
    this.worker?.postMessage({ type: 'append', ticks: [tick] });
    if (this.getTicksHarvested() - this.lastDistilledCount >= DISTILL_INTERVAL_TICKS
      || this.ticks.length - this.lastDistilledBufferSize >= DISTILL_INTERVAL_TICKS) {
      this.requestDistillation();
    }
    this.onCount?.(this.getTicksHarvested());
  }

  private remember(tick: SatelliteTick): void {
    const key = dedupeKey(tick);
    if (this.seen.has(key)) return;
    this.seen.add(key);
  }

  private requestDistillation(force = false): void {
    const symbol = this.symbol;
    if (!symbol || this.awaitingDistillation || this.ticks.length < 50) return;
    const harvested = this.getTicksHarvested();
    if (!force && this.atlas
      && harvested - this.lastDistilledCount < DISTILL_INTERVAL_TICKS
      && this.ticks.length - this.lastDistilledBufferSize < DISTILL_INTERVAL_TICKS) return;
    this.awaitingDistillation = true;
    this.lastDistilledCount = harvested;
    this.lastDistilledBufferSize = this.ticks.length;
    const id = ++this.requestId;
    const crossIndexSyncScore = this.getCrossIndexSyncScore();
    if (this.worker && this.workerReady) {
      this.worker.postMessage({
        type: 'distill',
        id,
        symbol,
        sweepsCompleted: this.sweepsCompleted,
        crossIndexSyncScore,
      });
      return;
    }
    const snapshot = this.ticks.slice();
    setTimeout(() => {
      void distillSatelliteAtlas(snapshot, symbol, this.sweepsCompleted, crossIndexSyncScore)
        .then((atlas) => {
          if (this.symbol !== symbol || id !== this.requestId) return;
          this.awaitingDistillation = false;
          this.publishAtlas(atlas);
        })
        .catch((error: unknown) => {
          this.awaitingDistillation = false;
          this.onError?.(`Satellite fallback distillation failed: ${error instanceof Error ? error.message : 'analysis error'}`);
        });
    }, 0);
  }

  private publishAtlas(atlas: SatelliteUplinkAtlas): void {
    if (!this.symbol || atlas.symbol !== this.symbol) return;
    if (this.ticks.length < this.cachedHarvestTarget) return;
    atlas.totalTicksHarvested = Math.max(atlas.totalTicksHarvested, this.getTicksHarvested());
    atlas.distilledPriors.totalTicksHarvested = atlas.totalTicksHarvested;
    this.atlas = atlas;
    this.cachedHarvestTarget = Math.min(
      MAX_HARVEST_TICKS,
      Math.max(this.cachedHarvestTarget, atlas.totalTicksHarvested),
    );
    this.onAtlas?.(atlas);
    this.onCount?.(this.getTicksHarvested());
    if (typeof window !== 'undefined') {
      try {
        const serialized = JSON.stringify(atlas);
        if (new TextEncoder().encode(serialized).byteLength <= 240 * 1024) {
          window.localStorage.setItem(atlasStorageKey(this.symbol), serialized);
        } else {
          this.onError?.('Satellite atlas exceeded its 240 KB storage budget and was not cached.');
        }
      } catch (error) {
        this.onError?.(`Satellite atlas could not be cached: ${error instanceof Error ? error.message : 'storage unavailable'}`);
      }
    }
  }

  private async probeNextIndex(): Promise<void> {
    const socket = this.ws;
    const activeSymbol = this.symbol;
    if (!socket || !activeSymbol) return;
    const candidates = CONSTELLATION.filter((symbol) => symbol !== activeSymbol);
    if (!candidates.length) return;
    const symbol = candidates[this.telemetryCursor++ % candidates.length];
    try {
      const response = await socket.send<TicksHistoryResponse>({
        ticks_history: symbol,
        count: 1_000,
        end: 'latest',
        style: 'ticks',
      });
      if (this.symbol !== activeSymbol || this.ws !== socket) return;
      const samples = historyTicks(response, this.pipSize);
      if (!samples.length) return;
      const previousSync = this.getCrossIndexSyncScore();
      this.telemetryRates.set(symbol, samples.filter((tick) => tick.digit % 2 === 0).length / samples.length);
      if (Math.abs(this.getCrossIndexSyncScore() - previousSync) >= 0.025) {
        this.requestDistillation(true);
      }
    } catch (error) {
      if (this.symbol !== activeSymbol || this.ws !== socket) return;
      this.onError?.(`Satellite telemetry probe failed for ${symbol}: ${error instanceof Error ? error.message : 'Deriv request failed'}`);
    }
  }

  private getCrossIndexSyncScore(): number {
    const rates = [...this.telemetryRates.values()];
    if (rates.length < 2) return 0.5;
    const mean = rates.reduce((sum, value) => sum + value, 0) / rates.length;
    const variance = rates.reduce((sum, value) => sum + (value - mean) ** 2, 0) / rates.length;
    return Math.max(0, Math.min(1, 1 - Math.sqrt(variance) * 2));
  }
}

export function resetSatelliteBrainMemory(symbol?: string): void {
  if (typeof window === 'undefined') return;
  try {
    if (symbol) {
      window.localStorage.removeItem(atlasStorageKey(symbol));
      return;
    }
    for (let index = window.localStorage.length - 1; index >= 0; index--) {
      const key = window.localStorage.key(index);
      if (key?.startsWith('satellite_atlas_v3_')) window.localStorage.removeItem(key);
    }
  } catch (error) {
    console.error('Unable to reset satellite brain memory', error);
  }
}
