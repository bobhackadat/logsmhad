import { distillSatelliteAtlas, type SatelliteTick } from '../lib/even-odd-satellite-analysis';

type WorkerRequest =
  | { type: 'reset'; symbol: string; ticks?: SatelliteTick[] }
  | { type: 'append'; ticks: SatelliteTick[] }
  | { type: 'prepend'; ticks: SatelliteTick[] }
  | { type: 'distill'; id: number; symbol: string; sweepsCompleted: number; crossIndexSyncScore: number };

let ticks: SatelliteTick[] = [];
let currentSymbol = 'R_100';

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const message = event.data;
  if (message.type === 'reset') {
    currentSymbol = message.symbol;
    ticks = message.ticks?.slice() ?? [];
    return;
  }
  if (message.type === 'append') {
    ticks.push(...message.ticks);
    if (ticks.length > 500_000) ticks.splice(0, ticks.length - 500_000);
    return;
  }
  if (message.type === 'prepend') {
    ticks = [...message.ticks, ...ticks].slice(-500_000);
    return;
  }
  try {
    void distillSatelliteAtlas(
      ticks,
      message.symbol || currentSymbol,
      message.sweepsCompleted,
      message.crossIndexSyncScore,
    ).then((atlas) => {
      self.postMessage({ type: 'atlas', id: message.id, atlas });
    }).catch((error: unknown) => {
      self.postMessage({
        type: 'error',
        id: message.id,
        message: error instanceof Error ? error.message : 'Satellite distillation failed',
      });
    });
  } catch (error) {
    self.postMessage({
      type: 'error',
      id: message.id,
      message: error instanceof Error ? error.message : 'Satellite distillation failed',
    });
  }
};
