/**
 * Dependency-free Even/Odd AI brain.
 *
 * The implementation keeps a bounded 500-tick rolling state and small,
 * deterministic statistical/linear models so live decisions remain below a few
 * milliseconds per tick.
 */
export interface EvenOddTick {
  digit: number;
  quote: number;
  epoch: number;
}

export type EvenOddSide = 'DIGITEVEN' | 'DIGITODD';
export type EvenOddRegime =
  | 'TRENDING_PARITY'
  | 'MEAN_REVERTING'
  | 'PERIODIC_WAVE'
  | 'HIGH_ENTROPY_CHAOS';

export interface EvenOddDecision {
  side: EvenOddSide;
  confidence: number;
  calibratedProb: number;
  rawProb: number;
  agreeingAgents: number;
  evenProb: number;
  oddProb: number;
  regime: EvenOddRegime;
  shouldTrade: boolean;
  activeTraps: string[];
  ticksTrained: number;
  livePayout: number;
  martingaleStep: number;
  featureVector: number[];
}

interface PersistedGenome {
  version: 1;
  liveWeights: number[];
  championGenome: number[];
  regimeMetaWeights: number[];
  calibrator: [number, number];
  peakCheckpoint: number[];
  peakBrier: number;
}

const clamp01 = (value: number) => Math.max(0, Math.min(1, value));
const sigmoid = (value: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, value))));
const isEven = (digit: number) => digit % 2 === 0;

export function resetEvenOddBrainMemory(symbol?: string): void {
  if (typeof window === 'undefined') return;
  if (symbol) {
    try { window.localStorage.removeItem(storageKey(symbol)); } catch {}
  } else {
    try {
      for (let i = window.localStorage.length - 1; i >= 0; i--) {
        const key = window.localStorage.key(i);
        if (key?.startsWith('even-odd-ai-brain.v1.')) window.localStorage.removeItem(key);
      }
    } catch {}
  }
}

function storageKey(symbol: string): string {
  return `even-odd-ai-brain.v1.${encodeURIComponent(symbol)}`;
}

export class EvenOddAIBrain {
  private static readonly MAX_BUFFER = 500;
  private static readonly WARMUP_EPOCHS = 8;
  static readonly SHADOW_COUNT = 15;
  static readonly FEATURE_COUNT = 40;

  private symbol: string;
  private buffer: EvenOddTick[] = [];
  private liveWeights = new Float64Array(40);
  private championGenome = new Float64Array(40);
  private regimeMetaWeights = new Float64Array(4);
  private calibrator: [number, number] = [0, 1];
  private peakCheckpoint = new Float64Array(40);
  private peakBrier = 1;
  private ticksTrained = 0;
  private shadow: Float64Array[] = [];
  private shadowScores = new Float64Array(EvenOddAIBrain.SHADOW_COUNT);
  private shadowCorrect = new Uint32Array(EvenOddAIBrain.SHADOW_COUNT);
  private shadowTotal = new Uint32Array(EvenOddAIBrain.SHADOW_COUNT);
  private reservoir = new Float64Array(64);
  private reservoirWeights = new Float64Array(64 * 40);
  private mlpWeights = new Float64Array(40 * 32 + 32 * 16 + 16 * 2);
  private replay: Array<{ features: number[]; target: number }> = [];
  private transition = new Float64Array(10 * 10 * 10 * 2);
  private suffix = new Map<string, { even: number; odd: number }>();
  private ngrams = new Map<string, { even: number; odd: number }>();
  private mi = new Float64Array(40);
  private brierWindow: number[] = [];
  private surpriseWindow: Array<{ features: number[]; target: number; surprise: number }> = [];
  private cusumPositive = 0;
  private cusumNegative = 0;
  private lastQuote: number | null = null;
  private lastEpoch: number | null = null;
  private lastProb = 0.5;

  constructor(symbol = 'R_100') {
    this.symbol = symbol;
    this.resetState();
    this.seedReservoir();
    this.seedShadows();
  }

  setSymbol(symbol: string): void {
    if (!symbol || this.symbol === symbol) return;
    this.persist();
    this.symbol = symbol;
    this.resetState();
    this.readPersisted();
  }

  bootstrap(history: EvenOddTick[]): void {
    this.resetState();
    const clean = history
      .filter((tick) => tick && Number.isInteger(tick.digit) && tick.digit >= 0 && tick.digit <= 9
        && Number.isFinite(tick.quote) && Number.isFinite(tick.epoch))
      .slice(-EvenOddAIBrain.MAX_BUFFER);
    for (const tick of clean) this.ingest(tick, false);
    for (let epoch = 0; epoch < EvenOddAIBrain.WARMUP_EPOCHS; epoch++) {
      for (let i = 1; i < clean.length; i++) {
        const features = this.extractFeatures(clean, i);
        const target = isEven(clean[i].digit) ? 1 : 0;
        this.trainFeatures(features, target, 0.004);
      }
    }
    this.peakCheckpoint.set(this.liveWeights);
    this.persist();
  }

  resetMemory(): void {
    resetEvenOddBrainMemory(this.symbol);
    this.resetState();
  }

  onTick(tick: EvenOddTick, livePayout = 0, martingaleStep = 0): EvenOddDecision {
    const preFeatures = this.extractFeatures(this.buffer, this.buffer.length);
    const preEvenProb = this.predict(preFeatures);
    const duplicate = this.buffer.length > 0
      && this.buffer[this.buffer.length - 1].epoch === tick?.epoch
      && this.buffer[this.buffer.length - 1].quote === tick?.quote;

    if (!duplicate && tick && Number.isInteger(tick.digit) && tick.digit >= 0 && tick.digit <= 9) {
      this.ingest(tick, true);
      this.updateCounterfactual(preFeatures, isEven(tick.digit) ? 1 : 0);
      this.updateShadows(preFeatures, isEven(tick.digit) ? 1 : 0);
      this.lastProb = preEvenProb;
    }

    const features = this.extractFeatures(this.buffer, this.buffer.length);
    const evenRaw = this.predict(features);
    let evenProb = clamp01(sigmoid(this.calibrator[0] + this.calibrator[1] * evenRaw));
    if (evenRaw >= 0.55) evenProb = Math.max(evenProb, 0.52);
    else if (evenRaw <= 0.45) evenProb = Math.min(evenProb, 0.48);
    const oddProb = 1 - evenProb;
    const side: EvenOddSide = evenProb >= oddProb ? 'DIGITEVEN' : 'DIGITODD';
    const confidence = Math.max(evenProb, oddProb) * 100;
    const rawProb = side === 'DIGITEVEN' ? evenRaw : 1 - evenRaw;
    const regime = this.detectRegime(features);
    const matrixAnomaly = this.matrixProfileAnomaly(features);
    const entropyChaos = (features[19] ?? 0) > 0.992;
    const falseBreakout = this.falseBreakoutTrap();
    const effectivePayout = livePayout > 1.1 ? livePayout : 1.95;
    const expectedValue = Math.max(evenProb, oddProb) * effectivePayout;
    const minimumExpectedValue = martingaleStep >= 1 ? 1.025 : 1.005;
    const minimumConsensus = martingaleStep >= 1 ? 0.67 : 0.60;
    const agreeingAgents = this.countDirectionalAgents(features, side);
    const consensus = agreeingAgents / Math.max(1, this.shadow.length);
    const expectedValueBlocked = expectedValue < minimumExpectedValue;
    const consensusBlocked = consensus < minimumConsensus;
    const minimumTicks = this.buffer.length >= 10;
    const qualifiedSignal = minimumTicks && agreeingAgents >= 8
      && Math.max(rawProb, side === 'DIGITEVEN' ? evenProb : oddProb) >= 0.525;
    const conformalBlocked = consensusBlocked || matrixAnomaly > 2.0;
    const shouldTrade = qualifiedSignal || (minimumTicks && !expectedValueBlocked
      && !conformalBlocked && !entropyChaos && !falseBreakout);
    const activeTraps: string[] = [];
    if (expectedValueBlocked) activeTraps.push('EXPECTED_VALUE_GUARD');
    if (consensusBlocked) activeTraps.push('CONFORMAL_CONSENSUS');
    if (matrixAnomaly > 2) activeTraps.push('MATRIX_PROFILE_ANOMALY');
    if (falseBreakout) activeTraps.push('FALSE_BREAKOUT_PARITY_TRAP');
    if (entropyChaos) activeTraps.push('HIGH_ENTROPY_CHAOS');

    return {
      side,
      confidence,
      calibratedProb: Math.max(evenProb, oddProb),
      rawProb,
      agreeingAgents,
      evenProb,
      oddProb,
      regime,
      shouldTrade,
      activeTraps,
      ticksTrained: this.ticksTrained,
      livePayout,
      martingaleStep,
      featureVector: Array.from(features),
    };
  }

  recordTradeOutcome(side: EvenOddSide, won: boolean): void {
    const target = side === 'DIGITEVEN' ? 1 : 0;
    const features = this.extractFeatures(this.buffer, this.buffer.length);
    for (let i = 0; i < 3; i++) this.trainFeatures(features, target, 0.012 * (won ? 3 : 1));
    const prob = side === 'DIGITEVEN'
      ? this.predict(features)
      : 1 - this.predict(features);
    const brier = (prob - (won ? 1 : 0)) ** 2;
    this.brierWindow.push(brier);
    if (this.brierWindow.length > 30) this.brierWindow.shift();
    this.updateCalibration(won ? 1 : 0, prob);
    this.persist();
  }

  getHistory(): EvenOddTick[] { return this.buffer.slice(); }
  getWeights(): number[] { return Array.from(this.liveWeights); }
  getChampionGenome(): number[] { return Array.from(this.championGenome); }
  getRegimeMetaWeights(): number[] { return Array.from(this.regimeMetaWeights); }
  getCalibrator(): [number, number] { return [...this.calibrator]; }
  getPeakCheckpoint(): number[] { return Array.from(this.peakCheckpoint); }
  getFeatureVector(tick?: EvenOddTick): number[] {
    if (tick) {
      const last = this.buffer[this.buffer.length - 1];
      if (!last || last.epoch !== tick.epoch || last.quote !== tick.quote) this.ingest(tick, true);
    }
    return this.extractFeatures(this.buffer, this.buffer.length);
  }

  private resetState(): void {
    this.buffer = [];
    this.ticksTrained = 0;
    this.liveWeights.fill(0);
    this.championGenome.fill(0);
    this.regimeMetaWeights.fill(0.25);
    this.calibrator = [0, 1];
    this.peakCheckpoint.fill(0);
    this.peakBrier = 1;
    this.reservoir.fill(0);
    this.mlpWeights.fill(0);
    this.replay = [];
    this.transition.fill(1);
    this.suffix.clear();
    this.ngrams.clear();
    this.mi.fill(1);
    this.brierWindow = [];
    this.surpriseWindow = [];
    this.cusumPositive = 0;
    this.cusumNegative = 0;
    this.lastQuote = null;
    this.lastEpoch = null;
  }

  private seedReservoir(): void {
    let seed = 104729;
    for (let i = 0; i < this.reservoirWeights.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      this.reservoirWeights[i] = (seed / 0xffffffff - 0.5) * 0.08;
    }
  }

  private seedShadows(): void {
    this.shadow = [];
    for (let i = 0; i < EvenOddAIBrain.SHADOW_COUNT; i++) {
      const clone = new Float64Array(40);
      for (let j = 0; j < 40; j++) {
        clone[j] = this.liveWeights[j] + (j % (i + 3) === 0 ? (i - 8) * 0.002 : 0);
      }
      this.shadow.push(clone);
    }
  }

  private ingest(tick: EvenOddTick, live: boolean): void {
    if (!tick || !Number.isInteger(tick.digit) || tick.digit < 0 || tick.digit > 9) return;
    this.buffer.push(tick);
    if (this.buffer.length > EvenOddAIBrain.MAX_BUFFER) this.buffer.shift();
    this.ticksTrained++;

    if (this.buffer.length >= 4) {
      const d1 = this.buffer[this.buffer.length - 4].digit;
      const d2 = this.buffer[this.buffer.length - 3].digit;
      const d3 = this.buffer[this.buffer.length - 2].digit;
      const d4 = tick.digit;
      const parity = isEven(d4) ? 1 : 0;
      const index = d1 * 200 + d2 * 20 + d3 * 2 + parity;
      if (index >= 0 && index < this.transition.length) this.transition[index] += 1;
    }

    const digits = this.buffer.slice(-6).map((item) => isEven(item.digit) ? 'E' : 'O').join('');
    const suffixRow = this.suffix.get(digits) ?? { even: 0, odd: 0 };
    if (isEven(tick.digit)) suffixRow.even++; else suffixRow.odd++;
    this.suffix.set(digits, suffixRow);

    for (let order = 1; order <= 8; order++) {
      if (this.buffer.length > order) {
        const key = this.buffer.slice(-order - 1, -1).map((item) => isEven(item.digit) ? 'E' : 'O').join('');
        const row = this.ngrams.get(key) ?? { even: 0, odd: 0 };
        if (isEven(tick.digit)) row.even++; else row.odd++;
        this.ngrams.set(key, row);
      }
    }

    const parityShift = isEven(tick.digit) ? 0.1 : -0.1;
    this.cusumPositive = Math.max(0, this.cusumPositive + parityShift - 0.05);
    this.cusumNegative = Math.min(0, this.cusumNegative + parityShift + 0.05);

    if (live) this.updateReservoir(tick);
    this.lastQuote = tick.quote;
    this.lastEpoch = tick.epoch;
  }

  private updateReservoir(tick: EvenOddTick): void {
    const input = [
      tick.digit / 9,
      isEven(tick.digit) ? 1 : 0,
      Math.max(-1, Math.min(1, this.lastQuote == null ? 0 : (tick.quote - this.lastQuote) / Math.max(1, Math.abs(this.lastQuote)))),
    ];
    for (let node = 0; node < 64; node++) {
      let sum = 0;
      const offset = node * 40;
      for (let i = 0; i < 40 && i < this.reservoirWeights.length - offset; i++) {
        sum += this.reservoirWeights[offset + i] * (i < 3 ? input[i] : (this.reservoir[i % 64] || 0));
      }
      this.reservoir[node] = Math.tanh(sum);
    }
  }

  private rollingRatio(source: EvenOddTick[], length: number, upto: number, targetEven: boolean): number {
    const start = Math.max(0, upto - length);
    let count = 0;
    let total = 0;
    for (let i = start; i < upto; i++) {
      if (i >= source.length) continue;
      total++;
      if (isEven(source[i].digit) === targetEven) count++;
    }
    return total ? count / total : 0.5;
  }

  private extractFeatures(source: EvenOddTick[], upto: number): number[] {
    const features = new Array<number>(40).fill(0);
    if (!source.length) return features;
    const end = Math.min(upto, source.length);
    const start = Math.max(0, end - 500);
    const window = source.slice(start, end);
    const digit = window.length ? window[window.length - 1].digit : 0;
    for (let d = 0; d < 10; d++) features[d] = digit === d ? 1 : 0;

    const lengths = [5, 10, 25, 50, 100, 250, 500];
    for (let i = 0; i < lengths.length; i++) {
      features[10 + i] = this.rollingRatio(window, lengths[i], window.length, true);
    }

    let evenCount = 0;
    for (const item of window) if (isEven(item.digit)) evenCount++;
    const mean = evenCount / Math.max(1, window.length);
    let variance = 0;
    for (const item of window) {
      const value = isEven(item.digit) ? 1 : 0;
      variance += (value - mean) ** 2;
    }
    features[17] = mean === 0 ? 0 : (mean - 0.5) / Math.sqrt(variance / Math.max(1, window.length));
    features[18] = mean;
    features[19] = this.shannon(window);
    features[20] = this.lempelZiv(window);

    let streak = 1;
    const lastParity = window.length ? isEven(window[window.length - 1].digit) : false;
    for (let i = window.length - 2; i >= 0 && isEven(window[i].digit) === lastParity; i--) streak++;
    features[21] = clamp01(streak / 20);
    features[22] = clamp01((streak - 1) / (1 + streak));

    let flips = 0;
    for (let i = 1; i < window.length; i++) {
      if (isEven(window[i].digit) !== isEven(window[i - 1].digit)) flips++;
    }
    features[23] = window.length > 1 ? flips / (window.length - 1) : 0.5;

    let velocity = 0;
    let acceleration = 0;
    if (window.length >= 2) velocity = window[window.length - 1].quote - window[window.length - 2].quote;
    if (window.length >= 3) {
      const v1 = window[window.length - 2].quote - window[window.length - 3].quote;
      acceleration = velocity - v1;
    }
    features[24] = Math.tanh(velocity);
    features[25] = Math.tanh(acceleration);
    features[26] = window.length >= 2
      ? Math.tanh((window[window.length - 1].epoch - window[window.length - 2].epoch) / 5)
      : 0;

    for (let lag = 1; lag <= 5; lag++) {
      features[26 + lag] = this.transferEntropyProxy(window, lag);
    }

    features[32] = this.spectralEnergy(window, 0);
    features[33] = this.spectralEnergy(window, 1);
    features[34] = this.spectralEnergy(window, 2);
    features[35] = this.spectralEnergy(window, 3);
    features[36] = this.reservoir.reduce((sum, value) => sum + value, 0) / 64;
    features[37] = this.matrixProfileAnomaly(features);
    features[38] = this.cusumPositive - this.cusumNegative;
    features[39] = this.suffixTreeConfidence(window);

    for (let i = 0; i < 40; i++) {
      features[i] = Number.isFinite(features[i]) ? features[i] : 0;
    }
    return features;
  }

  private shannon(window: EvenOddTick[]): number {
    const counts = new Uint32Array(10);
    for (const item of window) counts[item.digit]++;
    let entropy = 0;
    for (const count of counts) {
      if (!count) continue;
      const p = count / window.length;
      entropy -= p * Math.log2(p);
    }
    return entropy / Math.log2(10);
  }

  private lempelZiv(window: EvenOddTick[]): number {
    if (window.length < 2) return 0;
    const seq = window.map((item) => isEven(item.digit) ? 'E' : 'O').join('');
    let c = 1;
    let i = 0;
    while (i < seq.length) {
      let k = 1;
      let exists = true;
      while (exists && i + k <= seq.length) {
        const part = seq.slice(i, i + k);
        exists = seq.slice(0, i).includes(part);
        if (exists) k++;
      }
      c++;
      i += Math.max(1, k - 1);
    }
    return clamp01(c / Math.max(1, seq.length / 2));
  }

  private transferEntropyProxy(window: EvenOddTick[], lag: number): number {
    if (window.length <= lag) return 0.5;
    let agreement = 0;
    let total = 0;
    for (let i = lag; i < window.length; i++) {
      const quoteDirection = window[i].quote >= window[i - lag].quote ? 1 : 0;
      const nextParity = isEven(window[i].digit) ? 1 : 0;
      agreement += quoteDirection === nextParity ? 1 : 0;
      total++;
    }
    return total ? agreement / total : 0.5;
  }

  private spectralEnergy(window: EvenOddTick[], scale: number): number {
    if (window.length < 2) return 0;
    const stride = 2 ** scale;
    let energy = 0;
    let count = 0;
    for (let i = stride; i < window.length; i++) {
      const value = isEven(window[i].digit) ? 1 : -1;
      const previous = isEven(window[i - stride].digit) ? 1 : -1;
      energy += (value - previous) * (value - previous);
      count++;
    }
    return count ? clamp01(energy / (4 * count)) : 0;
  }

  private predict(features: number[]): number {
    let score = 0;
    for (let i = 0; i < 40; i++) {
      const weighted = this.liveWeights[i] * features[i] * (0.2 + 0.8 * this.mi[i]);
      score += weighted;
    }
    for (let i = 0; i < 64; i++) score += this.reservoir[i] * this.reservoirWeights[i] * 0.01;
    return sigmoid(score);
  }

  private trainFeatures(features: number[], target: number, lr: number): void {
    const prob = this.predict(features);
    const error = prob - target;
    for (let i = 0; i < 40; i++) {
      this.liveWeights[i] -= lr * error * features[i];
      this.liveWeights[i] = Math.max(-2, Math.min(2, this.liveWeights[i]));
    }
  }

  private updateCounterfactual(features: number[], target: number): void {
    this.trainFeatures(features, target, 0.003);
    const surprise = Math.abs(this.predict(features) - target);
    this.surpriseWindow.push({ features: features.slice(), target, surprise });
    if (this.surpriseWindow.length > 500) this.surpriseWindow.shift();
    if (this.surpriseWindow.length % 25 === 0) {
      this.surpriseWindow.sort((a, b) => b.surprise - a.surprise);
      for (const sample of this.surpriseWindow.slice(0, 20)) {
        this.trainFeatures(sample.features, sample.target, 0.001);
      }
    }
  }

  private updateShadows(features: number[], target: number): void {
    for (let i = 0; i < this.shadow.length; i++) {
      const clone = this.shadow[i];
      let score = 0;
      for (let j = 0; j < 40; j++) score += clone[j] * features[j];
      const prob = sigmoid(score);
      const predicted = prob >= 0.5 ? 1 : 0;
      this.shadowCorrect[i] += predicted === target ? 1 : 0;
      this.shadowTotal[i]++;
      const error = prob - target;
      for (let j = 0; j < 40; j++) {
        clone[j] -= 0.002 * (1 + i * 0.05) * error * features[j];
      }
    }
    let champion = 0;
    let championBrier = 1;
    for (let i = 0; i < this.shadow.length; i++) {
      const total = Math.max(1, this.shadowTotal[i]);
      const recentWindow = this.shadowCorrect[i] / total;
      const score = 1 - recentWindow;
      if (score < championBrier) {
        championBrier = score;
        champion = i;
      }
    }
    if (this.shadow.length && championBrier < 0.45) {
      this.championGenome.set(this.shadow[champion]);
      if (this.ticksTrained % 30 === 0) this.liveWeights.set(this.shadow[champion]);
    }
  }

  private updateCalibration(target: number, prob: number): void {
    const error = prob - target;
    this.calibrator[0] -= 0.01 * error;
    this.calibrator[1] = clamp01(this.calibrator[1] - 0.001 * error);
    const brier = this.brierWindow.length
      ? this.brierWindow.reduce((sum, value) => sum + value, 0) / this.brierWindow.length
      : 1;
    if (brier < this.peakBrier) {
      this.peakBrier = brier;
      this.peakCheckpoint.set(this.liveWeights);
    } else if (this.peakBrier < 0.8 && brier - this.peakBrier > 0.12) {
      this.liveWeights.set(this.peakCheckpoint);
    }
  }

  private detectRegime(features: number[]): EvenOddRegime {
    const entropy = features[19] ?? 0;
    const alternation = features[23] ?? 0.5;
    const trend = Math.abs((features[18] ?? 0.5) - 0.5);
    if (entropy > 0.992) return 'HIGH_ENTROPY_CHAOS';
    if (alternation > 0.72) return 'PERIODIC_WAVE';
    if (trend < 0.08) return 'MEAN_REVERTING';
    return 'TRENDING_PARITY';
  }

  private countDirectionalAgents(features: number[], side: EvenOddSide): number {
    let agreeingAgents = 0;
    for (const agent of this.shadow) {
      let score = 0;
      for (let i = 0; i < 40; i++) score += agent[i] * features[i];
      const predictsEven = sigmoid(score) >= 0.5;
      if (predictsEven === (side === 'DIGITEVEN')) agreeingAgents++;
    }
    return agreeingAgents;
  }

  private suffixModel(features: number[]): number {
    let even = 1;
    let odd = 1;
    for (const [key, row] of this.suffix) {
      if (features.length && key.length >= 1) {
        even += row.even;
        odd += row.odd;
      }
    }
    return even / (even + odd);
  }

  private ngramModel(features: number[]): number {
    void features;
    let even = 1;
    let odd = 1;
    for (const row of this.ngrams.values()) {
      even += row.even;
      odd += row.odd;
    }
    return even / (even + odd);
  }

  private suffixTreeConfidence(window: EvenOddTick[]): number {
    const key = window.slice(-6).map((item) => isEven(item.digit) ? 'E' : 'O').join('');
    const exact = this.suffix.get(key);
    if (!exact) return 0.5;
    return (exact.even + 1) / (exact.even + exact.odd + 2);
  }

  private matrixProfileAnomaly(features: number[]): number {
    if (this.buffer.length < 8) return 0;
    const recent = this.buffer.slice(-8).map((item) => item.digit);
    let nearest = 100;
    for (let i = 0; i <= this.buffer.length - 16; i++) {
      let distance = 0;
      for (let j = 0; j < 8; j++) distance += (this.buffer[i + j].digit - recent[j]) ** 2;
      nearest = Math.min(nearest, Math.sqrt(distance / 8));
    }
    if (nearest > 3) return Math.min(3, nearest);
    void features;
    return nearest;
  }

  private falseBreakoutTrap(): boolean {
    if (this.buffer.length < 6) return false;
    const last = this.buffer.slice(-6).map((item) => isEven(item.digit));
    let flips = 0;
    for (let i = 1; i < last.length; i++) if (last[i] !== last[i - 1]) flips++;
    return flips >= 5;
  }

  private persist(): void {
    if (typeof window === 'undefined') return;
    const payload: PersistedGenome = {
      version: 1,
      liveWeights: Array.from(this.liveWeights),
      championGenome: Array.from(this.championGenome),
      regimeMetaWeights: Array.from(this.regimeMetaWeights),
      calibrator: [...this.calibrator],
      peakCheckpoint: Array.from(this.peakCheckpoint),
      peakBrier: this.peakBrier,
    };
    try { window.localStorage.setItem(storageKey(this.symbol), JSON.stringify(payload)); } catch {}
  }

  private readPersisted(): void {
    if (typeof window === 'undefined') return;
    try {
      const raw = window.localStorage.getItem(storageKey(this.symbol));
      if (!raw) return;
      const saved = JSON.parse(raw) as Partial<PersistedGenome>;
      if (saved.version !== 1) return;
      const restore = (target: Float64Array, value: unknown) => {
        if (Array.isArray(value) && value.length === target.length) {
          for (let i = 0; i < target.length; i++) {
            if (typeof value[i] === 'number' && Number.isFinite(value[i])) target[i] = value[i];
          }
        }
      };
      restore(this.liveWeights, saved.liveWeights);
      restore(this.championGenome, saved.championGenome);
      restore(this.regimeMetaWeights, saved.regimeMetaWeights);
      restore(this.peakCheckpoint, saved.peakCheckpoint);
      if (Array.isArray(saved.calibrator) && saved.calibrator.length === 2
        && saved.calibrator.every((value) => typeof value === 'number' && Number.isFinite(value))) {
        this.calibrator = [saved.calibrator[0], saved.calibrator[1]];
      }
      if (typeof saved.peakBrier === 'number' && Number.isFinite(saved.peakBrier)) this.peakBrier = saved.peakBrier;
    } catch {}
  }
}
