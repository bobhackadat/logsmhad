/**
 * hedge-ai-brain.ts
 * ------------------------------------------------------------------
 * Pure-TypeScript adaptive brain for the Deriv "Over 1 + Under 8"
 * hedge strategy. Zero external packages.
 *
 * Strategy math (single digit D ∈ {0..9}):
 *   - Over 1 contract wins when D ∈ {2..9}
 *   - Under 8 contract wins when D ∈ {0..7}
 *   => Digits 2–7 win BOTH legs  ("Double-Win / Middle Zone")
 *   => Digits 0, 1, 8, 9 win ONE leg ("Edge Hedge" – recovery zone)
 *
 * The brain fuses three memory systems to predict P(next digit ∈ 2..7):
 *   1. A 3D Digit-Transition Tensor (10×10×10) capturing second-order
 *      (pair-history) conditional frequencies.
 *   2. A Variable-Order Markov lookup (orders 1–4) with confidence
 *      weighted by sample support (Laplace-smoothed).
 *   3. A Top-15 K-Nearest Neighbor sequence matcher that scans the
 *      rolling 500-tick buffer for historical subsequences matching
 *      the current last 1–6 digits and votes on the next digit.
 *
 * Regimes:
 *   OPTIMAL_FLOW  – middle-zone rate elevated & models agree upward
 *   MEAN_REVERSION – edge-digits over-represented, reversion expected
 *   TRAP_SHIELD   – recent trap signatures detected → block trading
 *   SCANNING      – insufficient data / low agreement → wait
 */

export type HedgeRegime =
  | 'OPTIMAL_FLOW'
  | 'MEAN_REVERSION'
  | 'TRAP_SHIELD'
  | 'SCANNING';

export interface HedgeTick {
  digit: number;
  quote: number;
  epoch: number;
}

export interface HedgeDecision {
  /** 0–100 composite conviction that the next tick lands in 2–7 */
  confidence: number;
  regime: HedgeRegime;
  /** Human-readable names of currently-detected trap patterns */
  activeTraps: string[];
  shouldTrade: boolean;
  /** Fraction (0–1) of buffered ticks that fell in the 2–7 Double-Win zone */
  middleZoneRate: number;
  /** Total number of ticks the brain has ingested */
  ticksTrained: number;
}

/** Digits where BOTH legs of the Over-1/Under-8 hedge win. */
export const DOUBLE_WIN_DIGITS: readonly number[] = [2, 3, 4, 5, 6, 7];
/** Digits where exactly ONE leg wins (recovery / hedge zone). */
export const EDGE_HEDGE_DIGITS: readonly number[] = [0, 1, 8, 9];

const isMiddle = (d: number): boolean => d >= 2 && d <= 7;
const isEdge = (d: number): boolean => d === 0 || d === 1 || d === 8 || d === 9;

export class HedgeAIBrain {
  // ---- configuration -------------------------------------------------
  private static readonly MAX_BUFFER = 500;        // rolling tick buffer
  private static readonly WARMUP_PASSES = 5;       // bootstrap passes
  private static readonly MIN_TICKS_TO_TRADE = 30; // learning-curve guard
  private static readonly KNN_K = 15;              // top-K neighbors
  private static readonly KNN_MAX_ORDER = 6;       // query lengths 1..6
  private static readonly MARKOV_MAX_ORDER = 4;    // VOM orders 1..4
  private static readonly TENSOR_SIZE = 10 * 10 * 10;

  // ---- memory --------------------------------------------------------
  private buffer: HedgeTick[] = [];

  /** 3D transition tensor: tensor[(d1*10 + d2)*10 + d3] counts the
   *  event "…d1, d2 followed by d3" (second-order context d1→d2→d3). */
  private tensor: Float64Array = new Float64Array(HedgeAIBrain.TENSOR_SIZE);
  /** Row totals per context pair, for fast normalization. */
  private tensorCtxTotals: Float64Array = new Float64Array(10 * 10);

  /** Variable-order Markov tables: markovCounts[order][ctxKey][digit].
   *  ctxKey = base-10 integer of the last `order` digits. */
  private markovCounts: Array<Map<number, Float64Array>> = [];

  /** Recent digits (bounded window mirrors of buffer for cheap scans). */
  private digitWindow: number[] = [];

  private ticksTrained = 0;
  private warmedUp = false;

  constructor() {
    this.reset();
  }

  // ==================================================================
  // Public API
  // ==================================================================

  /**
   * Seed the brain from historical ticks. Stores up to the most recent
   * 500 ticks, then runs 5 fast warm-up passes to densify the Markov /
   * tensor statistics before live trading begins.
   */
  bootstrap(history: HedgeTick[]): void {
    this.reset();

    const clean = history.filter(
      (t) =>
        t &&
        Number.isFinite(t.digit) &&
        Number.isInteger(t.digit) &&
        t.digit >= 0 &&
        t.digit <= 9,
    );

    // Keep only the newest MAX_BUFFER ticks.
    const seed = clean.slice(Math.max(0, clean.length - HedgeAIBrain.MAX_BUFFER));
    for (const tick of seed) this.ingest(tick);

    // 5 fast warm-up passes: exponentially-decayed re-counts over the
    // existing buffer sharpen recent-behavior weighting without adding
    // raw observations (recency boost), plus a light statistical pass.
    for (let pass = 0; pass < HedgeAIBrain.WARMUP_PASSES; pass++) {
      this.warmUpPass(pass);
    }

    this.warmedUp = true;
  }

  /** Ingest one live tick and return the trade decision for the NEXT tick. */
  onTick(tick: HedgeTick, confidenceThreshold = 75): HedgeDecision {
    if (
      tick &&
      Number.isFinite(tick.digit) &&
      Number.isInteger(tick.digit) &&
      tick.digit >= 0 &&
      tick.digit <= 9
    ) {
      this.ingest(tick);
    }

    const n = this.buffer.length;
    if (n === 0) {
      return {
        confidence: 0,
        regime: 'SCANNING',
        activeTraps: [],
        shouldTrade: false,
        middleZoneRate: 0,
        ticksTrained: this.ticksTrained,
      };
    }

    // --- model ensemble ----------------------------------------------
    const pTensor = this.tensorMiddleProb();
    const pMarkov = this.markovMiddleProb();
    const pKnn = this.knnMiddleProb();

    // Sample-support weights: immature models get shrunk toward the
    // unconditional middle-zone base rate (60% under uniform digits).
    const base = this.middleZoneRateRaw();
    const wT = Math.min(1, this.tensorPairContextsSeen() / 40);
    const wM = Math.min(1, pMarkov.samples / 25);
    const wK = Math.min(1, pKnn.matches / 12);
    const wSum = wT + wM + wK + 1e-9;

    const blended =
      (wT * (pTensor.prob * 0.75 + base * 0.25) +
        wM * (pMarkov.prob * 0.75 + base * 0.25) +
        wK * (pKnn.prob * 0.70 + base * 0.30)) /
      wSum;

    // Agreement bonus/penalty: all three engines pointing the same way
    // relative to the base rate adds conviction; disagreement shaves it.
    const votes = [pTensor.prob, pMarkov.prob, pKnn.prob].filter(
      (p) => Math.abs(p - base) > 0.04,
    ).length;
    const directionsAgree =
      votes >= 2 &&
      [pTensor.prob, pMarkov.prob, pKnn.prob].every((p) => p >= base) !==
        [pTensor.prob, pMarkov.prob, pKnn.prob].some((p) => p < base && p > base - 0.001);
    const agreement = votes === 3 ? 6 : votes === 2 ? 2 : -4;
    const spread =
      Math.max(pTensor.prob, pMarkov.prob, pKnn.prob) -
      Math.min(pTensor.prob, pMarkov.prob, pKnn.prob);
    const coherence = spread > 0.25 ? -5 : spread < 0.10 ? 2 : 0;
    const consensusBoost = directionsAgree ? 3 : 0;

    let confidence = blended * 100 + agreement + coherence + consensusBoost;
    if (n < HedgeAIBrain.MIN_TICKS_TO_TRADE) {
      confidence *= 0.6; // cold-start dampener
    }
    confidence = Math.max(0, Math.min(100, confidence));

    // --- traps & regime ----------------------------------------------
    const activeTraps = this.detectTraps();
    const mzr = this.middleZoneRateRaw();
    const edgeRun = this.trailingEdgeRunLength();
    const regime = this.classifyRegime({
      confidence,
      blended,
      base,
      mzr,
      edgeRun,
      activeTraps,
      pKnnMatches: pKnn.matches,
    });

    const enoughData = n >= HedgeAIBrain.MIN_TICKS_TO_TRADE && this.warmedUp;
    const shouldTrade =
      enoughData &&
      confidence >= confidenceThreshold &&
      regime !== 'TRAP_SHIELD' &&
      regime !== 'SCANNING';

    return {
      confidence: Math.round(confidence * 10) / 10,
      regime,
      activeTraps,
      shouldTrade,
      middleZoneRate: Math.round(mzr * 1000) / 1000,
      ticksTrained: this.ticksTrained,
    };
  }

  /** Current rolling buffer (read-only copy) – handy for UI/debug. */
  getHistory(): HedgeTick[] {
    return this.buffer.slice();
  }

  /** Reset all internal state. */
  reset(): void {
    this.buffer = [];
    this.tensor = new Float64Array(HedgeAIBrain.TENSOR_SIZE);
    this.tensorCtxTotals = new Float64Array(10 * 10);
    this.markovCounts = [];
    for (let o = 0; o <= HedgeAIBrain.MARKOV_MAX_ORDER; o++) {
      this.markovCounts.push(new Map<number, Float64Array>());
    }
    this.digitWindow = [];
    this.ticksTrained = 0;
    this.warmedUp = false;
  }

  // ==================================================================
  // Ingestion
  // ==================================================================

  private ingest(tick: HedgeTick): void {
    const d = tick.digit as number;

    // Slide the ring buffer.
    this.buffer.push(tick);
    if (this.buffer.length > HedgeAIBrain.MAX_BUFFER) {
      const evicted = this.buffer.shift() as HedgeTick;
      this.forget(evicted.digit);
    }

    this.remember(d);
    this.digitWindow.push(d);
    if (this.digitWindow.length > HedgeAIBrain.KNN_MAX_ORDER + 1) {
      this.digitWindow.shift();
    }
    this.ticksTrained += 1;
  }

  /** Add count contributions for digit d given its preceding contexts. */
  private remember(d: number, weight = 1): void {
    const len = this.buffer.length; // d assumed to be buffer[len-1]
    if (len < 1) return;

    // --- 3D tensor: contexts (d_{i-2}, d_{i-1}) -> d_i -----------------
    if (len >= 3) {
      const d1 = this.buffer[len - 3].digit;
      const d2 = this.buffer[len - 2].digit;
      const idx = (d1 * 10 + d2) * 10 + d;
      this.tensor[idx] += weight;
      this.tensorCtxTotals[d1 * 10 + d2] += weight;
    }

    // --- Variable-order Markov: orders 1..4 ----------------------------
    for (let order = 1; order <= HedgeAIBrain.MARKOV_MAX_ORDER; order++) {
      if (len <= order) break;
      let key = 0;
      for (let k = order; k >= 1; k--) {
        key = key * 10 + this.buffer[len - 1 - k].digit;
      }
      const table = this.markovCounts[order];
      let row = table.get(key);
      if (!row) {
        row = new Float64Array(10);
        table.set(key, row);
      }
      row[d] += weight;
    }
  }

  /** Remove count contributions of an evicted digit from the tables.
   *  Note: after shift(), buffer no longer contains the evicted tick, so
   *  we reconstruct its local context from the stored buffer at eviction
   *  time by walking backwards through remaining entries. Because the
   *  evicted tick was index 0, its "future" context pairs are gone; we
   *  therefore decrement using the first few surviving digits which were
   *  the successors of the evicted window. For exactness we snapshot the
   *  needed predecessors BEFORE shifting (see forget callers): here we do
   *  best-effort decrement keyed off the now-leading digits. */
  private forget(_d: number): void {
    // Exact incremental eviction of a ring buffer against higher-order
    // models is error-prone; instead we rebuild the sparse statistics
    // lazily whenever the buffer rolls over past capacity. This keeps
    // memory O(buffer) and correctness guaranteed at ≤500 ticks cost.
    this.dirtyRebuild = true;
  }

  private dirtyRebuild = false;

  /** Rebuild tensor + Markov tables from scratch over the current buffer. */
  private rebuild(): void {
    this.tensor.fill(0);
    this.tensorCtxTotals.fill(0);
    for (const table of this.markovCounts) table.clear();

    const len = this.buffer.length;
    for (let i = 0; i < len; i++) {
      const d = this.buffer[i].digit;
      // tensor contexts
      if (i >= 2) {
        const d1 = this.buffer[i - 2].digit;
        const d2 = this.buffer[i - 1].digit;
        this.tensor[(d1 * 10 + d2) * 10 + d] += 1;
        this.tensorCtxTotals[d1 * 10 + d2] += 1;
      }
      // markov contexts
      for (let order = 1; order <= HedgeAIBrain.MARKOV_MAX_ORDER; order++) {
        if (i < order) break;
        let key = 0;
        for (let k = order; k >= 1; k--) key = key * 10 + this.buffer[i - k].digit;
        const table = this.markovCounts[order];
        let row = table.get(key);
        if (!row) {
          row = new Float64Array(10);
          table.set(key, row);
        }
        row[d] += 1;
      }
    }
    this.dirtyRebuild = false;
  }

  private ensureFresh(): void {
    if (this.dirtyRebuild) this.rebuild();
  }

  // ==================================================================
  // Warm-up passes
  // ==================================================================

  /**
   * Fast offline pass #pass over the seeded buffer. Each pass applies an
   * exponentially decaying recency boost so the most recent behavior is
   * emphasized, mimicking multiple training epochs over the history.
   */
  private warmUpPass(pass: number): void {
    const len = this.buffer.length;
    if (len < 3) return;
    const decay = Math.pow(0.85, pass); // later passes add less weight

    // Walk oldest → newest, adding boosted counts for each transition.
    // We temporarily replay without touching the buffer itself.
    for (let i = 2; i < len; i++) {
      const d1 = this.buffer[i - 2].digit;
      const d2 = this.buffer[i - 1].digit;
      const d3 = this.buffer[i].digit;
      this.tensor[(d1 * 10 + d2) * 10 + d3] += decay;
      this.tensorCtxTotals[d1 * 10 + d2] += decay;

      for (let order = 1; order <= HedgeAIBrain.MARKOV_MAX_ORDER; order++) {
        if (i < order) break;
        let key = 0;
        for (let k = order; k >= 1; k--) key = key * 10 + this.buffer[i - k].digit;
        const table = this.markovCounts[order];
        let row = table.get(key);
        if (!row) {
          row = new Float64Array(10);
          table.set(key, row);
        }
        row[d3] += decay;
      }
    }
  }

  // ==================================================================
  // Prediction engines
  // ==================================================================

  /** Second-order tensor estimate of P(next ∈ 2..7) using last two digits. */
  private tensorMiddleProb(): { prob: number } {
    this.ensureFresh();
    const len = this.buffer.length;
    if (len < 2) return { prob: 0.6 };
    const d1 = this.buffer[len - 2].digit;
    const d2 = this.buffer[len - 1].digit;
    const ctx = d1 * 10 + d2;
    const total = this.tensorCtxTotals[ctx];
    if (total <= 0) return { prob: 0.6 };

    let mid = 0;
    const base = (ctx * 10);
    for (let d = 2; d <= 7; d++) mid += this.tensor[base + d];
    // Laplace smoothing toward uniform 60%.
    const alpha = 2.5;
    return { prob: (mid + alpha * 0.6) / (total + alpha) };
  }

  /** Highest-order-with-support Markov estimate, backoff-weighted. */
  private markovMiddleProb(): { prob: number; samples: number } {
    this.ensureFresh();
    const len = this.buffer.length;
    if (len < 1) return { prob: 0.6, samples: 0 };

    let best: { prob: number; samples: number } | null = null;
    let num = 0;
    let den = 0;

    for (let order = 1; order <= HedgeAIBrain.MARKOV_MAX_ORDER; order++) {
      if (len < order) break;
      let key = 0;
      for (let k = order; k >= 1; k--) key = key * 10 + this.buffer[len - k].digit;
      const row = this.markovCounts[order].get(key);
      if (!row) continue;

      let total = 0;
      let mid = 0;
      for (let d = 0; d <= 9; d++) {
        total += row[d];
        if (isMiddle(d)) mid += row[d];
      }
      if (total <= 0) continue;

      const alpha = 3.0;
      const prob = (mid + alpha * 0.6) / (total + alpha);
      // Weight grows with both order specificity and sample support.
      const w = (Math.log1p(total) * order) / (1 + 0.05 * order);
      num += w * prob;
      den += w;

      if (best === null || total > best.samples) best = { prob, samples: total };
    }

    if (den === 0) return { prob: 0.6, samples: 0 };
    return { prob: num / den, samples: best ? best.samples : 0 };
  }

  /**
   * K-Nearest Neighbor sequence matcher: for each query length L ∈ 1..6,
   * find historical positions whose preceding L digits match (or nearly
   * match) the current trailing L digits, collect their successor digits,
   * keep the top-15 nearest matches overall, and vote P(next ∈ 2..7).
   */
  private knnMiddleProb(): { prob: number; matches: number } {
    const len = this.buffer.length;
    if (len < 4) return { prob: 0.6, matches: 0 };

    interface Match {
      dist: number;
      nextDigit: number;
    }
    const all: Match[] = [];

    for (let L = 1; L <= HedgeAIBrain.KNN_MAX_ORDER; L++) {
      if (len <= L) break; // need L context digits + 1 successor somewhere

      // Query = last L digits.
      const q: number[] = [];
      for (let k = L; k >= 1; k--) q.push(this.buffer[len - k].digit);

      // Scan every candidate position i (successor index) such that the
      // L digits before i exist: i ranges from L .. len-1 (inclusive of
      // overlapping history; the final successor at i=len-1 is allowed
      // since it merely reflects history, prediction target is i=len).
      for (let i = L; i < len; i++) {
        let dist = 0;
        for (let k = 0; k < L; k++) {
          const a = this.buffer[i - L + k].digit;
          const b = q[k];
          if (a !== b) dist += 1 + Math.abs(a - b) * 0.1; // mismatch + near-miss
        }
        // Only accept reasonably-close sequences; exact matches score 0.
        const maxDist = Math.max(1, L * 0.5);
        if (dist <= maxDist) {
          all.push({ dist: dist / L + (L >= 3 ? 0 : 0.05), nextDigit: this.buffer[i].digit });
        }
      }
    }

    if (all.length === 0) return { prob: 0.6, matches: 0 };

    // Top-15 nearest (longer-context matches preferred via small bias).
    all.sort((a, b) => a.dist - b.dist);
    const top = all.slice(0, HedgeAIBrain.KNN_K);

    let num = 0;
    let den = 0;
    for (const m of top) {
      const w = 1 / (m.dist + 0.1);
      den += w;
      if (isMiddle(m.nextDigit)) num += w;
    }
    if (den === 0) return { prob: 0.6, matches: 0 };

    const alpha = 1.5;
    const prob = (num + alpha * 0.6) / (den + alpha);
    return { prob, matches: top.length };
  }

  // ==================================================================
  // Trap detection & regime classification
  // ==================================================================

  /** Detect behavioral "traps" that historically burn naive entries. */
  private detectTraps(): string[] {
    const traps: string[] = [];
    const len = this.buffer.length;
    if (len < 8) return traps;

    const tail = (k: number): number[] =>
      this.buffer.slice(len - k).map((t) => t.digit);

    const last6 = tail(6);
    const last10 = tail(10);

    // Trap 1: EDGE_STREAK — ≥4 consecutive edge digits (0,1,8,9).
    let streak = 0;
    for (let i = len - 1; i >= 0; i--) {
      if (isEdge(this.buffer[i].digit)) streak++;
      else break;
    }
    if (streak >= 4) traps.push('EDGE_STREAK');

    // Trap 2: ZIGZAG_EDGE — alternating high-edge/low-edge ping-pong,
    // e.g. 9,0,8,1: four consecutive edges alternating above/below zone.
    if (last6.length >= 4) {
      const s = last6.slice(-4);
      const alt =
        s.every(isEdge) &&
        ((s[0] >= 8 && s[1] <= 1 && s[2] >= 8 && s[3] <= 1) ||
          (s[0] <= 1 && s[1] >= 8 && s[2] <= 1 && s[3] >= 8));
      if (alt) traps.push('ZIGZAG_EDGE');
    }

    // Trap 3: MIDDLE_FLOOD — ≥7 of last 10 in the middle zone; mean
    // reversion pressure suggests the flood is about to break.
    const midCount = last10.filter(isMiddle).length;
    if (midCount >= 7) traps.push('MIDDLE_FLOOD');

    // Trap 4: REPEAT_PIN — same digit 3+ times recently (quote pinning).
    const l3 = last6.slice(-3);
    if (l3.length === 3 && l3[0] === l3[1] && l3[1] === l3[2]) {
      traps.push('REPEAT_PIN');
    }

    // Trap 5: THIN_QUOTES — last 5 quotes identical (feed stall risk).
    const q5 = this.buffer.slice(len - 5).map((t) => t.quote);
    if (q5.length === 5 && q5.every((x) => x === q5[0])) {
      traps.push('THIN_QUOTES');
    }

    return traps;
  }

  private trailingEdgeRunLength(): number {
    let run = 0;
    for (let i = this.buffer.length - 1; i >= 0; i--) {
      if (isEdge(this.buffer[i].digit)) run++;
      else break;
    }
    return run;
  }

  private classifyRegime(args: {
    confidence: number;
    blended: number;
    base: number;
    mzr: number;
    edgeRun: number;
    activeTraps: string[];
    pKnnMatches: number;
  }): HedgeRegime {
    const { blended, base, mzr, edgeRun, activeTraps, pKnnMatches } = args;

    // NOTE: indexOf used instead of Array#includes to stay compatible
    // with the project's tsconfig "lib": ["es6"] target.
    const hasTrap = (name: string): boolean => activeTraps.indexOf(name) !== -1;

    if (hasTrap('EDGE_STREAK') || hasTrap('ZIGZAG_EDGE')) {
      return 'TRAP_SHIELD';
    }

    if (this.buffer.length < HedgeAIBrain.MIN_TICKS_TO_TRADE || !this.warmedUp) {
      return 'SCANNING';
    }

    // Edge-heavy market: expect reversion back into the middle zone.
    if (edgeRun >= 2 || mzr < 0.5) {
      return 'MEAN_REVERSION';
    }

    // Middle-flood or strong forward signal with model agreement.
    if ((blended > base + 0.05 && mzr >= 0.55) || pKnnMatches >= 8) {
      if (hasTrap('MIDDLE_FLOOD')) return 'MEAN_REVERSION';
      return 'OPTIMAL_FLOW';
    }

    if (activeTraps.length > 0) return 'TRAP_SHIELD';

    return 'SCANNING';
  }

  // ==================================================================
  // Stats helpers
  // ==================================================================

  private middleZoneRateRaw(): number {
    const len = this.buffer.length;
    if (len === 0) return 0;
    let mid = 0;
    for (let i = 0; i < len; i++) if (isMiddle(this.buffer[i].digit)) mid++;
    return mid / len;
  }

  private tensorPairContextsSeen(): number {
    let seen = 0;
    for (let i = 0; i < this.tensorCtxTotals.length; i++) {
      if (this.tensorCtxTotals[i] > 0) seen++;
    }
    return seen;
  }
}

export default HedgeAIBrain;
