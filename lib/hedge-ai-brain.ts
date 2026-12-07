/**
 * hedge-ai-brain.ts
 * ------------------------------------------------------------------
 * Pure-TypeScript adaptive brain for the Deriv "Over 3 + Under 6"
 * hedge strategy. Zero external packages.
 *
 * Strategy math (single digit D ∈ {0..9}):
 *   - Over 3 contract wins when D ∈ {4..9}
 *   - Under 6 contract wins when D ∈ {0..5}
 *   => Digits 4, 5 win BOTH legs ("Double-Win / Middle Zone")
 *   => Digits 0–3, 6–9 win ONE leg ("Edge Hedge" – recovery zone)
 *
 * The brain fuses three memory systems to predict P(next digit ∈ {4, 5}):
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
 *
 * Adversary Shield (5 traps → TRAP_SHIELD + shouldTrade = false):
 *   EDGE_Z_SPIKE        – edge-cluster (0–3,6–9) Z-score > 2.0σ
 *   SINGLE_TICK_FAKEOUT – isolated middle digit right after ≥3 edges
 *   WHIPSAW_CHOP        – Edge-Middle-Edge-Middle alternation in last 6
 *   BOUNDARY_MAGNET     – boundary digits 3/6 appear ≥4× in last 10
 *   POST_DIP_COOLDOWN   – after a non-double-win cycle: 3-tick cooldown
 *                         plus a +5% stricter confidence bar per strike
 *
 * Self-Learning MLP (12 → 8 → 1):
 *   A tiny fully-connected network refines P(next ∈ {4, 5}) from 12
 * normalized features (rolling 10/25/50/100/250 middle-zone ratios,
 *   trailing edge-streak length, edge Z-score, boundary 3/6 count, and
 *   the tensor / Markov / KNN model probabilities). It is trained online
 *   via Counterfactual "What-If" Learning: every time a new tick lands,
 *   the brain replays the prediction it would have made for that digit
 *   and applies one Adam update toward the true outcome; bootstrap also
 *   runs several offline epochs over the seeded history. Its output is
 * blended into the composite confidence. Per-symbol checkpoints persist
 * the live and best-calibrated weights in browser localStorage.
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
  /** 0–100 composite conviction that the next tick lands in 4 or 5 */
  confidence: number;
  regime: HedgeRegime;
  /** Human-readable names of currently-detected trap patterns */
  activeTraps: string[];
  shouldTrade: boolean;
  /** Fraction (0–1) of buffered ticks that fell in the 4–5 Double-Win zone */
  middleZoneRate: number;
  /** Total number of ticks the brain has ingested */
  ticksTrained: number;
}

/** Digits where BOTH legs of the Over-3/Under-6 hedge win. */
export const DOUBLE_WIN_DIGITS: readonly number[] = [4, 5];
/** Digits where exactly ONE leg wins (recovery / hedge zone). */
export const EDGE_HEDGE_DIGITS: readonly number[] = [0, 1, 2, 3, 6, 7, 8, 9];

const DOUBLE_WIN_BASE_RATE = DOUBLE_WIN_DIGITS.length / 10;
const isMiddle = (d: number): boolean => d === 4 || d === 5;
const isLowEdge = (d: number): boolean => d >= 0 && d <= 3;
const isHighEdge = (d: number): boolean => d >= 6 && d <= 9;
const isEdge = (d: number): boolean => isLowEdge(d) || isHighEdge(d);

/** Number of normalized input features fed to the self-learning MLP. */
export const HEDGE_MLP_FEATURE_COUNT = 12;

/**
 * ------------------------------------------------------------------
 * HedgeMLP — a lightweight, dependency-free 12 → 8 → 1 multilayer
 * perceptron used by HedgeAIBrain for online self-learning.
 *
 *   Input  : 12 normalized features describing the recent digit flow
 *            (rolling middle-zone ratios, edge streak, Z-score,
 *             boundary 3/6 count, tensor / Markov / KNN probabilities).
 *   Hidden : 8 tanh units.
 *   Output : 1 sigmoid unit ≈ P(next digit ∈ {4, 5}).
 *
 * Training uses plain backpropagation with Adam (bias-corrected) and
 * binary cross-entropy loss. Weights are seeded deterministically from
 * an internal LCG so every brain instance starts from the same small
 * symmetric init (He-style scaling), keeping behavior reproducible.
 *
 * ------------------------------------------------------------------
 */
export class HedgeMLP {
  static readonly N_INPUT = 12;
  static readonly N_HIDDEN = 8;
  static readonly N_OUTPUT = 1;

  /** W1[j][i] — hidden weight from input i to hidden unit j. */
  private w1: Float64Array[];
  private b1: Float64Array;
  /** W2[k][j] — output weight from hidden unit j to output k. */
  private w2: Float64Array[];
  private b2: Float64Array;

  // Adam moment accumulators (flattened parameter order: w1,b1,w2,b2).
  private m: Float64Array;
  private v: Float64Array;
  private t = 0;

  private lr: number;
  private beta1 = 0.9;
  private beta2 = 0.999;
  private eps = 1e-8;

  /** Total Adam updates applied since construction/reset. */
  get trainSteps(): number {
    return this.t;
  }

  constructor(learningRate = 0.01) {
    this.lr = learningRate;
    const nIn = HedgeMLP.N_INPUT;
    const nH = HedgeMLP.N_HIDDEN;
    const nOut = HedgeMLP.N_OUTPUT;

    let seed = 0x2f6e2b1 >>> 0; // fixed seed → deterministic init
    const rand = (): number => {
      // Numerical Recipes LCG in uint32 space, mapped to [-1, 1).
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed / 0xffffffff) * 2 - 1;
    };

    const scaleIn = Math.sqrt(2 / nIn);
    const scaleOut = Math.sqrt(2 / nH);

    this.w1 = [];
    this.b1 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) {
      const row = new Float64Array(nIn);
      for (let i = 0; i < nIn; i++) row[i] = rand() * scaleIn;
      this.w1.push(row);
    }
    this.w2 = [];
    this.b2 = new Float64Array(nOut);
    for (let k = 0; k < nOut; k++) {
      const row = new Float64Array(nH);
      for (let j = 0; j < nH; j++) row[j] = rand() * scaleOut;
      this.w2.push(row);
    }

    const nParams = nH * nIn + nH + nOut * nH + nOut;
    this.m = new Float64Array(nParams);
    this.v = new Float64Array(nParams);
  }

  /** Forward pass: returns { y, x, a1, z2 } cached for backprop. */
  predict(features: Float64Array | number[]): {
    y: number;
    x: Float64Array;
    a1: Float64Array;
    z2: number;
  } {
    const nIn = HedgeMLP.N_INPUT;
    const nH = HedgeMLP.N_HIDDEN;

    const x = new Float64Array(nIn);
    for (let i = 0; i < nIn; i++) {
      const f = features.length > i ? features[i] : 0;
      x[i] = Number.isFinite(f) ? Math.max(-4, Math.min(4, f)) : 0;
    }

    const a1 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) {
      const w = this.w1[j];
      let s = this.b1[j];
      for (let i = 0; i < nIn; i++) s += w[i] * x[i];
      a1[j] = Math.tanh(s);
    }

    let z2 = this.b2[0];
    const wo = this.w2[0];
    for (let j = 0; j < nH; j++) z2 += wo[j] * a1[j];
    const y = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z2))));

    return { y, x, a1, z2 };
  }

  /** Convenience: forward pass returning only the probability. */
  probability(features: Float64Array | number[]): number {
    return this.predict(features).y;
  }

  /** Copy the trainable parameters in a stable, serializable order. */
  getWeights(): number[] {
    const weights: number[] = [];
    for (const row of this.w1) for (const value of row) weights.push(value);
    for (const value of this.b1) weights.push(value);
    for (const row of this.w2) for (const value of row) weights.push(value);
    for (const value of this.b2) weights.push(value);
    return weights;
  }

  /** Restore serialized parameters and clear Adam history from the old model. */
  setWeights(weights: number[]): boolean {
    const expected = HedgeMLP.N_INPUT * HedgeMLP.N_HIDDEN
      + HedgeMLP.N_HIDDEN
      + HedgeMLP.N_HIDDEN * HedgeMLP.N_OUTPUT
      + HedgeMLP.N_OUTPUT;
    if (weights.length !== expected || !weights.every(Number.isFinite)) return false;

    let p = 0;
    for (const row of this.w1) for (let i = 0; i < row.length; i++) row[i] = weights[p++];
    for (let i = 0; i < this.b1.length; i++) this.b1[i] = weights[p++];
    for (const row of this.w2) for (let i = 0; i < row.length; i++) row[i] = weights[p++];
    for (let i = 0; i < this.b2.length; i++) this.b2[i] = weights[p++];
    this.m.fill(0);
    this.v.fill(0);
    this.t = 0;
    return true;
  }

  /**
   * One supervised Adam update for a single sample (x → target ∈ [0,1]).
   * Loss: binary cross-entropy with logistic output, tanh hidden layer.
   */
  trainStep(features: Float64Array | number[], target: number): number {
    const nIn = HedgeMLP.N_INPUT;
    const nH = HedgeMLP.N_HIDDEN;

    const { y, x, a1 } = this.predict(features);
    const tClamped = Math.max(0, Math.min(1, target));

    // dL/dz2 for BCE + sigmoid = (y - target).
    const dz2 = y - tClamped;

    // --- gradients ----------------------------------------------------
    const gw2 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) gw2[j] = dz2 * a1[j];
    const gb2 = dz2;

    const ga1 = new Float64Array(nH);
    const wo = this.w2[0];
    for (let j = 0; j < nH; j++) ga1[j] = dz2 * wo[j];

    const gw1: Float64Array[] = [];
    const gb1 = new Float64Array(nH);
    for (let j = 0; j < nH; j++) {
      // tanh' = 1 - a1²
      const da = ga1[j] * (1 - a1[j] * a1[j]);
      gb1[j] = da;
      const g = new Float64Array(nIn);
      for (let i = 0; i < nIn; i++) g[i] = da * x[i];
      gw1.push(g);
    }

    // --- Adam apply (flat param layout: w1 rows, b1, w2 row, b2) ------
    this.t += 1;
    const c1 = 1 - Math.pow(this.beta1, this.t);
    const c2 = 1 - Math.pow(this.beta2, this.t);
    let p = 0;

    const step = (grad: number): number => {
      this.m[p] = this.beta1 * this.m[p] + (1 - this.beta1) * grad;
      this.v[p] = this.beta2 * this.v[p] + (1 - this.beta2) * grad * grad;
      const mhat = this.m[p] / c1;
      const vhat = this.v[p] / c2;
      p += 1;
      return this.lr * (mhat / (Math.sqrt(vhat) + this.eps));
    };

    for (let j = 0; j < nH; j++) {
      const wrow = this.w1[j];
      const grow = gw1[j];
      for (let i = 0; i < nIn; i++) wrow[i] -= step(grow[i]);
    }
    for (let j = 0; j < nH; j++) this.b1[j] -= step(gb1[j]);
    const wout = this.w2[0];
    for (let j = 0; j < nH; j++) wout[j] -= step(gw2[j]);
    this.b2[0] -= step(gb2);

    return dz2 * dz2; // per-sample squared error, useful for diagnostics
  }

  /** Reset all weights/moment state back to the deterministic init. */
  reset(learningRate?: number): void {
    const fresh = new HedgeMLP(learningRate ?? this.lr);
    this.w1 = fresh.w1;
    this.b1 = fresh.b1;
    this.w2 = fresh.w2;
    this.b2 = fresh.b2;
    this.m = fresh.m;
    this.v = fresh.v;
    this.t = 0;
  }
}

export class HedgeAIBrain {
  // ---- configuration -------------------------------------------------
  private static readonly MAX_BUFFER = 500;        // rolling tick buffer
  private static readonly WARMUP_PASSES = 5;       // bootstrap passes
  private static readonly MIN_TICKS_TO_TRADE = 30; // learning-curve guard
  private static readonly KNN_K = 15;              // top-K neighbors
  private static readonly KNN_MAX_ORDER = 6;       // query lengths 1..6
  private static readonly MARKOV_MAX_ORDER = 4;    // VOM orders 1..4
  private static readonly TENSOR_SIZE = 10 * 10 * 10;

  // ---- Self-learning MLP (12 → 8 → 1) tuning --------------------------
  private static readonly MLP_LR = 0.01;              // Adam learning rate
  private static readonly MLP_BOOTSTRAP_EPOCHS = 3;   // offline epochs
  private static readonly MLP_BLEND_W_MIN = 0.10;     // trust floor
  private static readonly MLP_BLEND_W_MAX = 0.30;     // trust ceiling
  private static readonly PERSIST_EVERY_STEPS = 25;
  private static readonly CALIBRATION_WINDOW = 50;
  private static readonly MIN_CALIBRATION_SAMPLES = 8;
  private static readonly CALIBRATION_DEGRADATION = 0.12;
  private static readonly STORAGE_PREFIX = 'over3_under6_hedge-ai-brain.v1.';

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

  // ---- self-learning MLP state ---------------------------------------
  /** 12 → 8 → 1 network trained via counterfactual what-if learning. */
  private mlp: HedgeMLP = new HedgeMLP(HedgeAIBrain.MLP_LR);
  /** Counterfactual replay cursor (bootstrap trains across passes). */
  private mlpReplayIndex = 0;
  private symbol: string | undefined;
  private peakCheckpointWeights: number[] = [];
  private peakBrier: number | null = null;
  private calibrationScores: number[] = [];
  private lastPersistedTrainSteps = 0;

  // ---- Post-Dip Cooldown (Adversary Shield trap #5) ------------------
  /** Remaining live ticks during which trading is blocked after a dip. */
  private cooldownTicksRemaining = 0;
  /** Number of consecutive losing cycles → each adds +5% to the bar. */
  private strictPenaltyStacks = 0;

  constructor(symbol?: string) {
    this.reset();
    this.activate();
    if (symbol) this.setSymbol(symbol);
  }

  /** Register this instance for symbol-scoped memory resets. */
  activate(): void {
    brainInstances.add(this);
  }

  /** Remove this instance from the reset registry when its owner unmounts. */
  dispose(): void {
    brainInstances.delete(this);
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
    this.resetState(false);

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
    // The MLP is also trained here: each pass continues the
    // counterfactual "what-if" replay over the seeded history so the
    // network arrives at live trading already fit to recent behavior.
    this.mlpReplayIndex = 0;
    for (let pass = 0; pass < HedgeAIBrain.WARMUP_PASSES; pass++) {
      this.warmUpPass(pass);
      if (pass < HedgeAIBrain.MLP_BOOTSTRAP_EPOCHS) this.mlpBootstrapEpoch(pass);
    }

    this.warmedUp = true;
    this.persistWeights();
  }

  /** Switch the brain to the saved MLP state for a Volatility symbol. */
  setSymbol(symbol: string): void {
    this.activate();
    if (this.symbol === symbol) return;
    this.persistWeights();
    this.symbol = symbol;
    this.resetState(true);
    this.peakCheckpointWeights = [];
    this.peakBrier = null;
    this.calibrationScores = [];
    const stored = this.readStoredWeights();
    if (stored) {
      if (this.mlp.setWeights(stored.liveWeights)) {
        this.peakCheckpointWeights = stored.peakCheckpointWeights;
        this.peakBrier = stored.peakBrier;
        this.calibrationScores = stored.calibrationScores.slice(-HedgeAIBrain.CALIBRATION_WINDOW);
      } else {
        console.warn('[HedgeAIBrain] Ignoring invalid saved weights', { symbol });
      }
    }
    this.lastPersistedTrainSteps = this.mlp.trainSteps;
  }

  /** Ingest one live tick and return the trade decision for the NEXT tick. */
  onTick(tick: HedgeTick, confidenceThreshold = 75): HedgeDecision {
    // Counterfactual "What-If" Learning: snapshot the state as it was
    // BEFORE this tick arrived so we can replay "what would I have
    // predicted?" once the new digit lands, then train on the truth.
    const preLen = this.buffer.length;
    const preSnapshot =
      preLen >= 2 ? this.buffer.slice(Math.max(0, preLen - 12)).map((t) => t.digit) : null;

    if (
      tick &&
      Number.isFinite(tick.digit) &&
      Number.isInteger(tick.digit) &&
      tick.digit >= 0 &&
      tick.digit <= 9
    ) {
      this.ingest(tick);
      // A valid live tick advances the post-dip cooldown countdown.
      if (this.cooldownTicksRemaining > 0) this.cooldownTicksRemaining -= 1;

      // The next digit has landed → run the what-if replay: features
      // from the pre-tick context, label from the actual digit.
      if (preSnapshot) this.mlpCounterfactualTrain(preSnapshot, tick.digit);
      if (this.mlp.trainSteps - this.lastPersistedTrainSteps >= HedgeAIBrain.PERSIST_EVERY_STEPS) {
        this.persistWeights();
      }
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
    // Unconditional 20% double-win base rate under uniform digits.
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

    // --- self-learning MLP (12 → 8 → 1) --------------------------------
    // Extract the 12 normalized flow features and blend the network's
    // P(next ∈ {4, 5}) into the composite confidence. The blend weight
    // ramps up with training maturity so a cold net can't swing trades.
    const mlpFeatures = this.extractMlpFeatures({
      pTensor: pTensor.prob,
      pMarkov: pMarkov.prob,
      pKnn: pKnn.prob,
    });
    const pMlp = this.mlp.probability(mlpFeatures);
    const mlpTrust = Math.min(
      HedgeAIBrain.MLP_BLEND_W_MAX,
      HedgeAIBrain.MLP_BLEND_W_MIN + this.mlp.trainSteps / 400,
    );
    confidence = confidence * (1 - mlpTrust) + pMlp * 100 * mlpTrust;

    if (n < HedgeAIBrain.MIN_TICKS_TO_TRADE) {
      confidence *= 0.6; // cold-start dampener
    }
    confidence = Math.max(0, Math.min(100, confidence));

    // --- traps & regime ----------------------------------------------
    const activeTraps = this.detectTraps();
    const mzr = this.middleZoneRateRaw();
    const edgeRun = this.trailingEdgeRunLength();

    // Post-Dip Cooldown: while the shield is counting down, surface it as
    // an active trap so the regime classifier blocks trading outright.
    if (this.cooldownTicksRemaining > 0 && activeTraps.indexOf('POST_DIP_COOLDOWN') === -1) {
      activeTraps.push('POST_DIP_COOLDOWN');
    }

    const regime = this.classifyRegime({
      confidence,
      blended,
      base,
      mzr,
      edgeRun,
      activeTraps,
      pKnnMatches: pKnn.matches,
    });

    // +5% stricter confidence bar per stacked losing cycle (+5 absolute
    // points on the 0–100 scale per consecutive non-double-win outcome).
    const effectiveThreshold = Math.min(
      100,
      confidenceThreshold * (1 + 0.05 * this.strictPenaltyStacks),
    );

    const enoughData = n >= HedgeAIBrain.MIN_TICKS_TO_TRADE && this.warmedUp;
    const shouldTrade =
      enoughData &&
      confidence >= effectiveThreshold &&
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

  /** Number of Adam updates the self-learning MLP has consumed so far. */
  getMlpTrainSteps(): number {
    return this.mlp.trainSteps;
  }

  /**
   * Debug helper: current 12-feature vector + live MLP probability for
   * P(next ∈ {4, 5}). Handy for UI overlays / console inspection.
   */
  getMlpSnapshot(): { features: Float64Array; probability: number } {
    const features = this.extractMlpFeatures({
      pTensor: this.tensorMiddleProb().prob,
      pMarkov: this.markovMiddleProb().prob,
      pKnn: this.knnMiddleProb().prob,
    });
    return { features, probability: this.mlp.probability(features) };
  }

  /**
   * Report the outcome of a completed hedge cycle to the Adversary Shield.
   *
   * When `wasDoubleWin === false` (a "dip": at least one leg lost, i.e. the
   * cycle ended on an edge digit), the brain enforces:
   *   - POST_DIP_COOLDOWN: the next 3 ticks are blocked from trading
   *     (regime = 'TRAP_SHIELD', shouldTrade = false), and
   *   - a +5% stricter confidence bar applied on subsequent ticks. Each
   *     consecutive losing cycle stacks another +5%; a double-win clears
   *     the stack entirely.
   */
  recordCycleOutcome(wasDoubleWin: boolean, predictedConfidence?: number): void {
    if (predictedConfidence !== undefined && Number.isFinite(predictedConfidence)) {
      const probability = Math.max(0, Math.min(1, predictedConfidence / 100));
      const target = wasDoubleWin ? 1 : 0;
      this.calibrationScores.push((probability - target) ** 2);
      if (this.calibrationScores.length > HedgeAIBrain.CALIBRATION_WINDOW) {
        this.calibrationScores.shift();
      }
      this.updateCalibrationCheckpoint();
    }

    if (wasDoubleWin) {
      // Clean cycle → release any lingering cooldown and penalty stacks.
      this.cooldownTicksRemaining = 0;
      this.strictPenaltyStacks = 0;
      return;
    }
    // Dip detected → 3-tick cooldown (extended if one is still running)
    // and stack the +5% confidence-bar penalty.
    this.cooldownTicksRemaining = Math.max(this.cooldownTicksRemaining, 3);
    this.strictPenaltyStacks += 1;
  }

  /** Reset all internal state. */
  reset(): void {
    this.resetState(true);
  }

  /** Clear both learned weights and the per-symbol calibration checkpoint. */
  clearMemory(symbol?: string): void {
    if (symbol && this.symbol !== symbol) return;
    this.peakCheckpointWeights = [];
    this.peakBrier = null;
    this.calibrationScores = [];
    this.lastPersistedTrainSteps = 0;
    this.reset();
  }

  private resetState(resetMlp: boolean): void {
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
    this.cooldownTicksRemaining = 0;
    this.strictPenaltyStacks = 0;
    if (resetMlp) this.mlp.reset(HedgeAIBrain.MLP_LR);
    this.mlpReplayIndex = 0;
  }

  private storageKey(): string | null {
    return this.symbol ? `${HedgeAIBrain.STORAGE_PREFIX}${encodeURIComponent(this.symbol)}` : null;
  }

  private readStoredWeights(): {
    liveWeights: number[];
    peakCheckpointWeights: number[];
    peakBrier: number | null;
    calibrationScores: number[];
  } | null {
    const key = this.storageKey();
    if (!key || typeof window === 'undefined') return null;
    try {
      const raw = window.localStorage.getItem(key);
      if (!raw) return null;
      const saved = JSON.parse(raw) as {
        version?: number;
        liveWeights?: unknown;
        peakCheckpointWeights?: unknown;
        peakBrier?: unknown;
        calibrationScores?: unknown;
      };
      if (
        saved.version !== 1 ||
        !Array.isArray(saved.liveWeights) ||
        !saved.liveWeights.every((weight) => typeof weight === 'number' && Number.isFinite(weight)) ||
        !Array.isArray(saved.peakCheckpointWeights) ||
        !saved.peakCheckpointWeights.every((weight) => typeof weight === 'number' && Number.isFinite(weight))
      ) return null;
      return {
        liveWeights: saved.liveWeights,
        peakCheckpointWeights: saved.peakCheckpointWeights,
        peakBrier: typeof saved.peakBrier === 'number' && Number.isFinite(saved.peakBrier)
          ? saved.peakBrier
          : null,
        calibrationScores: Array.isArray(saved.calibrationScores)
          ? saved.calibrationScores.filter((score): score is number =>
            typeof score === 'number' && Number.isFinite(score) && score >= 0)
          : [],
      };
    } catch (error) {
      console.warn('[HedgeAIBrain] Could not read saved weights', { symbol: this.symbol, error });
      return null;
    }
  }

  private persistWeights(): void {
    const key = this.storageKey();
    if (!key || typeof window === 'undefined') return;
    try {
      window.localStorage.setItem(key, JSON.stringify({
        version: 1,
        liveWeights: this.mlp.getWeights(),
        peakCheckpointWeights: this.peakCheckpointWeights.length > 0
          ? this.peakCheckpointWeights
          : this.mlp.getWeights(),
        peakBrier: this.peakBrier,
        calibrationScores: this.calibrationScores,
      }));
      this.lastPersistedTrainSteps = this.mlp.trainSteps;
    } catch (error) {
      console.warn('[HedgeAIBrain] Could not save weights', { symbol: this.symbol, error });
    }
  }

  private updateCalibrationCheckpoint(): void {
    if (this.calibrationScores.length < HedgeAIBrain.MIN_CALIBRATION_SAMPLES) return;
    const brier = this.calibrationScores.reduce((sum, score) => sum + score, 0)
      / this.calibrationScores.length;
    if (this.peakBrier === null || brier < this.peakBrier) {
      this.peakBrier = brier;
      this.peakCheckpointWeights = this.mlp.getWeights();
      this.persistWeights();
      return;
    }

    if (
      this.peakCheckpointWeights.length > 0 &&
      brier - this.peakBrier >= HedgeAIBrain.CALIBRATION_DEGRADATION
    ) {
      this.mlp.setWeights(this.peakCheckpointWeights);
      this.persistWeights();
    }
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

  /** Second-order tensor estimate of P(next ∈ {4, 5}) using last two digits. */
  private tensorMiddleProb(): { prob: number } {
    this.ensureFresh();
    const len = this.buffer.length;
    if (len < 2) return { prob: DOUBLE_WIN_BASE_RATE };
    const d1 = this.buffer[len - 2].digit;
    const d2 = this.buffer[len - 1].digit;
    const ctx = d1 * 10 + d2;
    const total = this.tensorCtxTotals[ctx];
    if (total <= 0) return { prob: DOUBLE_WIN_BASE_RATE };

    let mid = 0;
    const base = (ctx * 10);
    for (const d of DOUBLE_WIN_DIGITS) mid += this.tensor[base + d];
    // Laplace smoothing toward the uniform 20% double-win rate.
    const alpha = 2.5;
    return { prob: (mid + alpha * DOUBLE_WIN_BASE_RATE) / (total + alpha) };
  }

  /** Highest-order-with-support Markov estimate, backoff-weighted. */
  private markovMiddleProb(): { prob: number; samples: number } {
    this.ensureFresh();
    const len = this.buffer.length;
    if (len < 1) return { prob: DOUBLE_WIN_BASE_RATE, samples: 0 };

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
      const prob = (mid + alpha * DOUBLE_WIN_BASE_RATE) / (total + alpha);
      // Weight grows with both order specificity and sample support.
      const w = (Math.log1p(total) * order) / (1 + 0.05 * order);
      num += w * prob;
      den += w;

      if (best === null || total > best.samples) best = { prob, samples: total };
    }

    if (den === 0) return { prob: DOUBLE_WIN_BASE_RATE, samples: 0 };
    return { prob: num / den, samples: best ? best.samples : 0 };
  }

  /**
   * K-Nearest Neighbor sequence matcher: for each query length L ∈ 1..6,
   * find historical positions whose preceding L digits match (or nearly
   * match) the current trailing L digits, collect their successor digits,
   * keep the top-15 nearest matches overall, and vote P(next ∈ {4, 5}).
   */
  private knnMiddleProb(): { prob: number; matches: number } {
    const len = this.buffer.length;
    if (len < 4) return { prob: DOUBLE_WIN_BASE_RATE, matches: 0 };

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

    if (all.length === 0) return { prob: DOUBLE_WIN_BASE_RATE, matches: 0 };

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
    if (den === 0) return { prob: DOUBLE_WIN_BASE_RATE, matches: 0 };

    const alpha = 1.5;
    const prob = (num + alpha * DOUBLE_WIN_BASE_RATE) / (den + alpha);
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

    // Trap 1: EDGE_STREAK — ≥4 consecutive edge digits (0–3,6–9).
    let streak = 0;
    for (let i = len - 1; i >= 0; i--) {
      if (isEdge(this.buffer[i].digit)) streak++;
      else break;
    }
    if (streak >= 4) traps.push('EDGE_STREAK');

    // Trap 2: ZIGZAG_EDGE — alternating high-edge/low-edge ping-pong,
    // e.g. 9,0,8,1: four consecutive edges alternating across the zone.
    if (last6.length >= 4) {
      const s = last6.slice(-4);
      const alt =
        s.every(isEdge) &&
        ((isHighEdge(s[0]) && isLowEdge(s[1]) && isHighEdge(s[2]) && isLowEdge(s[3])) ||
          (isLowEdge(s[0]) && isHighEdge(s[1]) && isLowEdge(s[2]) && isHighEdge(s[3])));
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

    // ---- Adversary Shield: 5-Trap detection --------------------------

    // Shield Trap 1: EDGE_Z_SPIKE — edge-cluster (0–3,6–9) frequency is
    // spiking > 2.0σ above its historical standard deviation. We compare
    // the trailing-10 edge count against a rolling mean/σ computed over
    // every aligned 10-tick window in the buffer.
    if (this.isEdgeZSpike()) {
      traps.push('EDGE_Z_SPIKE');
    }

    // Shield Trap 2: SINGLE_TICK_FAKEOUT — an isolated middle digit
    // (4 or 5) appearing immediately after ≥3 consecutive edge digits, and
    // followed (or bracketed) by edges again: a one-tick bait into the
    // Double-Win zone before the edge cluster resumes. Scans the last
    // 10 ticks so the signature is still flagged right after it forms.
    if (last10.length >= 5) {
      const s = last10;
      let fakeout = false;
      for (let j = 1; j + 1 < s.length; j++) {
        if (!isMiddle(s[j])) continue;
        // neighbors must be non-middle (i.e. edge) → truly isolated tick
        if (isMiddle(s[j - 1]) || isMiddle(s[j + 1])) continue;
        // ≥3 consecutive edges immediately before the bait tick
        let run = 0;
        for (let k = j - 1; k >= 0 && isEdge(s[k]); k--) run++;
        if (run < 3) continue;
        // edge resumes on the other side too (isolated, not a real flip)
        if (isEdge(s[j + 1])) {
          fakeout = true;
          break;
        }
      }
      if (fakeout) traps.push('SINGLE_TICK_FAKEOUT');
    }

    // Shield Trap 3: WHIPSAW_CHOP — rapid Edge→Middle→Edge→Middle
    // alternation somewhere inside the last 6 ticks (4-tick chop window).
    if (last6.length >= 4) {
      const chop = (arr: number[]): boolean => {
        for (let i = 0; i + 3 < arr.length; i++) {
          const a = isEdge(arr[i]);
          const b = isMiddle(arr[i + 1]);
          const c = isEdge(arr[i + 2]);
          const d = isMiddle(arr[i + 3]);
          if (a && b && c && d) return true;
        }
        return false;
      };
      if (chop(last6)) traps.push('WHIPSAW_CHOP');
    }

    // Shield Trap 4: BOUNDARY_MAGNET — hovering on boundary digits 3 and 6
    // (≥4 occurrences within the last 10 ticks).
    const razorCount = last10.filter((d) => d === 3 || d === 6).length;
    if (razorCount >= 4) traps.push('BOUNDARY_MAGNET');

    return traps;
  }

  /**
   * EDGE_Z_SPIKE test: current trailing-10 edge-digit count vs. the mean
   * and standard deviation of edge counts across all aligned 10-tick
   * windows in the buffer. Returns true when z > 2.0σ.
   */
  private isEdgeZSpike(): boolean {
    const len = this.buffer.length;
    const WINDOW = 10;
    if (len < WINDOW * 3) return false; // need enough windows for a σ

    const edgeCountAt = (end: number): number => {
      let c = 0;
      for (let i = end - WINDOW; i < end; i++) if (isEdge(this.buffer[i].digit)) c++;
      return c;
    };

    const current = edgeCountAt(len);

    let sum = 0;
    let sumSq = 0;
    let n = 0;
    for (let end = WINDOW; end <= len; end++) {
      const c = edgeCountAt(end);
      sum += c;
      sumSq += c * c;
      n++;
    }
    if (n < 3) return false;

    const mean = sum / n;
    const variance = Math.max(0, sumSq / n - mean * mean);
    const sd = Math.sqrt(variance);
    if (sd <= 1e-9) return false; // degenerate distribution → no spike claim

    const z = (current - mean) / sd;
    return z > 2.0;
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

    // Adversary Shield: any of the 5 trap signatures (or an active
    // post-dip cooldown) hard-blocks trading via TRAP_SHIELD.
    const shieldTraps = [
      'EDGE_Z_SPIKE',
      'SINGLE_TICK_FAKEOUT',
      'WHIPSAW_CHOP',
      'BOUNDARY_MAGNET',
      'POST_DIP_COOLDOWN',
    ];
    for (const t of shieldTraps) {
      if (hasTrap(t)) return 'TRAP_SHIELD';
    }

    if (this.buffer.length < HedgeAIBrain.MIN_TICKS_TO_TRADE || !this.warmedUp) {
      return 'SCANNING';
    }

    // Edge-heavy market: expect reversion back into the middle zone.
    if (edgeRun >= 2 || mzr < DOUBLE_WIN_BASE_RATE) {
      return 'MEAN_REVERSION';
    }

    // Middle-flood or strong forward signal with model agreement.
    if ((blended > base + 0.05 && mzr >= DOUBLE_WIN_BASE_RATE) || pKnnMatches >= 8) {
      if (hasTrap('MIDDLE_FLOOD')) return 'MEAN_REVERSION';
      return 'OPTIMAL_FLOW';
    }

    if (activeTraps.length > 0) return 'TRAP_SHIELD';

    return 'SCANNING';
  }

  // ==================================================================
  // Self-learning MLP (12 → 8 → 1): features, what-if training
  // ==================================================================

  /**
   * Extract the 12 normalized features describing the trailing digit
   * flow. Feature vector layout (all values clamped to [-4, 4] by the
   * network itself; ratios are centered around 0 via (rate − 0.2) · 2.5
   * so the uniform-digit double-win baseline maps to ~0):
   *
   *   [0..4]  middle-zone rates over rolling windows 10/25/50/100/250
   *   [5]     trailing edge-streak length, scaled /4
   *   [6]     edge-cluster Z-score (trailing-10 vs all 10-windows)/2
   *   [7]     boundary digits (3/6) count in last 10, centered at 2, /2
   *   [8]     tensor model P(next ∈ {4, 5}), centered at 0.2, ×2.5
   *   [9]     Markov model P(next ∈ {4, 5}), centered at 0.2, ×2.5
   *   [10]    KNN model P(next ∈ {4, 5}), centered at 0.2, ×2.5
   *   [11]    short-vs-long momentum (mz10 − mz100), ×3
   *
   * `digits` supplies the trailing context (oldest → newest); when it
   * is shorter than needed the remaining history comes from the live
   * buffer ahead of that tail.
   */
  private extractMlpFeatures(models: {
    pTensor: number;
    pMarkov: number;
    pKnn: number;
  }, digits?: number[]): Float64Array {
    const f = new Float64Array(HedgeMLP.N_INPUT);

    // Effective digit sequence: normally the live buffer; during
    // counterfactual replay we splice the snapshot tail onto the
    // buffer prefix so window statistics reflect the pre-tick state.
    let seq: number[] | null = null;
    if (digits && digits.length > 0) {
      // The snapshot was taken before the newest tick(s) were ingested,
      // so reconstruct the pre-tick view: buffer minus its newest entry
      // followed by the snapshot tail.
      const buf = this.buffer;
      seq = [];
      const prefixLen = Math.max(0, buf.length - 1); // exclude newest tick
      for (let i = 0; i < prefixLen; i++) seq.push(buf[i].digit);
      for (const d of digits) seq.push(d);
      // Trim to the most recent MAX_BUFFER entries.
      if (seq.length > HedgeAIBrain.MAX_BUFFER) {
        seq = seq.slice(seq.length - HedgeAIBrain.MAX_BUFFER);
      }
    }

    const at = (i: number): number =>
      seq !== null ? seq[i] : this.buffer[i].digit;
    const len = seq !== null ? seq.length : this.buffer.length;

    const middleRate = (window: number): number => {
      if (len === 0) return DOUBLE_WIN_BASE_RATE;
      const w = Math.min(window, len);
      let mid = 0;
      for (let i = len - w; i < len; i++) if (isMiddle(at(i))) mid++;
      return mid / w;
    };

    const mz10 = middleRate(10);
    const mz25 = middleRate(25);
    const mz50 = middleRate(50);
    const mz100 = middleRate(100);
    const mz250 = middleRate(250);

    f[0] = (mz10 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[1] = (mz25 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[2] = (mz50 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[3] = (mz100 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[4] = (mz250 - DOUBLE_WIN_BASE_RATE) * 2.5;

    // Trailing edge streak (capped at 10 for normalization).
    let streak = 0;
    for (let i = len - 1; i >= 0 && streak <= 10; i--) {
      if (isEdge(at(i))) streak++;
      else break;
    }
    f[5] = Math.min(streak, 10) / 4;

    // Edge-cluster Z-score over aligned 10-tick windows (cheap version:
    // reuse full-buffer statistics when available, else 0).
    f[6] = this.edgeZScore(len, at) / 2;

    // Boundary digits (3/6) in the last 10, centered on 2.
    let razor = 0;
    const rw = Math.min(10, len);
    for (let i = len - rw; i < len; i++) {
      const d = at(i);
      if (d === 3 || d === 6) razor++;
    }
    f[7] = (razor - 2) / 2;

    // Model probabilities, centered on the uniform 0.2 base rate.
    f[8] = (models.pTensor - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[9] = (models.pMarkov - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[10] = (models.pKnn - DOUBLE_WIN_BASE_RATE) * 2.5;

    // Short-vs-long middle-zone momentum.
    f[11] = (mz10 - mz100) * 3;

    return f;
  }

  /** Rolling edge-count Z-score computed over a given digit accessor. */
  private edgeZScore(len: number, at: (i: number) => number): number {
    const WINDOW = 10;
    if (len < WINDOW * 3) return 0;

    const edgeCountAt = (end: number): number => {
      let c = 0;
      for (let i = end - WINDOW; i < end; i++) if (isEdge(at(i))) c++;
      return c;
    };

    const current = edgeCountAt(len);
    let sum = 0;
    let sumSq = 0;
    let n = 0;
    for (let end = WINDOW; end <= len; end++) {
      const c = edgeCountAt(end);
      sum += c;
      sumSq += c * c;
      n++;
    }
    if (n < 3) return 0;
    const mean = sum / n;
    const variance = Math.max(0, sumSq / n - mean * mean);
    const sd = Math.sqrt(variance);
    if (sd <= 1e-9) return 0;
    return Math.max(-6, Math.min(6, (current - mean) / sd));
  }

  /**
   * Counterfactual "What-If" update: given the trailing-context digits
   * that existed BEFORE the outcome digit landed, rebuild the 12-feature
   * vector as it would have looked at prediction time and push one Adam
   * step toward the truth (target = 1 if the digit was a Double-Win).
   */
  private mlpCounterfactualTrain(preDigits: number[], actualDigit: number): void {
    // Replay the three fast engines against the pre-tick context. Their
    // table lookups read the live buffer, which now includes the new
    // tick; to approximate the historical view we shift the query back
    // by using the snapshot tail directly for the tensor context and
    // accept a ≤1-tick staleness on Markov/KNN (negligible for weights).
    const pTensor = this.tensorMiddleProbFor(preDigits);
    const pMarkov = this.markovMiddleProbFor(preDigits);
    const pKnn = this.knnMiddleProb().prob; // positional scan — close enough
    const features = this.extractMlpFeatures(
      { pTensor, pMarkov, pKnn },
      preDigits,
    );
    const target = isMiddle(actualDigit) ? 1 : 0;
    this.mlp.trainStep(features, target);
  }

  /** Tensor second-order estimate evaluated for an explicit context tail. */
  private tensorMiddleProbFor(digits: number[]): number {
    const len = digits.length;
    if (len < 2) return DOUBLE_WIN_BASE_RATE;
    const d1 = digits[len - 2];
    const d2 = digits[len - 1];
    const ctx = d1 * 10 + d2;
    const total = this.tensorCtxTotals[ctx];
    if (total <= 0) return DOUBLE_WIN_BASE_RATE;
    let mid = 0;
    const base = ctx * 10;
    for (const d of DOUBLE_WIN_DIGITS) mid += this.tensor[base + d];
    const alpha = 2.5;
    return (mid + alpha * DOUBLE_WIN_BASE_RATE) / (total + alpha);
  }

  /** Variable-order Markov estimate evaluated for an explicit context tail. */
  private markovMiddleProbFor(digits: number[]): number {
    const len = digits.length;
    if (len < 1) return DOUBLE_WIN_BASE_RATE;
    let num = 0;
    let den = 0;
    for (let order = 1; order <= HedgeAIBrain.MARKOV_MAX_ORDER; order++) {
      if (len < order) break;
      let key = 0;
      for (let k = order; k >= 1; k--) key = key * 10 + digits[len - k];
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
      const prob = (mid + alpha * DOUBLE_WIN_BASE_RATE) / (total + alpha);
      const w = (Math.log1p(total) * order) / (1 + 0.05 * order);
      num += w * prob;
      den += w;
    }
    if (den === 0) return DOUBLE_WIN_BASE_RATE;
    return num / den;
  }

  /**
   * Offline bootstrap epoch: walk the seeded buffer oldest → newest.
   * At each index i the brain "asks" what-it-knew-before-i (features
   * from digits[0..i-1]) and trains on the actual digit i — the same
   * counterfactual replay used live, run across the whole history.
   */
  private mlpBootstrapEpoch(_pass: number): void {
    const len = this.buffer.length;
    if (len < 12) return;

    // Continue the counterfactual replay from where the previous epoch
    // left off; each pass sweeps the remaining history oldest → newest.
    const start = Math.max(this.mlpReplayIndex, 10);

    for (let i = start; i < len; i++) {
      const ctx: number[] = [];
      const from = Math.max(0, i - 12);
      for (let k = from; k < i; k++) ctx.push(this.buffer[k].digit);
      const actual = this.buffer[i].digit;

      const pTensor = this.tensorMiddleProbFor(ctx);
      const pMarkov = this.markovMiddleProbFor(ctx);
      // Cheap KNN proxy during bootstrap: rather than re-running the
      // full positional scan per index, vote successor digits of close
      // context matches within the already-scanned prefix.
      const pKnn = this.bootstrapKnnProxy(ctx, i);

      const features = this.extractMlpFeaturesForPrefix(ctx, i, {
        pTensor,
        pMarkov,
        pKnn,
      });
      this.mlp.trainStep(features, isMiddle(actual) ? 1 : 0);
      this.mlpReplayIndex = i + 1;
    }
    // Next epoch restarts from the beginning of the usable region.
    this.mlpReplayIndex = 0;
  }

  /** Successor-vote proxy for KNN restricted to a scanned prefix. */
  private bootstrapKnnProxy(ctx: number[], upto: number): number {
    const L = ctx.length;
    if (L === 0 || upto <= L) return DOUBLE_WIN_BASE_RATE;
    let num = 0;
    let den = 0;
    let matches = 0;
    for (let i = L; i < upto; i++) {
      let dist = 0;
      for (let k = 0; k < L; k++) {
        const a = this.buffer[i - L + k].digit;
        const b = ctx[k];
        if (a !== b) dist += 1 + Math.abs(a - b) * 0.1;
      }
      if (dist <= Math.max(1, L * 0.5)) {
        const w = 1 / (dist / L + 0.1);
        den += w;
        if (isMiddle(this.buffer[i].digit)) num += w;
        matches++;
        if (matches >= HedgeAIBrain.KNN_K) break;
      }
    }
    if (den === 0) return DOUBLE_WIN_BASE_RATE;
    const alpha = 1.5;
    return (num + alpha * DOUBLE_WIN_BASE_RATE) / (den + alpha);
  }

  /**
   * Feature extraction against an explicit prefix ending just before
   * index `upto` in the live buffer (bootstrap path). Mirrors
   * extractMlpFeatures but reads only digits[0..upto-1].
   */
  private extractMlpFeaturesForPrefix(
    tail: number[],
    upto: number,
    models: { pTensor: number; pMarkov: number; pKnn: number },
  ): Float64Array {
    const f = new Float64Array(HedgeMLP.N_INPUT);
    const middleRate = (window: number): number => {
      const w = Math.min(window, upto);
      if (w <= 0) return DOUBLE_WIN_BASE_RATE;
      let mid = 0;
      for (let i = upto - w; i < upto; i++) if (isMiddle(this.buffer[i].digit)) mid++;
      return mid / w;
    };

    const mz10 = middleRate(10);
    const mz25 = middleRate(25);
    const mz50 = middleRate(50);
    const mz100 = middleRate(100);
    const mz250 = middleRate(250);

    f[0] = (mz10 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[1] = (mz25 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[2] = (mz50 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[3] = (mz100 - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[4] = (mz250 - DOUBLE_WIN_BASE_RATE) * 2.5;

    let streak = 0;
    for (let i = upto - 1; i >= 0 && streak <= 10; i--) {
      if (isEdge(this.buffer[i].digit)) streak++;
      else break;
    }
    f[5] = Math.min(streak, 10) / 4;

    f[6] = this.edgeZScore(upto, (i) => this.buffer[i].digit) / 2;

    let razor = 0;
    const rw = Math.min(10, upto);
    for (let i = upto - rw; i < upto; i++) {
      const d = this.buffer[i].digit;
      if (d === 3 || d === 6) razor++;
    }
    f[7] = (razor - 2) / 2;

    f[8] = (models.pTensor - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[9] = (models.pMarkov - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[10] = (models.pKnn - DOUBLE_WIN_BASE_RATE) * 2.5;
    f[11] = (mz10 - mz100) * 3;

    void tail;
    return f;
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

const brainInstances = new Set<HedgeAIBrain>();

/** Clear persisted and in-memory MLP state for one symbol, or every symbol. */
export function resetBrainMemory(symbol?: string): void {
  if (typeof window !== 'undefined') {
    try {
      if (symbol) {
        window.localStorage.removeItem(
          `over3_under6_hedge-ai-brain.v1.${encodeURIComponent(symbol)}`,
        );
      } else {
        const keys: string[] = [];
        for (let i = 0; i < window.localStorage.length; i++) {
          const key = window.localStorage.key(i);
          if (key?.indexOf('over3_under6_hedge-ai-brain.v1.') === 0) keys.push(key);
        }
        for (const key of keys) window.localStorage.removeItem(key);
      }
    } catch (error) {
      console.warn('[HedgeAIBrain] Could not clear saved weights', { symbol, error });
    }
  }

  for (const brain of brainInstances) {
    brain.clearMemory(symbol);
  }
}

export default HedgeAIBrain;
