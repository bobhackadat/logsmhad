export interface SatelliteTick {
  digit: number;
  quote: number;
  epoch: number;
}

export interface SatelliteCountRow {
  even: number;
  odd: number;
}

export interface SatelliteUplinkAtlas {
  version: 3;
  symbol: string;
  generatedAt: number;
  digitTensor: number[];
  fiveDigitMotifs: Array<{ digits: number[]; even: number; odd: number; evenWinRate: number; oddWinRate: number }>;
  suffixAtlas: Array<{
    key: string;
    even: number;
    odd: number;
    evenWinRate: number;
    oddWinRate: number;
  }>;
  streakHazardCurve: Array<{ streak: number; continuation: number; snapback: number; samples: number }>;
  spectralSignature: Array<{ cycle: number; weight: number }>;
  causalQuoteMatrix: Array<{ decile: number; maxDelta: number; flipProbability: number; samples: number }>;
  trapVulnerabilityMap: Array<{ motif: string; vulnerability: number; samples: number }>;
  circadianHourProfile: Array<{ hour: number; evenRate: number; volatility: number; samples: number }>;
  martingaleRiskCurve: Array<{ hour: number; maxStreak: number; hazardMultiplier: number }>;
  crossIndexSyncScore: number;
  championGenome: number[];
  championBrier: number;
  distilledPriors: { evenRate: number; volatility: number; totalTicksHarvested: number; sweepsCompleted: number };
  totalTicksHarvested: number;
  sweepsCompleted: number;
}

const parity = (digit: number): number => digit % 2 === 0 ? 1 : 0;
const clamp = (value: number, min: number, max: number): number => Math.max(min, Math.min(max, value));
const yieldToEventLoop = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

function featuresAt(ticks: SatelliteTick[], index: number, evenPrefix: number[]): number[] {
  const features = new Array<number>(40).fill(0);
  const current = ticks[index];
  if (!current) return features;
  for (let lag = 1; lag <= 20; lag++) {
    const item = ticks[index - lag];
    if (item) features[lag - 1] = parity(item.digit);
  }
  const windows = [5, 10, 20, 50, 100, 250, 500];
  for (let i = 0; i < windows.length; i++) {
    const start = Math.max(0, index - windows[i]);
    const count = index - start;
    features[20 + i] = count ? (evenPrefix[index] - evenPrefix[start]) / count : 0.5;
  }
  let streak = 0;
  for (let i = index - 1; i >= 0 && i >= index - 20 && parity(ticks[i].digit) === (ticks[index - 1] ? parity(ticks[index - 1].digit) : 0); i--) streak++;
  features[27] = streak / 20;
  const previous = ticks[index - 1];
  const before = ticks[index - 2];
  features[28] = previous && before ? Math.tanh((previous.quote - before.quote) * 100) : 0;
  features[29] = Math.sin((new Date(current.epoch * 1000).getUTCHours() / 24) * Math.PI * 2);
  features[30] = Math.cos((new Date(current.epoch * 1000).getUTCHours() / 24) * Math.PI * 2);
  for (let i = 31; i < 40; i++) features[i] = features[(i - 31) % 31] ?? 0;
  return features;
}

const sigmoid = (value: number): number => 1 / (1 + Math.exp(-clamp(value, -20, 20)));

async function trainChampion(ticks: SatelliteTick[]): Promise<{ genome: number[]; brier: number }> {
  const validationStart = Math.max(1, ticks.length - 2_500);
  const trainStart = Math.max(1, validationStart - 5_000);
  const evenPrefix = new Array<number>(ticks.length + 1).fill(0);
  for (let i = 0; i < ticks.length; i++) evenPrefix[i + 1] = evenPrefix[i] + parity(ticks[i].digit);
  const train = Array.from({ length: Math.max(0, validationStart - trainStart) }, (_, offset) => {
    const index = trainStart + offset;
    return { features: featuresAt(ticks, index, evenPrefix), target: parity(ticks[index].digit) };
  });
  const validation = Array.from({ length: Math.max(0, ticks.length - validationStart) }, (_, offset) => {
    const index = validationStart + offset;
    return { features: featuresAt(ticks, index, evenPrefix), target: parity(ticks[index].digit) };
  });
  let seed = 0x51f15e;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };
  let population = Array.from({ length: 32 }, (_, clone) =>
    Array.from({ length: 40 }, () => (random() - 0.5) * (0.04 + clone * 0.001)));
  let champion = population[0];
  let championBrier = Infinity;

  for (let generation = 0; generation < 3; generation++) {
    const curriculumEnd = Math.min(train.length, Math.ceil(train.length * (generation + 1) / 3));
    const curriculumStart = 0;
    const scored: Array<{ weights: number[]; fitness: number }> = [];
    for (const weights of population) {
      const learningRate = 0.0025 + generation * 0.0005;
      for (let sample = curriculumStart; sample < curriculumEnd; sample++) {
        const row = train[sample];
        let score = 0;
        for (let j = 0; j < 40; j++) score += weights[j] * row.features[j];
        const error = sigmoid(score) - row.target;
        for (let j = 0; j < 40; j++) {
          weights[j] = clamp(weights[j] - learningRate * error * row.features[j], -2, 2);
        }
      }
      let fitness = 0;
      const fitnessSamples = Math.max(1, Math.floor(curriculumEnd / 10));
      for (let sample = 0; sample < curriculumEnd; sample += 10) {
        const row = train[sample];
        let score = 0;
        for (let j = 0; j < 40; j++) score += weights[j] * row.features[j];
        fitness += (sigmoid(score) - row.target) ** 2;
      }
      scored.push({ weights, fitness: fitness / fitnessSamples });
      await yieldToEventLoop();
    }
    scored.sort((a, b) => a.fitness - b.fitness);
    champion = scored[0]?.weights ?? champion;
    if (generation < 2) {
      const parents = scored.slice(0, 8).map((candidate) => candidate.weights);
      population = [...parents.slice(0, 4)];
      while (population.length < 32) {
        const first = parents[Math.floor(random() * parents.length)];
        const second = parents[Math.floor(random() * parents.length)];
        population.push(first.map((weight, index) => {
          const inherited = random() < 0.5 ? weight : second[index];
          return clamp(inherited + (random() < 0.2 ? (random() - 0.5) * 0.16 : 0), -2, 2);
        }));
      }
    }
  }

  let brier = 0;
  for (const row of validation) {
    let score = 0;
    for (let j = 0; j < 40; j++) score += champion[j] * row.features[j];
    brier += (sigmoid(score) - row.target) ** 2;
  }
  championBrier = validation.length ? brier / validation.length : 0.25;
  return { genome: champion, brier: Number.isFinite(championBrier) ? championBrier : 0.25 };
}

export async function distillSatelliteAtlas(
  ticks: SatelliteTick[],
  symbol: string,
  sweepsCompleted: number,
  crossIndexSyncScore = 0.5,
): Promise<SatelliteUplinkAtlas> {
  const clean = ticks.filter((tick) => Number.isInteger(tick.digit) && tick.digit >= 0 && tick.digit <= 9
    && Number.isFinite(tick.quote) && Number.isFinite(tick.epoch));
  const digitTensor = new Array<number>(2_000).fill(0);
  const suffix = new Map<string, SatelliteCountRow>();
  const motifs = new Map<string, SatelliteCountRow>();
  const traps = new Map<string, { vulnerable: number; samples: number }>();
  const streaks = Array.from({ length: 20 }, () => ({ continuation: 0, samples: 0 }));
  const hours = Array.from({ length: 24 }, () => ({ even: 0, count: 0, movement: 0, movementCount: 0, maxStreak: 0 }));
  const quoteSamples: Array<{ movement: number; flipped: boolean }> = [];
  let evenCount = 0;
  let movementTotal = 0;
  let movementCount = 0;

  for (let i = 0; i < clean.length; i++) {
    const tick = clean[i];
    const outcome = parity(tick.digit);
    evenCount += outcome;
    const hour = new Date(tick.epoch * 1000).getUTCHours();
    const hr = hours[hour];
    hr.even += outcome;
    hr.count++;

    if (i >= 3) {
      const a = clean[i - 3].digit;
      const b = clean[i - 2].digit;
      const c = clean[i - 1].digit;
      digitTensor[a * 200 + b * 20 + c * 2 + outcome]++;
    }
    if (i > 0) {
      const previous = clean[i - 1];
      const flip = outcome !== parity(previous.digit);
      const movement = Math.abs(tick.quote - previous.quote);
      movementTotal += movement;
      movementCount++;
      hr.movement += movement;
      hr.movementCount++;
      if (quoteSamples.length < 20_000) quoteSamples.push({ movement, flipped: flip });
      const previousParity = parity(previous.digit);
      let priorRun = 1;
      while (priorRun < 20 && i - priorRun - 1 >= 0
        && parity(clean[i - priorRun - 1].digit) === previousParity) priorRun++;
      const hazard = streaks[Math.min(19, priorRun - 1)];
      hazard.samples++;
      if (!flip) hazard.continuation++;
      const currentRun = flip ? 1 : Math.min(20, priorRun + 1);
      hours[hour].maxStreak = Math.max(hours[hour].maxStreak, currentRun);

      const motifKey = clean.slice(Math.max(0, i - 5), i).map((item) => item.digit).join('');
      const trap = traps.get(motifKey) ?? { vulnerable: 0, samples: 0 };
      trap.samples++;
      if (flip && movement > (movementTotal / Math.max(1, movementCount)) * 1.8) trap.vulnerable++;
      traps.set(motifKey, trap);
    }

    for (let order = 1; order <= 7 && i >= order; order++) {
      const key = clean.slice(i - order, i).map((item) => parity(item.digit) ? 'E' : 'O').join('');
      const row = suffix.get(key) ?? { even: 0, odd: 0 };
      if (outcome) row.even++; else row.odd++;
      suffix.set(key, row);
    }
    for (let order = 2; order <= 7 && i >= order * 2; order++) {
      let key = '';
      for (let step = order; step >= 1; step--) {
        key += parity(clean[i - step * 2].digit) ? 'E' : 'O';
      }
      const row = suffix.get(`skip:${key}`) ?? { even: 0, odd: 0 };
      if (outcome) row.even++; else row.odd++;
      suffix.set(`skip:${key}`, row);
    }
    if (i >= 5) {
      const key = clean.slice(i - 5, i).map((item) => item.digit).join('');
      const row = motifs.get(key) ?? { even: 0, odd: 0 };
      if (outcome) row.even++; else row.odd++;
      motifs.set(key, row);
    }
    if (i > 0 && i % 25_000 === 0) await yieldToEventLoop();
  }

  const motifRows = [...motifs.entries()]
    .sort((a, b) => (b[1].even + b[1].odd) - (a[1].even + a[1].odd))
    .slice(0, 512)
    .map(([key, row]) => ({
      digits: key.split('').map(Number),
      even: row.even,
      odd: row.odd,
      evenWinRate: row.even / (row.even + row.odd),
      oddWinRate: row.odd / (row.even + row.odd),
    }));

  const parityValues = clean.slice(-8_192).map((tick) => parity(tick.digit) ? 1 : -1);
  const spectralSignature = [];
  for (let cycle = 2; cycle <= 32; cycle++) {
    let real = 0;
    let imaginary = 0;
    for (let i = 0; i < parityValues.length; i++) {
      const angle = (2 * Math.PI * i) / cycle;
      real += parityValues[i] * Math.cos(angle);
      imaginary += parityValues[i] * Math.sin(angle);
    }
    spectralSignature.push({ cycle, weight: Math.hypot(real, imaginary) / Math.max(1, parityValues.length) });
  }

  quoteSamples.sort((a, b) => a.movement - b.movement);
  const causalQuoteMatrix = Array.from({ length: 10 }, (_, decile) => {
    const start = Math.floor(quoteSamples.length * decile / 10);
    const end = Math.floor(quoteSamples.length * (decile + 1) / 10);
    const sample = quoteSamples.slice(start, end);
    return {
      decile,
      maxDelta: sample.length ? sample[sample.length - 1].movement : 0,
      flipProbability: sample.length ? sample.filter((item) => item.flipped).length / sample.length : 0.5,
      samples: sample.length,
    };
  });

  const streakHazardCurve = streaks.map((row, index) => {
    const continuation = row.samples ? row.continuation / row.samples : 0.5;
    return { streak: index + 1, continuation, snapback: 1 - continuation, samples: row.samples };
  });
  const circadianHourProfile = hours.map((row, hour) => ({
    hour,
    evenRate: row.count ? row.even / row.count : 0.5,
    volatility: row.movementCount ? row.movement / row.movementCount : 0,
    samples: row.count,
  }));
  const martingaleRiskCurve = hours.map((row, hour) => ({
    hour,
    maxStreak: row.maxStreak,
    hazardMultiplier: clamp(1 + Math.max(0, row.maxStreak - 3) * 0.08, 1, 2.5),
  }));
  const trapVulnerabilityMap = [...traps.entries()]
    .map(([motif, row]) => ({ motif, vulnerability: row.samples ? row.vulnerable / row.samples : 0, samples: row.samples }))
    .sort((a, b) => b.vulnerability - a.vulnerability)
    .slice(0, 32);
  const champion = await trainChampion(clean);
  const evenRate = clean.length ? evenCount / clean.length : 0.5;
  const volatility = movementCount ? movementTotal / movementCount : 0;
  return {
    version: 3,
    symbol,
    generatedAt: Date.now(),
    digitTensor,
    fiveDigitMotifs: motifRows,
    suffixAtlas: [...suffix.entries()].map(([key, row]) => ({
      key,
      ...row,
      evenWinRate: row.even / Math.max(1, row.even + row.odd),
      oddWinRate: row.odd / Math.max(1, row.even + row.odd),
    })),
    streakHazardCurve,
    spectralSignature,
    causalQuoteMatrix,
    trapVulnerabilityMap,
    circadianHourProfile,
    martingaleRiskCurve,
    crossIndexSyncScore: clamp(crossIndexSyncScore, 0, 1),
    championGenome: champion.genome,
    championBrier: champion.brier,
    distilledPriors: { evenRate, volatility, totalTicksHarvested: clean.length, sweepsCompleted },
    totalTicksHarvested: clean.length,
    sweepsCompleted,
  };
}
