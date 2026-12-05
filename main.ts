// Undervisited Radar — rank the next Roblox breakout.
//
// Entry for make.fun bounty u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.
// Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. Only games under 25,000 total visits may be picked.
// For local testing, INPUT_DIR and OUTPUT_DIR override /input and /output.
//
// Method (refit in this build session from the kit's 12 practice snapshots):
// a logistic regression over 14 spike-robust features. Daily counts are read
// only from the days since a game's release, so a 3-day-old launch is not
// diluted by pre-release zeros. A platform-drift feature (the median
// per-game growth of the whole snapshot) tells quiet, normal, viral and
// nothing-broke-out weeks apart. Picks are built greedily by expected
// score: a candidate is added only while it raises the expected NDCG-style
// score, which keeps quiet weeks to a short list and lets viral weeks take
// all ten slots; when the expected number of breakouts is near zero the
// list stays empty. Weights were fitted with L2 (lambda 1.0) on all 12
// practice snapshots; leave-one-snapshot-out CV passed 7 of 12 at the 0.4
// bar, in-sample 9 of 12 plus the worked example.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";

// Logistic weights, feature means and standard deviations, fitted on the
// kit's 12 practice snapshots (eligible games only, lambda 1.0).
// Feature order: level, growth, recency, upshare, slope, noise, spike,
// favorites rate, session minutes, log age, log visits, platform growth,
// projected 30-day total, growth x level.
const WEIGHTS = [
  0.6576911829, 0.3260927886, 0.3593356725, 0.1744263357, -0.0948275549,
  -0.7860081391, -0.930433624, 0.3842966081, 0.2872703735, -0.3907551963,
  0.2047317785, 0.6339514333, 0.6884610975, 0.8057663014,
];
const MEANS = [
  4.7502428194, 0.1940037569, -0.022726752, 0.4668651444, 0.014944929,
  0.3820378482, 1.9216227669, 0.05246721, 13.8987096774, 3.572774634,
  8.0594316246, 0.0365930368, -1.968541997, 1.3133208769,
];
const STDS = [
  1.5601697389, 0.827430336, 0.2462025905, 0.1813222358, 0.0859616659,
  0.4416435044, 1.5064116453, 0.0298469749, 7.7481357072, 1.5817431155,
  1.3163214085, 0.1569211404, 1.9023822722, 5.0229189965,
];
const BIAS = -5.450557341;
const PICK_FLOOR = 0.05; // ignore candidates below this probability
const GREEDY_MARGIN = 0.02; // require this much expected-score gain to add a pick
const MAX_PICKS = 10;

// Rank weights of the bounty score: a pick at rank i earns 1 / log2(i + 1).
const RANK_W = Array.from({ length: MAX_PICKS }, (_, i) => 1 / Math.log2(i + 2));

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function std(values: number[]): number {
  const m = mean(values);
  return Math.sqrt(values.reduce((a, b) => a + (b - m) * (b - m), 0) / values.length);
}

// The days a game has actually been live: zeros before release carry no signal.
function activeDays(g: Game): number[] {
  const age = Math.max(1, Math.min(Math.floor(g.days_since_release) || 1, g.daily_visits.length));
  return g.daily_visits.slice(-age);
}

function growthOf(d: number[]): number {
  const first = d.slice(0, 3).reduce((a, b) => a + b, 0);
  const last = d.slice(-3).reduce((a, b) => a + b, 0);
  return Math.log((last + 1) / (first + 1));
}

function logSlope(d: number[]): number {
  if (d.length < 3) return 0;
  const y = d.map((v) => Math.log1p(Math.max(0, v)));
  const n = d.length;
  const mx = (n - 1) / 2;
  const my = mean(y);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (y[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function features(g: Game, platformGrowth: number): number[] {
  const d = activeDays(g);
  const last3 = d.slice(-3);
  const level3 = mean(last3);
  const level = Math.log1p(level3);
  const growth = growthOf(d);
  const recency = Math.log((d[d.length - 1] + 1) / (level3 + 1));
  let ups = 0;
  for (let i = 1; i < d.length; i++) if (d[i] > d[i - 1]) ups++;
  const upshare = d.length > 1 ? ups / (d.length - 1) : 0.5;
  const slope = logSlope(d);
  const noise = std(d) / (mean(d) + 1);
  const spike = Math.max(...d) / (mean(d) + 1);
  const fav = g.favorites / Math.max(g.visits, 1);
  const age = Math.log(Math.max(g.days_since_release, 1));
  const logv = Math.log(Math.max(g.visits, 1));
  // Projected 30-day total: exponential extrapolation of the recent level,
  // slope capped so one hot week cannot promise the moon.
  const s = Math.max(-0.05, Math.min(0.25, slope));
  const future = Math.abs(s) < 1e-6 ? 30 * level3 : (level3 * (Math.exp(30 * s) - 1)) / s;
  const proj = Math.log1p(Math.max(g.visits + future, 0)) - Math.log(100000);
  const inter = growth * level;
  return [level, growth, recency, upshare, slope, noise, spike, fav,
    g.avg_session_min, age, logv, platformGrowth, proj, inter];
}

function probability(g: Game, platformGrowth: number): number {
  const f = features(g, platformGrowth);
  let z = BIAS;
  for (let i = 0; i < WEIGHTS.length; i++) z += WEIGHTS[i] * ((f[i] - MEANS[i]) / STDS[i]);
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

// Expected score of a list whose pick probabilities are ps, given an
// expected breakout count bHat. An empty list scores 1 only when nothing
// breaks out, which a Poisson model prices at exp(-bHat).
function expectedScore(ps: number[], bHat: number): number {
  if (ps.length === 0) return Math.exp(-bHat);
  const b = Math.max(1, Math.min(MAX_PICKS, Math.round(bHat)));
  let denom = 0;
  for (let i = 0; i < Math.max(ps.length, b); i++) denom += RANK_W[i];
  let gain = 0;
  for (let i = 0; i < ps.length; i++) gain += RANK_W[i] * ps[i];
  return gain / denom;
}

function rank(games: Game[]): string[] {
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  const platformGrowth = median(eligible.map((g) => growthOf(activeDays(g))));
  const scored = eligible
    .map((g) => ({ id: g.id, p: probability(g, platformGrowth) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const bHat = scored.reduce((a, s) => a + s.p, 0);
  const picks: string[] = [];
  const pickPs: number[] = [];
  let best = expectedScore([], bHat);
  for (const s of scored) {
    if (s.p < PICK_FLOOR || picks.length >= MAX_PICKS) break;
    const next = expectedScore([...pickPs, s.p], bHat);
    if (next > best + GREEDY_MARGIN) {
      picks.push(s.id);
      pickPs.push(s.p);
      best = next;
    } else {
      break;
    }
  }
  return picks;
}

function main(): void {
  const inputDir = process.env.INPUT_DIR ?? "/input";
  const outputDir = process.env.OUTPUT_DIR ?? "/output";
  const files = readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error(`no .in file in ${inputDir}`);
  const inFile = files[0];
  const id = inFile.slice(0, -3);
  let games: Game[] = [];
  try {
    const snap = JSON.parse(readFileSync(`${inputDir}/${inFile}`, "utf8"));
    if (snap && Array.isArray(snap.games)) {
      games = snap.games.filter(
        (g: unknown): g is Game =>
          !!g && typeof g === "object" &&
          typeof (g as Game).id === "string" &&
          typeof (g as Game).visits === "number" &&
          Array.isArray((g as Game).daily_visits) &&
          (g as Game).daily_visits.length > 0 &&
          (g as Game).daily_visits.every((v: unknown) => typeof v === "number"),
      );
    }
  } catch {
    // Unreadable snapshot: fall through with no games, so we still emit the
    // empty list below instead of crashing (an empty list passes a week
    // where nothing broke out, a crash passes nothing).
  }
  const ranked = rank(games);
  // Self-check: the answer must name eligible games only, at most ten, no repeats.
  const seen = new Set<string>();
  const ok = ranked.length <= MAX_PICKS && ranked.every((x) => {
    if (seen.has(x)) return false;
    seen.add(x);
    const g = games.find((y) => y.id === x);
    return !!g && g.visits < 25000;
  });
  if (!ok) throw new Error("internal error: invalid ranked list");
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(`${outputDir}/${id}.out`, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
