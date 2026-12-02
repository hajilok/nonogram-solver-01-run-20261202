// Nonogram solver.
//
// Method, in layers:
//  1. Complete line solving: each row/column clue is a deterministic automaton;
//     forward/backward reachability over (position, state) finds every cell
//     forced by that line alone. A propagation queue applies forced cells and
//     re-solves perpendicular lines until fixpoint or contradiction.
//  2. Belief propagation + decimation for the large, sparse-constraint puzzles
//     where line solving stalls with most cells unknown: row and column factors
//     exchange log-odds messages computed by weighted placement counting on the
//     same automaton. The most confident cells are fixed in small batches,
//     with line propagation and message refreshes between batches.
//  3. Exact search for the residual: depth-first branching with probing
//     (each candidate cell is tried both ways under propagation; a side that
//     contradicts forces the other) and belief-guided value ordering.
//  4. Deterministic restarts: a failed attempt retries with a different seeded
//     decimation tie-break. All budgets are work counters (line solves and
//     belief-propagation line passes), never wall clock, so two runs of the
//     program produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- line automaton ----------
// States: gap_b (space before block b), inside block b after r cells, sep_b
// (block b just finished; next cell must be empty). Transitions are
// deterministic per symbol, so line solving and weighted placement counting
// are both exact dynamic programs over (position, state).
function buildLine(cells: Int32Array, clue: number[]) {
  const k = clue.length;
  const gap: number[] = [], sep: number[] = [], inside: number[][] = [];
  let S = 0;
  for (let b = 0; b <= k; b++) gap.push(S++);
  for (let b = 0; b < k; b++) {
    inside.push([]);
    for (let r = 1; r < clue[b]!; r++) inside[b]!.push(S++);
    sep.push(S++);
  }
  const t0 = new Int16Array(S).fill(-1); // on '.'
  const t1 = new Int16Array(S).fill(-1); // on '#'
  const accept = new Uint8Array(S);
  t0[gap[k]!] = gap[k]!;
  accept[gap[k]!] = 1;
  for (let b = 0; b < k; b++) {
    t0[gap[b]!] = gap[b]!;
    t1[gap[b]!] = clue[b] === 1 ? sep[b]! : inside[b]![0]!;
    for (let r = 1; r < clue[b]!; r++) {
      const st = inside[b]![r - 1]!;
      t1[st] = r === clue[b]! - 1 ? sep[b]! : inside[b]![r]!;
    }
    t0[sep[b]!] = gap[b + 1]!;
    if (b === k - 1) accept[sep[b]!] = 1;
  }
  return { cells, n: cells.length, S, t0, t1, accept, start: gap[0]! };
}
type Line = ReturnType<typeof buildLine>;

const FWD = new Uint8Array(128 * 160);
const BWD = new Uint8Array(128 * 160);
const FF = new Float64Array(128 * 160);
const BB = new Float64Array(128 * 160);

// Solve one line against the grid, applying forced cells and reporting each
// changed cell through `enqueue`. Returns false on contradiction.
function solveLine(grid: Int8Array, line: Line, enqueue: (cell: number) => void): boolean {
  const { cells, n, S, t0, t1, accept, start } = line;
  const size = (n + 1) * S;
  FWD.fill(0, 0, size); BWD.fill(0, 0, size);
  FWD[start] = 1;
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]!]!;
    const base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!FWD[base + s]) continue;
      if (v !== FILLED) { const t = t0[s]!; if (t >= 0) FWD[next + t] = 1; }
      if (v !== EMPTY) { const t = t1[s]!; if (t >= 0) FWD[next + t] = 1; }
    }
  }
  let anyAccept = false;
  for (let s = 0; s < S; s++) if (accept[s]) { BWD[n * S + s] = 1; if (FWD[n * S + s]) anyAccept = true; }
  if (!anyAccept) return false;
  for (let i = n - 1; i >= 0; i--) {
    const v = grid[cells[i]!]!;
    const base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (v !== FILLED) { const t = t0[s]!; if (t >= 0 && BWD[next + t]) ok = 1; }
      if (!ok && v !== EMPTY) { const t = t1[s]!; if (t >= 0 && BWD[next + t]) ok = 1; }
      BWD[base + s] = ok;
    }
  }
  for (let i = 0; i < n; i++) {
    const cell = cells[i]!;
    if (grid[cell] !== UNKNOWN) continue;
    const base = i * S, next = (i + 1) * S;
    let can0 = false, can1 = false;
    for (let s = 0; s < S && !(can0 && can1); s++) {
      if (!FWD[base + s]) continue;
      if (!can0) { const t = t0[s]!; if (t >= 0 && BWD[next + t]) can0 = true; }
      if (!can1) { const t = t1[s]!; if (t >= 0 && BWD[next + t]) can1 = true; }
    }
    if (!can0 && !can1) return false;
    if (can0 !== can1) {
      grid[cell] = can1 ? FILLED : EMPTY;
      enqueue(cell);
    }
  }
  return true;
}

// Weighted placement counting: given per-cell weights wf (filled) / we (empty),
// write the posterior probability of filled for each cell into `out`.
// Returns false when no placement has positive weight.
function linePosterior(line: Line, wf: Float64Array, we: Float64Array, out: Float64Array): boolean {
  const { n, S, t0, t1, accept, start } = line;
  FF.fill(0, 0, (n + 1) * S); BB.fill(0, 0, (n + 1) * S);
  FF[start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const fv = FF[base + s]!;
      if (!fv) continue;
      const a = t0[s]!; if (a >= 0) FF[next + a] += fv * we[i]!;
      const b = t1[s]!; if (b >= 0) FF[next + b] += fv * wf[i]!;
    }
    for (let s = 0; s < S; s++) sum += FF[next + s]!;
    if (sum === 0) return false;
    for (let s = 0; s < S; s++) FF[next + s] /= sum;
  }
  let any = false;
  for (let s = 0; s < S; s++) if (accept[s]) { BB[n * S + s] = 1; if (FF[n * S + s]! > 0) any = true; }
  if (!any) return false;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, next = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const a = t0[s]!; if (a >= 0) v += we[i]! * BB[next + a]!;
      const b = t1[s]!; if (b >= 0) v += wf[i]! * BB[next + b]!;
      BB[base + s] = v; sum += v;
    }
    if (sum === 0) return false;
    for (let s = 0; s < S; s++) BB[base + s] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    let a0 = 0, a1 = 0;
    for (let s = 0; s < S; s++) {
      const fv = FF[base + s]!;
      if (!fv) continue;
      const a = t0[s]!; if (a >= 0) a0 += fv * we[i]! * BB[next + a]!;
      const b = t1[s]!; if (b >= 0) a1 += fv * wf[i]! * BB[next + b]!;
    }
    out[i] = a1 / (a0 + a1);
  }
  return true;
}

// ---------- puzzle ----------
interface Puzzle {
  id: string; w: number; h: number; lines: Line[]; seed: number;
}

function parsePuzzle(id: string, text: string): Puzzle {
  const raw = text.split('\n');
  const [w, h] = raw[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (line: string | undefined): number[] => {
    if (!line || !line.trim()) return [];
    return line.trim().split(/\s+/).map(Number).filter((x) => x > 0);
  };
  const rowClues = Array.from({ length: h }, (_, r) => clue(raw[1 + r]));
  const colClues = Array.from({ length: w }, (_, c) => clue(raw[1 + h + c]));
  const lines: Line[] = [];
  for (let r = 0; r < h; r++) {
    const cells = new Int32Array(w);
    for (let c = 0; c < w; c++) cells[c] = r * w + c;
    lines.push(buildLine(cells, rowClues[r]!));
  }
  for (let c = 0; c < w; c++) {
    const cells = new Int32Array(h);
    for (let r = 0; r < h; r++) cells[r] = r * w + c;
    lines.push(buildLine(cells, colClues[c]!));
  }
  let seed = 2166136261;
  for (let i = 0; i < text.length; i++) { seed ^= text.charCodeAt(i); seed = Math.imul(seed, 16777619); }
  return { id, w, h, lines, seed: seed >>> 0 };
}

let work = 0; // deterministic budget unit: 1 per line solve, 3 per BP line pass

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Propagate forced cells from a seed set of lines.
// Returns 0 at fixpoint, -1 on contradiction, 1 when the budget runs out.
function propagate(p: Puzzle, grid: Int8Array, seed: number[], budgetEnd: number): number {
  const { w, h, lines } = p;
  const inQ = new Uint8Array(lines.length);
  const queue: number[] = [];
  let head = 0;
  const push = (li: number) => { if (!inQ[li]) { inQ[li] = 1; queue.push(li); } };
  for (const li of seed) push(li);
  let cur = -1;
  const enqueueCell = (cell: number) => {
    const r = (cell / w) | 0, c = cell % w;
    push(cur < h ? h + c : r);
  };
  while (head < queue.length) {
    if (work >= budgetEnd) return 1;
    cur = queue[head++]!;
    inQ[cur] = 0;
    work++;
    if (!solveLine(grid, lines[cur]!, enqueueCell)) return -1;
  }
  return 0;
}

// ---------- belief propagation ----------
const logit = (x: number) => {
  const c = Math.min(1 - 1e-12, Math.max(1e-12, x));
  return Math.log(c / (1 - c));
};
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

// mR / mC hold the log-odds message each cell receives from its row / column
// factor. One sweep updates every line factor once, in fixed order.
function beliefSweeps(p: Puzzle, grid: Int8Array, mR: Float64Array, mC: Float64Array,
                      sweeps: number, damping: number, budgetEnd: number): boolean {
  const { h, lines } = p;
  const wf = new Float64Array(128), we = new Float64Array(128), out = new Float64Array(128);
  for (let sw = 0; sw < sweeps; sw++) {
    for (let li = 0; li < lines.length; li++) {
      if (work >= budgetEnd) return false;
      work += 3;
      const line = lines[li]!;
      const isRow = li < h;
      const mOther = isRow ? mC : mR;
      const mSelf = isRow ? mR : mC;
      for (let i = 0; i < line.n; i++) {
        const cell = line.cells[i]!;
        const v = grid[cell]!;
        if (v === FILLED) { wf[i] = 1; we[i] = 0; }
        else if (v === EMPTY) { wf[i] = 0; we[i] = 1; }
        else { const pr = sigmoid(mOther[cell]!); wf[i] = pr; we[i] = 1 - pr; }
      }
      if (!linePosterior(line, wf, we, out)) return false;
      for (let i = 0; i < line.n; i++) {
        const cell = line.cells[i]!;
        if (grid[cell] !== UNKNOWN) continue;
        const ext = Math.max(-12, Math.min(12, logit(out[i]!) - mOther[cell]!));
        mSelf[cell] = (1 - damping) * mSelf[cell]! + damping * ext;
      }
    }
  }
  return true;
}

// ---------- exact search with probing ----------
interface SearchResult { grid: Int8Array | null; exhausted: boolean }

function exactSearch(p: Puzzle, grid: Int8Array, seed: number[],
                     mR: Float64Array, mC: Float64Array, budgetEnd: number): SearchResult {
  const st = propagate(p, grid, seed, budgetEnd);
  if (st === -1) return { grid: null, exhausted: true };
  if (st === 1) return { grid: null, exhausted: false };
  // Probing rounds: try candidate cells both ways; a contradicting side
  // forces the other value without branching.
  for (let iter = 0; iter < 3; iter++) {
    const unk: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk.push(i);
    if (unk.length === 0) return { grid, exhausted: true };
    if (unk.length > 600) break;
    const lu = new Int32Array(p.lines.length);
    p.lines.forEach((line, li) => {
      let n = 0;
      for (const c of line.cells) if (grid[c] === UNKNOWN) n++;
      lu[li] = n;
    });
    unk.sort((a, b) =>
      ((lu[(a / p.w) | 0]! + lu[p.h + (a % p.w)]!) - (lu[(b / p.w) | 0]! + lu[p.h + (b % p.w)]!)) || a - b);
    let forcedAny = false;
    for (const cell of unk.slice(0, 80)) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work >= budgetEnd) return { grid: null, exhausted: false };
      const r = (cell / p.w) | 0, c = cell % p.w;
      let contraF = false, contraE = false;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const s2 = propagate(p, g, [r, p.h + c], budgetEnd);
        if (s2 === -1) { if (v === FILLED) contraF = true; else contraE = true; }
        else if (s2 === 1) return { grid: null, exhausted: false };
      }
      if (contraF && contraE) return { grid: null, exhausted: true };
      if (contraF || contraE) {
        grid[cell] = contraF ? EMPTY : FILLED;
        forcedAny = true;
        const s3 = propagate(p, grid, [r, p.h + c], budgetEnd);
        if (s3 === -1) return { grid: null, exhausted: true };
        if (s3 === 1) return { grid: null, exhausted: false };
      }
    }
    if (!forcedAny) break;
  }
  const unk: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk.push(i);
  if (unk.length === 0) return { grid, exhausted: true };
  // Branch on the cell belief propagation is most confident about (falling
  // back to index order when beliefs are flat, e.g. small puzzles).
  unk.sort((a, b) => (Math.abs(mR[b]! + mC[b]!) - Math.abs(mR[a]! + mC[a]!)) || a - b);
  const cell = unk[0]!;
  const r = (cell / p.w) | 0, c = cell % p.w;
  const first = mR[cell]! + mC[cell]! > 0 ? FILLED : EMPTY;
  let exhausted = true;
  for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
    if (work >= budgetEnd) return { grid: null, exhausted: false };
    const g = grid.slice();
    g[cell] = v;
    const res = exactSearch(p, g, [r, p.h + c], mR, mC, budgetEnd);
    if (res.grid) return res;
    if (!res.exhausted) exhausted = false;
  }
  return { grid: null, exhausted };
}

// Seeded PRNG (mulberry32) for decimation tie-breaking; the seed derives from
// the puzzle text and attempt number, so restarts are deterministic.
function mulberry(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One full attempt. Returns a solved grid, or null (with the best partial
// grid seen written into `partial`).
function attempt(p: Puzzle, attemptNo: number, budgetEnd: number, partial: Int8Array): Int8Array | null {
  const grid = new Int8Array(p.w * p.h);
  const all = p.lines.map((_, i) => i);
  if (propagate(p, grid, all, budgetEnd) !== 0) return null;
  let unknown = countUnknown(grid);
  if (unknown === 0) return grid;
  const mR = new Float64Array(p.w * p.h);
  const mC = new Float64Array(p.w * p.h);
  const damping = [0.5, 0.5, 0.35, 0.65, 0.5, 0.4][attemptNo % 6]!;
  const selNoise = [0, 3, 6, 1.5, 10, 4][attemptNo % 6]!;
  const rnd = mulberry(p.seed ^ Math.imul(attemptNo + 1, 2654435761));
  const exactThreshold = Math.max(250, Math.floor(p.w * p.h * 0.10));
  if (unknown > exactThreshold) {
    if (!beliefSweeps(p, grid, mR, mC, 20, damping, budgetEnd)) return null;
    // Decimation: fix the most confident 3% of unknown cells per round.
    for (let round = 0; round < 200 && unknown > exactThreshold; round++) {
      const cand: [number, number][] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) cand.push([Math.abs(mR[i]! + mC[i]!) + rnd() * selNoise, i]);
      }
      cand.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const take = Math.max(5, Math.floor(cand.length * 0.03));
      const seedSet = new Set<number>();
      for (let j = 0; j < Math.min(take, cand.length); j++) {
        const cell = cand[j]![1];
        grid[cell] = mR[cell]! + mC[cell]! > 0 ? FILLED : EMPTY;
        seedSet.add((cell / p.w) | 0);
        seedSet.add(p.h + (cell % p.w));
      }
      const st = propagate(p, grid, [...seedSet], budgetEnd);
      unknown = countUnknown(grid);
      if (unknown < countUnknown(partial)) partial.set(grid);
      if (st !== 0) return null;
      if (unknown === 0) return grid;
      if (unknown > exactThreshold && !beliefSweeps(p, grid, mR, mC, 4, damping, budgetEnd)) return null;
    }
  } else if (unknown > 60) {
    beliefSweeps(p, grid, mR, mC, 20, damping, budgetEnd);
  }
  const res = exactSearch(p, grid, all, mR, mC, budgetEnd);
  return res.grid;
}

function solvePuzzle(p: Puzzle, budget: number, attemptStart: number): { grid: Int8Array; solved: boolean; attempts: number } {
  const budgetEnd = work + budget;
  const partial = new Int8Array(p.w * p.h);
  propagate(p, partial, p.lines.map((_, i) => i), budgetEnd);
  let attempts = 0;
  // Each attempt gets a slice of the remaining budget so one bad decimation
  // path cannot starve the restarts; later attempts may use what is left.
  while (work < budgetEnd) {
    const remaining = budgetEnd - work;
    const slice = attempts === 0 ? Math.max(remaining >> 1, Math.min(remaining, 120000)) : remaining;
    const res = attempt(p, attemptStart + attempts, work + slice, partial);
    attempts++;
    if (res) return { grid: res, solved: true, attempts };
    if (attempts >= 8) break;
  }
  return { grid: partial, solved: false, attempts };
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles: Puzzle[] = [];
for (const id of readdirSync(I).sort()) {
  try {
    puzzles.push(parsePuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  } catch { /* skip non-instance entries */ }
}
// Smallest first so easy puzzles bank their points before hard ones spend.
// Two passes: a fair share for everyone, then leftovers to the unsolved.
const TOTAL_BUDGET = 1600000;
const order = [...puzzles].sort((a, b) => a.w * a.h - b.w * b.h || (a.id < b.id ? -1 : 1));
const totalArea = puzzles.reduce((a, p) => a + p.w * p.h, 0) || 1;
const results = new Map<string, { grid: Int8Array; solved: boolean; attempts: number }>();
for (const p of order) {
  const share = Math.floor(TOTAL_BUDGET * 0.75 * (p.w * p.h) / totalArea) + 20000;
  results.set(p.id, solvePuzzle(p, Math.min(share, TOTAL_BUDGET - work), 0));
}
for (const p of order) {
  const prev = results.get(p.id)!;
  if (prev.solved || work >= TOTAL_BUDGET) continue;
  const unsolved = order.filter((q) => !results.get(q.id)!.solved).length;
  const share = Math.floor((TOTAL_BUDGET - work) / Math.max(1, unsolved));
  const res = solvePuzzle(p, share, prev.attempts);
  if (res.solved || countUnknown(res.grid) < countUnknown(prev.grid)) results.set(p.id, res);
}
for (const p of puzzles) {
  const grid = results.get(p.id)!.grid;
  const rows: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let row = '';
    for (let c = 0; c < p.w; c++) row += grid[r * p.w + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
