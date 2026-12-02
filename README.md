[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=41fw6r6c)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/hajilok/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?ref=41fw6r6c)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/hajilok/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?ref=41fw6r6c)

# Painting by Numbers, Guided by Belief

A nonogram solver for large random puzzles, in a single dependency-free
`main.ts` (Node 22). It reads every instance under `/input/<id>/puzzle.txt`
and writes `/output/<id>/solution.txt`; `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` override those roots for local runs.

## Why this shape

The interesting regime of these puzzles is a phase transition. Small or
dense grids collapse almost completely under line solving alone, while the
big near-half-filled ones barely move: nearly every cell stays unknown after
propagation, and naive backtracking drowns because contradictions surface
only thousands of guesses later. So the solver layers three mechanisms, each
covering the regime where the previous one stalls.

## Algorithm

1. **Complete line solving.** Each row and column clue compiles to a small
   deterministic automaton (gap, inside-a-block, and just-finished-a-block
   states). Forward/backward reachability over (position, state) determines
   exactly which cells that line forces. A propagation queue applies forced
   cells and re-solves perpendicular lines to a fixpoint.
2. **Belief propagation with decimation.** When line solving stalls with
   most cells unknown, row and column factors exchange log-odds messages.
   Each message comes from weighted placement counting on the same automaton
   — a forward/backward dynamic program that yields exact per-cell
   posteriors for that line given the incoming messages. The most confident
   few percent of cells are then fixed, propagation runs again, messages
   refresh, and the cycle repeats. This walks the grid toward a solution
   instead of guessing blindly.
3. **Exact residual search.** Once roughly a tenth of the cells remain, the
   solver switches to depth-first search with probing: candidate cells are
   tried both ways under propagation, a contradicting side forces the other
   value for free, and branching follows the belief ordering. Switching to
   exact search before decimation errors accumulate is what closes the
   hardest puzzles.

Failed attempts restart with a different seeded decimation tie-break and
message damping. Puzzles are attempted smallest-first under a shared work
budget, with leftover budget redistributed to any unsolved puzzle.

## Determinism

Budgets count work units (line solves and belief-propagation line passes),
never wall-clock time, and all randomness comes from a PRNG seeded by the
puzzle text and attempt number. Two runs on the same input produce
byte-identical output. Every instance always gets a well-formed grid, even
if its budget runs out before a full solution is found.

## Local check

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

On the practice set this solves all ten puzzles in roughly ten seconds.
