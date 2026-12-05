# 4-Way Chaturaji Engine Championship (Gen 16 NNUE v4)

- **Date:** 2026.12.05
- **Format:** 96-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 4 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU on identical GitHub Actions runners, 4-ply paired clean openings, `seed=2026`)
- **Rules Referee:** Flutteraji C++ rules engine (6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 96 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-05_4way_150ms_gen16_v4&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 96 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Gen 16 Dual-Head NNUE v4 (4x1408->256+20->128->val:64 value + tactical 10-feature PolicyNet, 57.0% top-1 policy accuracy, +39 Elo over Gen 13). |
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (release + LTO) | FPU-PUCT MCTS with subtree reuse, an embedded learned PolicyNet, and a 7.2M-step self-play NNUE (nnue-state release weights, commit ee10a25). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material and threat evaluation heuristic from the Chaturaj project (commit 2a2194a). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (BEST_taran0915_model.pt), running single-threaded on CPU (commit 2a2194a). |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **Flutteraji** | `0.835 ± 0.049` | `5.01` | `18.51` | 59.5 / 28.0 / 6.0 / 2.5 | `14639.2` (150.6ms) | 39 |
| 2 | **chaturaji-engine** | `0.707 ± 0.049` | `4.24` | `17.89` | 29.5 / 51.0 / 13.0 / 2.5 | `4005.5` (151.0ms) | 0 |
| 3 | **Chaturaj-Greedy** | `0.333 ± 0.056` | `2.00` | `9.42` | 7.0 / 12.5 / 50.0 / 26.5 | `1979.4` (148.9ms) | 3 |
| 4 | **Chaturaj-MLP** | `0.125 ± 0.038` | `0.75` | `5.29` | 0.0 / 4.5 / 27.0 / 64.5 | `343.9` (155.1ms) | 0 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **Flutteraji** | — | 0.656 | 0.891 | 0.958 |
| **chaturaji-engine** | 0.344 | — | 0.818 | 0.958 |
| **Chaturaj-Greedy** | 0.109 | 0.182 | — | 0.708 |
| **Chaturaj-MLP** | 0.042 | 0.042 | 0.292 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 66 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `17/12/5/11` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 232 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `26/13/20/17` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 105 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `14/1/31/10` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 101 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `6/26/25/0` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 69 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `15/18/0/2` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 237 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `22/0/18/20` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 202 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/24/27/25` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 44 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `8/7/3/0` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 172 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `22/7/14/13` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 128 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `14/27/3/32` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 96 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `14/6/20/8` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 54 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/11/2/10` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 117 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `29/7/0/19` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 102 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `15/9/19/15` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 259 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `16/25/26/5` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 193 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `30/26/9/9` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 113 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `18/2/15/17` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 218 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `6/25/15/26` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 41 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `22/5/5/10` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 114 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `11/22/11/20` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 187 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `15/19/27/19` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 163 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `1/27/22/5` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 135 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `15/0/15/0` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 175 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `14/15/5/20` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 63 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `16/0/8/8` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 32 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `10/1/5/19` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 137 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `5/10/26/27` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 158 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/13/19/21` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 137 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `21/20/5/3` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 97 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `22/3/6/24` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 77 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/13/21/18` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 107 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `6/25/18/0` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 35 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `11/3/14/0` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 70 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `6/26/7/9` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 53 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `15/5/11/2` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 87 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/9/9/24` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 72 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `10/8/5/19` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 335 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `10/0/22/22` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 178 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `7/19/21/5` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 124 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `18/27/10/11` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 42 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `11/10/3/2` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 112 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `0/15/17/17` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 271 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `17/19/28/13` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 103 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `6/7/5/21` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 63 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `11/7/8/23` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 45 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/5/9/8` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 88 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `7/23/27/0` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 345 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `30/18/9/5` | `b1a3 a7c6 e7e6 h2f3` |
| 49 | 24 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `8/7/1/1` | `b2b3 b5c5 h7h6 g1f1` |
| 50 | 46 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `11/1/1/12` | `b2b3 b5c5 h7h6 g1f1` |
| 51 | 50 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `2/1/10/13` | `b2b3 b5c5 h7h6 g1f1` |
| 52 | 85 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `12/24/0/12` | `b2b3 b5c5 h7h6 g1f1` |
| 53 | 87 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `19/16/0/2` | `b1a3 a7c6 g8f6 g1f1` |
| 54 | 217 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `24/8/13/21` | `b1a3 a7c6 g8f6 g1f1` |
| 55 | 80 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/11/11/19` | `b1a3 a7c6 g8f6 g1f1` |
| 56 | 124 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `7/31/20/0` | `b1a3 a7c6 g8f6 g1f1` |
| 57 | 96 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `19/9/29/3` | `c2c3 a7c6 f7f6 h2f3` |
| 58 | 155 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `6/34/4/27` | `c2c3 a7c6 f7f6 h2f3` |
| 59 | 113 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `14/1/20/6` | `c2c3 a7c6 f7f6 h2f3` |
| 60 | 125 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/25/6/24` | `c2c3 a7c6 f7f6 h2f3` |
| 61 | 90 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `16/8/5/14` | `a2a3 b7c7 g7g6 h2f1` |
| 62 | 113 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `9/1/22/23` | `a2a3 b7c7 g7g6 h2f1` |
| 63 | 119 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `13/18/15/3` | `a2a3 b7c7 g7g6 h2f1` |
| 64 | 194 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `17/18/5/13` | `a2a3 b7c7 g7g6 h2f1` |
| 65 | 97 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `23/13/19/6` | `d2d3 b8c8 f7f6 h2f1` |
| 66 | 125 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `12/18/6/20` | `d2d3 b8c8 f7f6 h2f1` |
| 67 | 64 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `11/6/12/10` | `d2d3 b8c8 f7f6 h2f1` |
| 68 | 130 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `17/26/0/24` | `d2d3 b8c8 f7f6 h2f1` |
| 69 | 156 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `20/9/21/28` | `b1a3 b7c7 f7f6 h2f1` |
| 70 | 102 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `3/11/19/25` | `b1a3 b7c7 f7f6 h2f1` |
| 71 | 82 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `10/16/21/0` | `b1a3 b7c7 f7f6 h2f1` |
| 72 | 116 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `19/22/0/9` | `b1a3 b7c7 f7f6 h2f1` |
| 73 | 308 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `26/23/19/18` | `c2c3 b7c7 g7g6 h2f3` |
| 74 | 70 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `15/1/2/18` | `c2c3 b7c7 g7g6 h2f3` |
| 75 | 170 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `20/8/26/10` | `c2c3 b7c7 g7g6 h2f3` |
| 76 | 52 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `3/12/5/11` | `c2c3 b7c7 g7g6 h2f3` |
| 77 | 279 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `17/15/0/5` | `b1a3 b6c6 g8f6 h2f1` |
| 78 | 74 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `18/11/9/13` | `b1a3 b6c6 g8f6 h2f1` |
| 79 | 107 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `9/8/11/22` | `b1a3 b6c6 g8f6 h2f1` |
| 80 | 112 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `11/18/17/5` | `b1a3 b6c6 g8f6 h2f1` |
| 81 | 393 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `21/1/18/0` | `b2b3 a7c8 g8f6 g1f1` |
| 82 | 138 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `10/30/9/29` | `b2b3 a7c8 g8f6 g1f1` |
| 83 | 74 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `15/0/16/9` | `b2b3 a7c8 g8f6 g1f1` |
| 84 | 55 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `7/16/9/22` | `b2b3 a7c8 g8f6 g1f1` |
| 85 | 126 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `12/9/10/20` | `b1a3 b5c5 g8f6 g1f1` |
| 86 | 40 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `5/1/3/11` | `b1a3 b5c5 g8f6 g1f1` |
| 87 | 150 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `10/15/19/12` | `b1a3 b5c5 g8f6 g1f1` |
| 88 | 41 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `6/12/4/3` | `b1a3 b5c5 g8f6 g1f1` |
| 89 | 71 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `21/1/14/0` | `b1a3 b7c7 f7f6 g3f3` |
| 90 | 173 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `7/23/12/27` | `b1a3 b7c7 f7f6 g3f3` |
| 91 | 192 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `19/20/21/6` | `b1a3 b7c7 f7f6 g3f3` |
| 92 | 120 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `17/17/6/14` | `b1a3 b7c7 f7f6 g3f3` |
| 93 | 107 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `21/0/10/17` | `d2d3 a7c8 g8f6 g1f1` |
| 94 | 216 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `1/4/28/29` | `d2d3 a7c8 g8f6 g1f1` |
| 95 | 175 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `16/22/22/13` | `d2d3 a7c8 g8f6 g1f1` |
| 96 | 92 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `22/0/5/22` | `d2d3 a7c8 g8f6 g1f1` |
