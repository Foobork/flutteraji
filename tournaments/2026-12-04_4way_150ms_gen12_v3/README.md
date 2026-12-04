# 4-Way Chaturaji Engine Championship (Gen 12 NNUE v3)

- **Date:** 2026.12.04
- **Format:** 96-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 4 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU on identical GitHub Actions runners, 4-ply paired clean openings, `seed=2026`)
- **Rules Referee:** Flutteraji C++ rules engine (6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 96 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-04_4way_150ms_gen12_v3&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 96 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Gen 12 Dual-Head NNUE v3 (1408->256+20->128 value + tactical 10-feature PolicyNet, 48.7% top-1 policy accuracy, +88 Elo over Gen 11). |
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (release + LTO) | FPU-PUCT MCTS with subtree reuse, an embedded learned PolicyNet, and a 7.2M-step self-play NNUE (nnue-state release weights, commit ee10a25). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material and threat evaluation heuristic from the Chaturaj project (commit 2a2194a). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (BEST_taran0915_model.pt), running single-threaded on CPU (commit 2a2194a). |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **Flutteraji** | `0.837 ± 0.041` | `5.02` | `18.72` | 55.0 / 35.5 / 5.0 / 0.5 | `11660.0` (150.7ms) | 28 |
| 2 | **chaturaji-engine** | `0.750 ± 0.049` | `4.50` | `18.62` | 39.0 / 43.5 / 12.0 / 1.5 | `2969.1` (151.2ms) | 0 |
| 3 | **Chaturaj-Greedy** | `0.299 ± 0.047` | `1.79` | `8.26` | 2.0 / 13.0 / 54.0 / 27.0 | `1597.8` (148.7ms) | 1 |
| 4 | **Chaturaj-MLP** | `0.115 ± 0.037` | `0.69` | `4.49` | 0.0 / 4.0 / 25.0 / 67.0 | `245.4` (155.7ms) | 0 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **Flutteraji** | — | 0.594 | 0.938 | 0.979 |
| **chaturaji-engine** | 0.406 | — | 0.875 | 0.969 |
| **Chaturaj-Greedy** | 0.062 | 0.125 | — | 0.708 |
| **Chaturaj-MLP** | 0.021 | 0.031 | 0.292 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 54 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `13/9/7/4` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 80 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `22/5/4/23` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 400 (cap) | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `9/2/30/32` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 46 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `9/11/7/0` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 113 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `17/16/5/4` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 373 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `16/0/5/18` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 114 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/6/25/24` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 94 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `13/13/3/0` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 154 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `31/10/27/7` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 50 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `0/25/2/14` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 98 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `16/5/18/8` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 187 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/30/5/24` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 68 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `19/1/5/15` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 400 (cap) | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `1/16/22/18` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 385 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `11/16/29/18` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 92 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `22/9/16/5` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 26 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `10/5/7/5` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 400 (cap) | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `15/20/17/22` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 105 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `22/5/23/10` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 243 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `14/33/3/26` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 400 (cap) | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `20/3/7/18` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 80 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `6/11/8/11` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 112 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `11/21/16/1` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 109 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `19/11/5/10` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 42 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `16/0/8/0` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 62 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `21/1/6/22` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 162 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `11/10/17/23` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 38 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `3/7/10/6` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 134 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `25/18/1/9` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 361 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `22/3/16/28` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 163 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/19/30/32` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 400 (cap) | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `8/23/27/0` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 150 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `26/16/26/4` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 129 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `17/20/12/30` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 74 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `23/0/27/9` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 39 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/11/7/6` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 107 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `12/7/0/13` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 70 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `0/12/28/12` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 400 (cap) | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `7/19/19/5` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 57 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `9/6/4/1` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 61 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `25/5/23/1` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 59 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `3/18/7/14` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 38 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `9/2/7/0` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 135 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `7/20/6/16` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 178 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `21/0/13/27` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 141 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `3/17/27/19` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 285 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `15/30/31/2` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 190 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `21/28/5/21` | `b1a3 a7c6 e7e6 h2f3` |
| 49 | 100 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `23/21/1/2` | `b2b3 b5c5 h7h6 g1f1` |
| 50 | 176 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `17/9/1/25` | `b2b3 b5c5 h7h6 g1f1` |
| 51 | 51 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `2/4/14/17` | `b2b3 b5c5 h7h6 g1f1` |
| 52 | 58 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `18/19/0/8` | `b2b3 b5c5 h7h6 g1f1` |
| 53 | 159 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `24/31/0/16` | `b1a3 a7c6 g8f6 g1f1` |
| 54 | 39 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `16/0/0/6` | `b1a3 a7c6 g8f6 g1f1` |
| 55 | 400 (cap) | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/3/30/32` | `b1a3 a7c6 g8f6 g1f1` |
| 56 | 76 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `12/16/12/0` | `b1a3 a7c6 g8f6 g1f1` |
| 57 | 85 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `15/5/14/7` | `c2c3 a7c6 f7f6 h2f3` |
| 58 | 77 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `11/19/1/13` | `c2c3 a7c6 f7f6 h2f3` |
| 59 | 79 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `15/6/7/3` | `c2c3 a7c6 f7f6 h2f3` |
| 60 | 51 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/16/1/15` | `c2c3 a7c6 f7f6 h2f3` |
| 61 | 135 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `12/2/11/27` | `a2a3 b7c7 g7g6 h2f1` |
| 62 | 90 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `22/6/11/13` | `a2a3 b7c7 g7g6 h2f1` |
| 63 | 52 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `12/15/3/1` | `a2a3 b7c7 g7g6 h2f1` |
| 64 | 101 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `12/7/9/6` | `a2a3 b7c7 g7g6 h2f1` |
| 65 | 158 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `33/6/23/3` | `d2d3 b8c8 f7f6 h2f1` |
| 66 | 195 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `4/21/2/24` | `d2d3 b8c8 f7f6 h2f1` |
| 67 | 74 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `14/6/16/5` | `d2d3 b8c8 f7f6 h2f1` |
| 68 | 109 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `6/21/0/20` | `d2d3 b8c8 f7f6 h2f1` |
| 69 | 142 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `22/18/17/27` | `b1a3 b7c7 f7f6 h2f1` |
| 70 | 400 (cap) | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/13/24/18` | `b1a3 b7c7 f7f6 h2f1` |
| 71 | 132 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `17/18/16/0` | `b1a3 b7c7 f7f6 h2f1` |
| 72 | 165 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `21/22/10/10` | `b1a3 b7c7 f7f6 h2f1` |
| 73 | 174 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `17/23/15/10` | `c2c3 b7c7 g7g6 h2f3` |
| 74 | 67 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `17/9/0/20` | `c2c3 b7c7 g7g6 h2f3` |
| 75 | 87 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `17/7/18/15` | `c2c3 b7c7 g7g6 h2f3` |
| 76 | 100 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `14/26/20/1` | `c2c3 b7c7 g7g6 h2f3` |
| 77 | 63 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `7/24/5/2` | `b1a3 b6c6 g8f6 h2f1` |
| 78 | 400 (cap) | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `23/6/13/26` | `b1a3 b6c6 g8f6 h2f1` |
| 79 | 74 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/9/18/16` | `b1a3 b6c6 g8f6 h2f1` |
| 80 | 105 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `6/19/19/0` | `b1a3 b6c6 g8f6 h2f1` |
| 81 | 69 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `19/1/21/0` | `b2b3 a7c8 g8f6 g1f1` |
| 82 | 123 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `7/22/5/25` | `b2b3 a7c8 g8f6 g1f1` |
| 83 | 75 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `7/0/12/8` | `b2b3 a7c8 g8f6 g1f1` |
| 84 | 94 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/18/14/19` | `b2b3 a7c8 g8f6 g1f1` |
| 85 | 154 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `25/6/0/22` | `b1a3 b5c5 g8f6 g1f1` |
| 86 | 48 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `0/9/10/16` | `b1a3 b5c5 g8f6 g1f1` |
| 87 | 400 (cap) | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `13/24/24/10` | `b1a3 b5c5 g8f6 g1f1` |
| 88 | 82 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `27/20/12/3` | `b1a3 b5c5 g8f6 g1f1` |
| 89 | 124 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `28/4/27/16` | `b1a3 b7c7 f7f6 g3f3` |
| 90 | 145 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `1/20/12/21` | `b1a3 b7c7 f7f6 g3f3` |
| 91 | 400 (cap) | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `14/17/20/3` | `b1a3 b7c7 f7f6 g3f3` |
| 92 | 94 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `12/13/3/11` | `b1a3 b7c7 f7f6 g3f3` |
| 93 | 98 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `16/0/8/17` | `d2d3 a7c8 g8f6 g1f1` |
| 94 | 110 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `9/1/21/19` | `d2d3 a7c8 g8f6 g1f1` |
| 95 | 39 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `1/8/15/8` | `d2d3 a7c8 g8f6 g1f1` |
| 96 | 37 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `14/0/0/3` | `d2d3 a7c8 g8f6 g1f1` |
