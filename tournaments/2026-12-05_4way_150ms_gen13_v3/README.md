# 4-Way Chaturaji Engine Championship (Gen 13 NNUE v3)

- **Date:** 2026.12.05
- **Format:** 96-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 4 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU on identical GitHub Actions runners, 4-ply paired clean openings, `seed=2026`)
- **Rules Referee:** Flutteraji C++ rules engine (6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 96 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-05_4way_150ms_gen13_v3&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 96 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Gen 13 Dual-Head NNUE v3 (1408->256+20->128 value + tactical 10-feature PolicyNet, 54.3% top-1 policy accuracy, +38 Elo over Gen 12). |
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (release + LTO) | FPU-PUCT MCTS with subtree reuse, an embedded learned PolicyNet, and a 7.2M-step self-play NNUE (nnue-state release weights, commit ee10a25). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material and threat evaluation heuristic from the Chaturaj project (commit 2a2194a). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (BEST_taran0915_model.pt), running single-threaded on CPU (commit 2a2194a). |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **Flutteraji** | `0.830 ± 0.046` | `4.98` | `18.46` | 56.0 / 32.5 / 6.0 / 1.5 | `11307.5` (150.7ms) | 30 |
| 2 | **chaturaji-engine** | `0.719 ± 0.055` | `4.31` | `18.17` | 35.5 / 45.0 / 10.5 / 5.0 | `2863.2` (151.3ms) | 0 |
| 3 | **Chaturaj-Greedy** | `0.306 ± 0.052` | `1.83` | `7.77` | 4.5 / 12.0 / 50.5 / 29.0 | `1593.2` (148.4ms) | 5 |
| 4 | **Chaturaj-MLP** | `0.146 ± 0.041` | `0.88` | `4.77` | 0.0 / 6.5 / 29.0 / 60.5 | `207.1` (154.1ms) | 0 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **Flutteraji** | — | 0.615 | 0.927 | 0.948 |
| **chaturaji-engine** | 0.385 | — | 0.839 | 0.932 |
| **Chaturaj-Greedy** | 0.073 | 0.161 | — | 0.682 |
| **Chaturaj-MLP** | 0.052 | 0.068 | 0.318 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 170 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `30/28/7/1` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 81 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `24/1/6/26` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 76 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `8/11/16/9` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 144 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/23/15/11` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 57 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `16/0/6/10` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 139 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `22/1/1/25` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 94 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/8/16/23` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 210 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `8/7/3/0` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 197 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `35/19/17/5` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 179 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `10/23/0/24` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 85 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `12/2/26/6` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 51 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/16/5/8` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 108 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `20/1/9/19` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 365 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `1/10/24/26` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 143 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `5/16/17/1` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 172 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `17/24/12/9` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 45 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `13/12/14/5` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 83 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `5/19/1/15` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 191 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `19/1/14/5` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 400 (cap) | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `3/26/0/27` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 178 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `21/14/17/20` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 238 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `14/3/24/25` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 399 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `21/20/37/1` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 112 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `19/14/5/12` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 51 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `19/0/11/1` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 42 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `9/0/0/10` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 145 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `3/6/23/27` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 30 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `4/7/6/6` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 107 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `13/17/0/14` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 39 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `5/0/8/10` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 400 (cap) | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/10/34/35` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 94 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `8/14/15/6` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 400 (cap) | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `22/8/25/0` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 165 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `7/20/4/22` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 56 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `19/5/4/1` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 88 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `14/12/1/28` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 111 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `23/5/0/21` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 117 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `4/0/16/19` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 229 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `2/14/19/6` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 175 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `22/24/7/3` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 52 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `11/6/4/14` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 167 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `0/18/19/21` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 102 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `25/10/19/0` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 301 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `18/18/0/17` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 110 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `4/0/13/19` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 43 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `3/6/18/10` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 400 (cap) | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `25/18/18/5` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 35 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `12/6/5/0` | `b1a3 a7c6 e7e6 h2f3` |
| 49 | 92 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `17/16/1/0` | `b2b3 b5c5 h7h6 g1f1` |
| 50 | 135 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `14/1/7/14` | `b2b3 b5c5 h7h6 g1f1` |
| 51 | 59 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `1/7/15/17` | `b2b3 b5c5 h7h6 g1f1` |
| 52 | 121 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `7/24/0/9` | `b2b3 b5c5 h7h6 g1f1` |
| 53 | 102 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `20/14/0/8` | `b1a3 a7c6 g8f6 g1f1` |
| 54 | 39 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `12/0/3/9` | `b1a3 a7c6 g8f6 g1f1` |
| 55 | 174 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `1/13/25/24` | `b1a3 a7c6 g8f6 g1f1` |
| 56 | 110 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `2/28/26/0` | `b1a3 a7c6 g8f6 g1f1` |
| 57 | 57 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `10/5/14/6` | `c2c3 a7c6 f7f6 h2f3` |
| 58 | 113 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `10/23/3/21` | `c2c3 a7c6 f7f6 h2f3` |
| 59 | 116 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `24/5/18/8` | `c2c3 a7c6 f7f6 h2f3` |
| 60 | 81 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/18/13/16` | `c2c3 a7c6 f7f6 h2f3` |
| 61 | 92 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `11/4/13/19` | `a2a3 b7c7 g7g6 h2f1` |
| 62 | 115 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `12/7/24/18` | `a2a3 b7c7 g7g6 h2f1` |
| 63 | 116 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `6/16/18/7` | `a2a3 b7c7 g7g6 h2f1` |
| 64 | 145 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `22/23/2/15` | `a2a3 b7c7 g7g6 h2f1` |
| 65 | 78 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `20/9/23/0` | `d2d3 b8c8 f7f6 h2f1` |
| 66 | 107 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `13/14/15/16` | `d2d3 b8c8 f7f6 h2f1` |
| 67 | 400 (cap) | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `14/1/15/9` | `d2d3 b8c8 f7f6 h2f1` |
| 68 | 400 (cap) | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `0/24/9/27` | `d2d3 b8c8 f7f6 h2f1` |
| 69 | 121 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `20/12/12/22` | `b1a3 b7c7 f7f6 h2f1` |
| 70 | 143 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `8/4/17/25` | `b1a3 b7c7 f7f6 h2f1` |
| 71 | 119 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `15/29/16/7` | `b1a3 b7c7 f7f6 h2f1` |
| 72 | 167 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `22/25/7/20` | `b1a3 b7c7 f7f6 h2f1` |
| 73 | 169 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `27/25/8/8` | `c2c3 b7c7 g7g6 h2f3` |
| 74 | 72 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `6/5/1/11` | `c2c3 b7c7 g7g6 h2f3` |
| 75 | 45 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `3/5/9/0` | `c2c3 b7c7 g7g6 h2f3` |
| 76 | 83 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `17/18/17/4` | `c2c3 b7c7 g7g6 h2f3` |
| 77 | 72 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `21/17/1/7` | `b1a3 b6c6 g8f6 h2f1` |
| 78 | 400 (cap) | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `12/6/14/16` | `b1a3 b6c6 g8f6 h2f1` |
| 79 | 133 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/8/22/20` | `b1a3 b6c6 g8f6 h2f1` |
| 80 | 85 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `10/17/16/0` | `b1a3 b6c6 g8f6 h2f1` |
| 81 | 100 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `25/0/20/0` | `b2b3 a7c8 g8f6 g1f1` |
| 82 | 126 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `17/25/6/21` | `b2b3 a7c8 g8f6 g1f1` |
| 83 | 73 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `12/0/13/4` | `b2b3 a7c8 g8f6 g1f1` |
| 84 | 107 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/14/6/35` | `b2b3 a7c8 g8f6 g1f1` |
| 85 | 117 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `19/2/5/14` | `b1a3 b5c5 g8f6 g1f1` |
| 86 | 38 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `1/5/7/8` | `b1a3 b5c5 g8f6 g1f1` |
| 87 | 147 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `10/25/26/15` | `b1a3 b5c5 g8f6 g1f1` |
| 88 | 149 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `19/10/10/15` | `b1a3 b5c5 g8f6 g1f1` |
| 89 | 118 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `23/12/22/14` | `b1a3 b7c7 f7f6 g3f3` |
| 90 | 400 (cap) | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `0/26/5/24` | `b1a3 b7c7 f7f6 g3f3` |
| 91 | 400 (cap) | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `27/16/19/1` | `b1a3 b7c7 f7f6 g3f3` |
| 92 | 70 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `1/19/4/31` | `b1a3 b7c7 f7f6 g3f3` |
| 93 | 77 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `15/0/5/16` | `d2d3 a7c8 g8f6 g1f1` |
| 94 | 225 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `1/8/23/25` | `d2d3 a7c8 g8f6 g1f1` |
| 95 | 387 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `12/25/26/11` | `d2d3 a7c8 g8f6 g1f1` |
| 96 | 126 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `23/0/3/29` | `d2d3 a7c8 g8f6 g1f1` |
