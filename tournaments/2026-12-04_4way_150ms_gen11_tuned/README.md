# 4-Way Chaturaji Engine Championship (Gen 11 + Tuned MCTS)

- **Date:** 2026.12.04
- **Format:** 96-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 4 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU on identical GitHub Actions runners, 4-ply paired clean openings, `seed=2026`)
- **Rules Referee:** Flutteraji C++ rules engine (6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 96 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-04_4way_150ms_gen11_tuned&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 96 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (release + LTO) | FPU-PUCT MCTS with subtree reuse, an embedded learned PolicyNet, and a 7.2M-step self-play NNUE (nnue-state release weights, commit ee10a25). |
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Gen 11 Dual-Head NNUE v2 (1408->256->64 value + factorized PolicyNet, 47.8% top-1 policy accuracy). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material and threat evaluation heuristic from the Chaturaj project (commit 2a2194a). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (BEST_taran0915_model.pt), running single-threaded on CPU (commit 2a2194a). |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **chaturaji-engine** | `0.786 ± 0.053` | `4.72` | `19.68` | 51.0 / 31.0 / 11.5 / 2.5 | `3143.6` (151.4ms) | 0 |
| 2 | **Flutteraji** | `0.748 ± 0.046` | `4.49` | `17.28` | 35.5 / 50.5 / 8.0 / 2.0 | `17866.5` (150.4ms) | 11 |
| 3 | **Chaturaj-Greedy** | `0.332 ± 0.060` | `1.99` | `9.83` | 8.5 / 12.5 / 45.0 / 30.0 | `1403.1` (149.4ms) | 2 |
| 4 | **Chaturaj-MLP** | `0.134 ± 0.039` | `0.80` | `5.44` | 1.0 / 2.0 / 31.5 / 61.5 | `184.3` (154.7ms) | 0 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **chaturaji-engine** | — | 0.562 | 0.844 | 0.953 |
| **Flutteraji** | 0.438 | — | 0.849 | 0.958 |
| **Chaturaj-Greedy** | 0.156 | 0.151 | — | 0.688 |
| **Chaturaj-MLP** | 0.047 | 0.042 | 0.312 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 241 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `27/22/11/5` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 62 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `13/3/11/12` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 50 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `9/0/13/20` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 24 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/6/6/0` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 135 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `20/18/0/14` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 148 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `8/0/9/17` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 100 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/9/9/25` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 81 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `10/14/16/0` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 111 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `0/20/19/3` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 111 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `12/33/6/17` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 87 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `17/12/13/9` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 55 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `8/12/1/19` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 206 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `20/9/5/32` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 105 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `24/14/6/17` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 118 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `14/17/30/14` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 114 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `21/22/6/12` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 47 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `10/3/6/6` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 90 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `10/18/5/16` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 400 (cap) | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `18/10/15/8` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 299 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `20/20/0/9` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 192 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `29/11/8/27` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 109 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `3/14/11/13` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 139 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `14/25/15/20` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 128 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `37/23/1/6` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 103 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `10/0/23/1` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 51 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `23/1/6/19` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 214 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `10/4/26/24` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 102 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `10/16/16/6` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 378 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `38/35/4/11` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 127 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `29/3/11/27` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 75 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/9/15/18` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 106 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `15/20/24/6` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 37 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `3/4/14/0` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 400 (cap) | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `4/32/11/23` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 130 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `29/3/16/15` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 90 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/15/17/17` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 65 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `5/7/0/27` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 60 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `0/8/22/9` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 98 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `10/16/20/8` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 153 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `27/21/1/4` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 46 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `20/5/18/1` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 111 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `5/23/21/13` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 148 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `24/9/14/0` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 400 (cap) | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `16/28/5/25` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 107 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `15/3/14/12` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 96 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/3/32/9` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 72 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `17/28/8/2` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 124 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `19/21/9/10` | `b1a3 a7c6 e7e6 h2f3` |
| 49 | 112 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `29/29/1/1` | `b2b3 b5c5 h7h6 g1f1` |
| 50 | 73 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `15/0/5/9` | `b2b3 b5c5 h7h6 g1f1` |
| 51 | 68 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `1/1/5/33` | `b2b3 b5c5 h7h6 g1f1` |
| 52 | 88 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/13/0/19` | `b2b3 b5c5 h7h6 g1f1` |
| 53 | 132 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `17/14/0/15` | `b1a3 a7c6 g8f6 g1f1` |
| 54 | 400 (cap) | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `21/0/12/18` | `b1a3 a7c6 g8f6 g1f1` |
| 55 | 138 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `7/11/21/25` | `b1a3 a7c6 g8f6 g1f1` |
| 56 | 126 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `8/9/7/0` | `b1a3 a7c6 g8f6 g1f1` |
| 57 | 122 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `20/19/17/1` | `c2c3 a7c6 f7f6 h2f3` |
| 58 | 230 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `16/18/0/22` | `c2c3 a7c6 f7f6 h2f3` |
| 59 | 72 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `20/12/15/2` | `c2c3 a7c6 f7f6 h2f3` |
| 60 | 41 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/14/6/9` | `c2c3 a7c6 f7f6 h2f3` |
| 61 | 114 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `15/13/12/14` | `a2a3 b7c7 g7g6 h2f1` |
| 62 | 173 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `8/13/15/18` | `a2a3 b7c7 g7g6 h2f1` |
| 63 | 87 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `1/13/15/5` | `a2a3 b7c7 g7g6 h2f1` |
| 64 | 173 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `14/31/7/12` | `a2a3 b7c7 g7g6 h2f1` |
| 65 | 89 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `13/7/22/12` | `d2d3 b8c8 f7f6 h2f1` |
| 66 | 94 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `7/15/2/14` | `d2d3 b8c8 f7f6 h2f1` |
| 67 | 92 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `26/10/21/5` | `d2d3 b8c8 f7f6 h2f1` |
| 68 | 195 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `11/17/10/27` | `d2d3 b8c8 f7f6 h2f1` |
| 69 | 400 (cap) | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `20/22/10/20` | `b1a3 b7c7 f7f6 h2f1` |
| 70 | 87 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/14/19/15` | `b1a3 b7c7 f7f6 h2f1` |
| 71 | 156 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `15/23/13/1` | `b1a3 b7c7 f7f6 h2f1` |
| 72 | 131 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `26/21/0/11` | `b1a3 b7c7 f7f6 h2f1` |
| 73 | 213 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `19/19/0/17` | `c2c3 b7c7 g7g6 h2f3` |
| 74 | 83 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `24/1/15/23` | `c2c3 b7c7 g7g6 h2f3` |
| 75 | 400 (cap) | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `22/2/22/21` | `c2c3 b7c7 g7g6 h2f3` |
| 76 | 71 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `9/11/19/10` | `c2c3 b7c7 g7g6 h2f3` |
| 77 | 163 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `23/22/1/16` | `b1a3 b6c6 g8f6 h2f1` |
| 78 | 86 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `22/9/7/22` | `b1a3 b6c6 g8f6 h2f1` |
| 79 | 128 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `11/14/20/34` | `b1a3 b6c6 g8f6 h2f1` |
| 80 | 101 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `4/25/23/8` | `b1a3 b6c6 g8f6 h2f1` |
| 81 | 35 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `11/1/11/0` | `b2b3 a7c8 g8f6 g1f1` |
| 82 | 173 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `15/22/5/21` | `b2b3 a7c8 g8f6 g1f1` |
| 83 | 94 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `14/0/19/9` | `b2b3 a7c8 g8f6 g1f1` |
| 84 | 70 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `1/14/17/10` | `b2b3 a7c8 g8f6 g1f1` |
| 85 | 64 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `14/11/0/16` | `b1a3 b5c5 g8f6 g1f1` |
| 86 | 145 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `12/4/21/16` | `b1a3 b5c5 g8f6 g1f1` |
| 87 | 120 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `12/18/21/2` | `b1a3 b5c5 g8f6 g1f1` |
| 88 | 111 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `18/19/13/13` | `b1a3 b5c5 g8f6 g1f1` |
| 89 | 382 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `31/8/27/13` | `b1a3 b7c7 f7f6 g3f3` |
| 90 | 285 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `1/21/14/18` | `b1a3 b7c7 f7f6 g3f3` |
| 91 | 128 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `22/17/18/1` | `b1a3 b7c7 f7f6 g3f3` |
| 92 | 163 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `13/25/13/14` | `b1a3 b7c7 f7f6 g3f3` |
| 93 | 133 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `25/0/14/25` | `d2d3 a7c8 g8f6 g1f1` |
| 94 | 125 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `11/1/23/25` | `d2d3 a7c8 g8f6 g1f1` |
| 95 | 106 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `1/18/11/9` | `d2d3 a7c8 g8f6 g1f1` |
| 96 | 67 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `6/0/7/13` | `d2d3 a7c8 g8f6 g1f1` |
