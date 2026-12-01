# 4-Way Chaturaji Engine Championship (Flutteraji Gen 10 vs chaturaji-engine vs Chaturaj)

- **Date:** 2026.12.02
- **Format:** 48-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 2 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU, 4-ply paired openings, `seed=2026`)
- **Rules Referee:** Flutteraji `chaturaji.dll` (full Chaturaji rules: 6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 48 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-02_4way_150ms&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 48 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (`release` + LTO) | FPU-PUCT MCTS with subtree reuse, embedded learned `PolicyNet`, and 7.2M-step self-play NNUE (`nnue-state` release weights, commit `ee10a25`). |
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS with subtree reuse, 2-player Claim-Win filter, and **Gen 10 Dual-Head NNUE v2** (`1408→256→64` value + factorized `from`/`piece-to`/`tactical` PolicyNet, ~404k params, trained on 8,000 cloud self-play games). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material & threat evaluation heuristic (commit `2a2194a`). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (`BEST_taran0915_model.pt`) running single-threaded on CPU. |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **chaturaji-engine** | `0.826 ± 0.075` | `4.96` | `20.46` | 29.5 / 14.0 / 2.5 / 2.0 | `1956.9` (152.1ms) | 0 |
| 2 | **Flutteraji** | `0.726 ± 0.068` | `4.35` | `17.96` | 16.0 / 25.5 / 5.5 / 1.0 | `13511.4` (150.7ms) | 9 |
| 3 | **Chaturaj-Greedy** | `0.347 ± 0.068` | `2.08` | `9.62` | 1.5 / 8.5 / 28.5 / 9.5 | `837.0` (156.7ms) | 1 |
| 4 | **Chaturaj-MLP** | `0.101 ± 0.056` | `0.60` | `3.75` | 1.0 / 0.0 / 11.5 / 35.5 | `51.1` (158.1ms) | 1 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **chaturaji-engine** | — | 0.646 | 0.896 | 0.938 |
| **Flutteraji** | 0.354 | — | 0.865 | 0.958 |
| **Chaturaj-Greedy** | 0.104 | 0.135 | — | 0.802 |
| **Chaturaj-MLP** | 0.062 | 0.042 | 0.198 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 141 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `31/23/7/1` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 66 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `8/3/9/8` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 116 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `19/0/17/27` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 90 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/21/29/4` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 400 (cap) | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `21/22/0/7` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 216 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `29/0/7/16` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 143 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/25/12/13` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 158 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `18/22/29/5` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 67 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `20/2/12/6` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 216 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `6/30/10/24` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 165 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `23/5/22/10` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 120 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `4/23/6/27` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 114 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `18/14/5/19` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 102 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `6/5/19/21` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 103 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `11/18/1/13` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 150 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `38/21/12/6` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 134 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `20/8/25/14` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 60 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `0/10/12/16` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 205 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `20/14/22/5` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 170 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `15/31/0/27` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 400 (cap) | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `21/1/10/23` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 400 (cap) | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `5/0/27/26` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 147 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `12/0/12/3` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 73 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `14/8/5/13` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 57 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `11/0/8/3` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 35 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `10/5/5/9` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 57 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `1/2/20/14` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 125 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/14/23/16` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 42 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `10/9/6/2` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 133 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `34/0/7/21` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 151 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `0/7/28/23` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 113 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `14/21/16/9` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 58 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `9/4/18/0` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 400 (cap) | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `14/26/9/24` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 244 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `26/5/22/19` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 139 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/19/15/14` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 67 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `10/5/0/14` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 78 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `0/12/21/19` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 51 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `1/14/14/6` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 400 (cap) | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `21/19/2/12` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 89 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `16/8/27/2` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 64 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `3/11/7/14` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 400 (cap) | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `27/12/24/0` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 135 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `11/22/1/21` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 88 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `16/1/12/19` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 110 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/18/30/8` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 105 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `10/31/15/6` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 142 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `21/23/3/16` | `b1a3 a7c6 e7e6 h2f3` |
