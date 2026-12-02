# 4-Way Chaturaji Engine Championship (Flutteraji Gen 11 vs chaturaji-engine vs Chaturaj)

- **Date:** 2026.12.02
- **Format:** 48-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × 2 round(s))
- **Time Control:** `150 ms/move` (single-threaded CPU, 4-ply paired openings, `seed=2026`)
- **Rules Referee:** Flutteraji `chaturaji.dll` (full Chaturaji rules: 6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)
- **Interactive Replay:** [Watch all 48 games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t=2026-12-02_4way_150ms_gen11&g=1&p=0)
- **Full Game Scores:**
  - [`tournament.pgn4`](tournament.pgn4) — all 48 games in human-readable 4-player Chaturaji PGN4 format
  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)
  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)

## Competing Engines

| Engine | Project | Language | Architecture & Configuration |
|---|---|---|---|
| **chaturaji-engine** | [manfredmirsch/chaturaji-engine](https://github.com/manfredmirsch/chaturaji-engine) | Rust (`release` + LTO) | FPU-PUCT MCTS with subtree reuse, embedded learned `PolicyNet`, and 7.2M-step self-play NNUE (`nnue-state` release weights, commit `ee10a25`). |
| **Flutteraji** | [Foobork/flutteraji](https://github.com/Foobork/flutteraji) | C++ (AVX2) / Flutter | FPU-PUCT MCTS with subtree reuse, 2-player Claim-Win filter, and **Gen 11 Dual-Head NNUE v2** (`1408→256→64` value + factorized `from`/`piece-to`/`tactical` PolicyNet, ~404k params, trained on 1.51M positions from 8,000 PolicyNet self-play games, 47.8% top-1 policy acc). |
| **Chaturaj-Greedy** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python | Paranoid alpha-beta search with a hand-crafted material & threat evaluation heuristic (commit `2a2194a`). |
| **Chaturaj-MLP** | [ArnoUUU/Chaturaj](https://github.com/ArnoUUU/Chaturaj) | Python / PyTorch | AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP (`BEST_taran0915_model.pt`) running single-threaded on CPU. |

## Standings

| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | **chaturaji-engine** | `0.819 ± 0.070` | `4.92` | `20.58` | 28.3 / 14.7 / 3.7 / 1.3 | `2046.5` (152.0ms) | 0 |
| 2 | **Flutteraji** | `0.764 ± 0.057` | `4.58` | `17.92` | 18.3 / 25.3 / 4.3 / 0.0 | `13434.0` (150.6ms) | 9 |
| 3 | **Chaturaj-Greedy** | `0.361 ± 0.056` | `2.17` | `9.10` | 1.3 / 7.7 / 32.7 / 6.3 | `921.6` (155.3ms) | 5 |
| 4 | **Chaturaj-MLP** | `0.056 ± 0.033` | `0.33` | `3.46` | 0.0 / 0.3 / 7.3 / 40.3 | `62.3` (156.7ms) | 0 |

## Head-to-Head Pairwise Score (Row vs Column)

| Engine | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP |
|---|---:|---:|---:|---:|
| **chaturaji-engine** | — | 0.604 | 0.885 | 0.969 |
| **Flutteraji** | 0.396 | — | 0.896 | 1.000 |
| **Chaturaj-Greedy** | 0.115 | 0.104 | — | 0.865 |
| **Chaturaj-MLP** | 0.031 | 0.000 | 0.135 | — |

## Game Index

| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |
|---:|---:|---|---|---|---|---|---|
| 1 | 82 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `19/21/5/1` | `a2a3 a7c6 g7g6 h2f1` |
| 2 | 137 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `16/17/14/26` | `a2a3 a7c6 g7g6 h2f1` |
| 3 | 64 | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `12/0/15/20` | `a2a3 a7c6 g7g6 h2f1` |
| 4 | 104 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `0/24/22/0` | `a2a3 a7c6 g7g6 h2f1` |
| 5 | 304 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `20/20/0/20` | `b1c3 b8c8 g8h6 h2f1` |
| 6 | 65 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `6/1/8/8` | `b1c3 b8c8 g8h6 h2f1` |
| 7 | 205 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `2/21/20/29` | `b1c3 b8c8 g8h6 h2f1` |
| 8 | 62 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `11/6/11/0` | `b1c3 b8c8 g8h6 h2f1` |
| 9 | 130 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `27/6/24/0` | `b1a3 b6c6 f7f6 h2f1` |
| 10 | 74 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `8/23/6/16` | `b1a3 b6c6 f7f6 h2f1` |
| 11 | 124 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `22/1/20/11` | `b1a3 b6c6 f7f6 h2f1` |
| 12 | 151 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `4/25/19/26` | `b1a3 b6c6 f7f6 h2f1` |
| 13 | 120 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `9/9/1/25` | `b1a3 b5c5 f7f6 h2f1` |
| 14 | 159 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `17/7/22/25` | `b1a3 b5c5 f7f6 h2f1` |
| 15 | 91 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `1/30/8/8` | `b1a3 b5c5 f7f6 h2f1` |
| 16 | 189 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `23/18/5/3` | `b1a3 b5c5 f7f6 h2f1` |
| 17 | 107 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `15/1/21/9` | `d2d3 a7c8 g8f6 h2f1` |
| 18 | 168 | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `4/26/8/26` | `d2d3 a7c8 g8f6 h2f1` |
| 19 | 158 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `16/11/17/5` | `d2d3 a7c8 g8f6 h2f1` |
| 20 | 117 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `3/22/0/19` | `d2d3 a7c8 g8f6 h2f1` |
| 21 | 95 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `17/6/8/22` | `a2a3 b8c8 e7e6 g4f4` |
| 22 | 140 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `8/18/34/20` | `a2a3 b8c8 e7e6 g4f4` |
| 23 | 276 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `19/24/20/2` | `a2a3 b8c8 e7e6 g4f4` |
| 24 | 104 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `24/13/12/8` | `a2a3 b8c8 e7e6 g4f4` |
| 25 | 60 | Flutteraji | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | `10/0/9/3` | `d2d3 b8c8 h7h6 h2f3` |
| 26 | 29 | chaturaji-engine | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | `7/0/5/14` | `d2d3 b8c8 h7h6 h2f3` |
| 27 | 400 (cap) | Chaturaj-Greedy | Chaturaj-MLP | Flutteraji | chaturaji-engine | `5/8/21/23` | `d2d3 b8c8 h7h6 h2f3` |
| 28 | 90 | Chaturaj-MLP | Flutteraji | chaturaji-engine | Chaturaj-Greedy | `4/20/30/6` | `d2d3 b8c8 h7h6 h2f3` |
| 29 | 296 | Flutteraji | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | `17/16/0/6` | `b1c3 a7c6 g8h6 h2f3` |
| 30 | 234 | chaturaji-engine | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | `10/0/15/21` | `b1c3 a7c6 g8h6 h2f3` |
| 31 | 103 | Chaturaj-MLP | Chaturaj-Greedy | Flutteraji | chaturaji-engine | `3/9/21/21` | `b1c3 a7c6 g8h6 h2f3` |
| 32 | 214 | Chaturaj-Greedy | Flutteraji | chaturaji-engine | Chaturaj-MLP | `6/32/29/6` | `b1c3 a7c6 g8h6 h2f3` |
| 33 | 182 | Flutteraji | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | `22/9/19/0` | `c2c3 a7c6 e7e6 h2f3` |
| 34 | 126 | Chaturaj-Greedy | chaturaji-engine | Chaturaj-MLP | Flutteraji | `16/22/10/17` | `c2c3 a7c6 e7e6 h2f3` |
| 35 | 135 | chaturaji-engine | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | `23/4/21/4` | `c2c3 a7c6 e7e6 h2f3` |
| 36 | 115 | Chaturaj-MLP | Flutteraji | Chaturaj-Greedy | chaturaji-engine | `0/14/9/21` | `c2c3 a7c6 e7e6 h2f3` |
| 37 | 49 | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | `11/3/0/19` | `b1c3 b6c6 h7h6 g4f4` |
| 38 | 66 | Chaturaj-Greedy | Chaturaj-MLP | chaturaji-engine | Flutteraji | `0/11/14/14` | `b1c3 b6c6 h7h6 g4f4` |
| 39 | 83 | Chaturaj-MLP | chaturaji-engine | Flutteraji | Chaturaj-Greedy | `1/24/10/9` | `b1c3 b6c6 h7h6 g4f4` |
| 40 | 140 | chaturaji-engine | Flutteraji | Chaturaj-Greedy | Chaturaj-MLP | `24/22/3/0` | `b1c3 b6c6 h7h6 g4f4` |
| 41 | 36 | Flutteraji | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | `14/1/11/1` | `b1c3 a7c6 g8f6 h2f1` |
| 42 | 400 (cap) | Chaturaj-MLP | chaturaji-engine | Chaturaj-Greedy | Flutteraji | `8/26/23/20` | `b1c3 a7c6 g8f6 h2f1` |
| 43 | 216 | chaturaji-engine | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | `16/14/23/12` | `b1c3 a7c6 g8f6 h2f1` |
| 44 | 186 | Chaturaj-Greedy | Flutteraji | Chaturaj-MLP | chaturaji-engine | `10/22/2/20` | `b1c3 a7c6 g8f6 h2f1` |
| 45 | 136 | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | `28/3/4/30` | `b1a3 a7c6 e7e6 h2f3` |
| 46 | 116 | Chaturaj-MLP | Chaturaj-Greedy | chaturaji-engine | Flutteraji | `0/8/36/9` | `b1a3 a7c6 e7e6 h2f3` |
| 47 | 50 | Chaturaj-Greedy | chaturaji-engine | Flutteraji | Chaturaj-MLP | `4/18/9/3` | `b1a3 a7c6 e7e6 h2f3` |
| 48 | 36 | chaturaji-engine | Flutteraji | Chaturaj-MLP | Chaturaj-Greedy | `3/12/3/3` | `b1a3 a7c6 e7e6 h2f3` |
