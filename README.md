# Flutteraji

[![Deploy to GitHub Pages](https://github.com/Foobork/flutteraji/actions/workflows/deploy_web.yml/badge.svg)](https://github.com/Foobork/flutteraji/actions/workflows/deploy_web.yml)

Chaturaji analysis tool and engine. Flutteraji combines a Flutter UI for exploring four-player Chaturaji with a C++ search engine and an NNUE value network trained via self-play.

🎮 **[Play Live Web Demo (WASM)](https://foobork.github.io/flutteraji/)** · 🏆 **[Interactive Tournament & Game Viewer](https://foobork.github.io/flutteraji/tournaments/)**

## Features

- **Chaturaji rules**: Full implementation of piece movement, scoring, and check / double-check / triple-check detection (Dart and C++). See [`RULES.md`](RULES.md) for the complete rules specification.
- **Interactive analysis UI**: Play moves, rotate the board by player perspective, undo/reset, and inspect MCTS visit counts (N) and value estimates (Q).
- **Graph-based exploration**: Track positions as a directed graph; export and import analysis graphs.
- **FEN support**: Load and generate Forsyth–Edwards Notation adapted for four-player Chaturaji.
- **C++ engine**: Fast 0x88 board, make/unmake, hand-crafted eval, MCTS, self-play, and head-to-head NNUE matches. Exposed to Dart via FFI (`chaturaji.dll`).
- **NNUE (Dual-Head Policy+Value v4)**: Relative-perspective network serving as both MCTS leaf value evaluator and tactical move-prior PolicyNet (`4×1408 → 256 + 20 dense → 128 → val:64`, with 10 position-conditioned per-move tactical features). Gen 16 (trained on 4.59M positions from cloud self-play) is the current champion loaded by the UI (`nnue/checkpoints/gen16.nnue`), beating Gen 13 by `0.556 ± 0.037` (+39 Elo) across 400 symmetric 1v3 FFA games.
- **WebAssembly**: Compiles to WebAssembly (Wasm-GC) for instant browser-based analysis on GitHub Pages.

## Getting Started

### Prerequisites

- [Flutter SDK](https://docs.flutter.dev/get-started/install)
- For the native engine: CMake and MSVC (Visual Studio 2022) with AVX2 support
- Optional (NNUE training): Python 3 + packages in `nnue/requirements.txt`

### Build the engine

```bat
engine\build.bat
```

Produces `engine/chaturaji.dll` (FFI) and the CLI binary under `engine/build/`. See [`engine/README.md`](engine/README.md) for CLI modes (`validate`, `eval`, `mcts`, `selfplay`, `match`, `probe`, `bench`).

### Run the app

```bash
flutter pub get
flutter run -d windows
```

On Windows desktop the app loads `engine/chaturaji.dll` and, if present, `nnue/checkpoints/gen16.nnue` (falling back to `gen13.nnue` / `gen12.nnue` / `gen11.nnue` / `gen10.nnue` / `gen9.nnue` / `gen8.nnue` / `gen4.nnue`). Without the DLL it falls back to the Dart board/MCTS path.

## Project Structure

| Path | Role |
|------|------|
| `lib/chaturaji` | Dart game logic, board, moves, eval, MCTS |
| `lib/engine` | Dart FFI bindings to the C++ engine |
| `lib/graph` | Analysis graph (vertices, import/export) |
| `lib/gui` | Board widget and controller |
| `engine/` | C++ engine (board, MCTS, NNUE inference, self-play, match) |
| `nnue/` | Training pipeline (features, model, dataset, export, tests) |
| `nnue/checkpoints/` | Exported `.nnue` / `.pt` weights by generation |
| `test/` | Dart unit and perft tests |
| `tool/` | Helper scripts (e.g. perft compare) |

## NNUE at a glance

Self-play generations are trained in `nnue/` and evaluated with `engine` match mode. Recent results:

| Gen | Result vs previous | Notes |
|-----|--------------------|-------|
| 0 | Bootstrap from hand-crafted eval | Baseline distillation |
| 1 | 134–106 vs Gen 0 | First clear gain |
| 2 | 285–195 vs Gen 1 | Large jump after data/bug fixes |
| 3 | 278–202 vs Gen 2 | Hybrid Q + result training |
| 4 | 304–176 vs Gen 3 | Long-standing champion |
| 5 | 236–244 vs Gen 4 | Did not beat Gen 4 |
| 6 | 478–482 vs Gen 4 | Plateaued; opening noise |
| 7 | 446–514 vs Gen 4 | Parallel self-play; offensive parity |
| 8 | 595–365 vs Gen 4 (legacy 2v2) | Tactical Move Ordering & PUCT MCTS (`hidden=32`) |
| 9 | 0.520 ± 0.026 vs Gen 8 (800g 1v3 FFA) | `hidden=64`, 8-shard GH Actions training (1.17M pos), FPU PUCT + Claim-Win + tree reuse |
| 10 | 0.702 ± 0.034 vs Gen 9 (400g 1v3 FFA) | Dual-head factorized PolicyNet v2 (`hidden=64`, 44.7% top-1 policy acc, +149 Elo) |
| 11 | 0.559 ± 0.026 vs Gen 10 (800g 1v3 FFA) | First PolicyNet → PolicyNet bootstrap (1.51M pos, 47.8% top-1 policy acc, +41 Elo) |
| 12 | 0.624 ± 0.035 vs Gen 11 (400g 1v3 FFA) |  NNUE v3 (`hidden=128`, 20 dense + 10 tactical move features, 2.64M pos, 48.7% top-1 policy acc) |
| 13 | 0.555 ± 0.037 vs Gen 12 (400g 1v3 FFA) |  NNUE v3 (`hidden=128`, 2.62M pos, 54.3% top-1 policy acc, +0.74 pts/g) |
| **16** | **0.556 ± 0.037 vs Gen 13 (400g 1v3 FFA)** | **NEW CHAMPION (+39 Elo over Gen 13).** NNUE v4 (`4×1408 → 256 + 20 dense → 128 → val:64`, 4.59M pos, 57.0% top-1 policy acc, +1.25 pts/g) |

Training details, root-cause diagnosis, and future improvement roadmap live in [`.antigravity/nnue_roadmap.md`](.antigravity/nnue_roadmap.md).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
