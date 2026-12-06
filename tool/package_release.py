import os
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION = "v2.1.0"
DIST_DIR = REPO_ROOT / 'dist' / f'flutteraji-windows-x64-{VERSION}'
ZIP_PATH = REPO_ROOT / 'dist' / f'flutteraji-windows-x64-{VERSION}.zip'

if DIST_DIR.exists():
    shutil.rmtree(DIST_DIR)
DIST_DIR.mkdir(parents=True, exist_ok=True)

# 1. Copy Flutter release build
release_dir = REPO_ROOT / 'build' / 'windows' / 'x64' / 'runner' / 'Release'
for item in release_dir.iterdir():
    if item.is_dir():
        shutil.copytree(item, DIST_DIR / item.name)
    else:
        shutil.copy2(item, DIST_DIR / item.name)

# 2. Copy Engine DLL and CLI executable
engine_release_dir = REPO_ROOT / 'engine' / 'build' / 'Release'
if (engine_release_dir / 'chaturaji.dll').exists():
    shutil.copy2(engine_release_dir / 'chaturaji.dll', DIST_DIR / 'chaturaji.dll')
    shutil.copy2(engine_release_dir / 'chaturaji.exe', DIST_DIR / 'chaturaji.exe')
else:
    shutil.copy2(REPO_ROOT / 'engine' / 'chaturaji.dll', DIST_DIR / 'chaturaji.dll')
    shutil.copy2(REPO_ROOT / 'engine' / 'chaturaji.exe', DIST_DIR / 'chaturaji.exe')

# 3. Copy NNUE model checkpoints
nnue_dest = DIST_DIR / 'nnue' / 'checkpoints'
nnue_dest.mkdir(parents=True, exist_ok=True)
for ckpt in ('gen16.nnue', 'gen13.nnue', 'gen12.nnue', 'gen11.nnue'):
    src = REPO_ROOT / 'nnue' / 'checkpoints' / ckpt
    if src.exists():
        shutil.copy2(src, nnue_dest / ckpt)

# 4. Copy LICENSE and add README.txt
shutil.copy2(REPO_ROOT / 'LICENSE', DIST_DIR / 'LICENSE')

readme_content = f"""Flutteraji - Chaturaji Analysis Tool & Engine ({VERSION})
=====================================================

Quick Start:
1. Double-click `flutteraji.exe` to launch the graphical analysis board.
2. The app automatically loads the native C++ AVX2 engine (`chaturaji.dll`)
   and the Gen 16 NNUE v4 neural network champion (`nnue/checkpoints/gen16.nnue`).

What's New in {VERSION}:
- 🏆 Generation 16 NNUE v4 Champion (#1 in 96-game 4-Way Championship: 0.835 +- 0.049 FFA, 65.6% H2H vs chaturaji-engine, +77 Elo over Gen 12)
- 🧠 Dual-Head Policy+Value NNUE v4 (4x1408 king-bucketed -> 256+20 dense -> 128 -> val:64 with 10 tactical per-move PolicyNet features, 57.0% top-1 policy accuracy)
- ⚡ Tuned FPU-PUCT MCTS (C=5.0, FPU=2.2), cross-move subtree reuse, and 2-player Claim-Win filter
- 🎯 Full Chaturaji rules parity: 50-move rule, repetition reset on double/triple check, check bonuses, threefold repetition +2 survivor bonus, dead-king splits
- 🌐 Interactive Tournament & Game Viewer on GitHub Pages: https://foobork.github.io/flutteraji/tournaments/

CLI Engine Usage:
  Open a terminal in this folder and run:
  - `chaturaji.exe validate`                                  (run perft & rules test suite)
  - `chaturaji.exe mcts`                                      (run MCTS search on start position)
  - `chaturaji.exe probe --nnue nnue\\checkpoints\\gen16.nnue`  (evaluate value + PolicyNet v4 priors)
  - `chaturaji.exe bench --nnue nnue\\checkpoints\\gen16.nnue`  (benchmark NNUE eval speed)
  - `chaturaji.exe ffa --candidate nnue\\checkpoints\\gen16.nnue --baseline nnue\\checkpoints\\gen13.nnue --symmetric`

GitHub Repository:
  https://github.com/Foobork/flutteraji
"""

(DIST_DIR / 'README.txt').write_text(readme_content, encoding='utf-8')

# 5. Create zip archive
if ZIP_PATH.exists():
    ZIP_PATH.unlink()

print(f"Creating zip package at: {ZIP_PATH}")
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(DIST_DIR):
        for file in files:
            file_path = Path(root) / file
            arcname = file_path.relative_to(DIST_DIR)
            zipf.write(file_path, arcname)

size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
print(f"Successfully packaged {ZIP_PATH.name} ({size_mb:.2f} MB)")
