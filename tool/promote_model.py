"""
tool/promote_model.py
~~~~~~~~~~~~~~~~~~~~~
Automated post-training promotion helper for GitHub Actions (`train_nnue.yml`).

Checks the 1v3 FFA match verdict; when `VERDICT : PROMOTE` is present, updates
all production checkpoint references (excluding `.github/workflows/` so
`GITHUB_TOKEN` can safely push to `main`) and emits structured metadata for
downstream `deploy_web.yml` and `arena.yml` dispatch.
"""

from __future__ import annotations

import argparse
import datetime
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_ffa_result(text: str) -> dict:
    promoted = bool(re.search(r"VERDICT\s*:\s*PROMOTE\b", text))

    # Extract [OVERALL] block
    overall_idx = text.find("[OVERALL]")
    section = text[overall_idx:] if overall_idx >= 0 else text

    m_games = re.search(r"\[OVERALL\]\s*\((\d+)\s+games\)", section)
    games = int(m_games.group(1)) if m_games else 400

    m_score = re.search(r"FFA Pairwise\s*:\s*([0-9.]+)\s*\+-\s*([0-9.]+)", section)
    score = float(m_score.group(1)) if m_score else 0.5
    se2 = float(m_score.group(2)) if m_score else 0.0

    m_raw = re.search(
        r"Avg Raw Pts\s*:\s*Candidate\s+([0-9.]+)\s+vs\s+Baseline\s+([0-9.]+)",
        section,
    )
    cand_raw = float(m_raw.group(1)) if m_raw else 0.0
    base_raw = float(m_raw.group(2)) if m_raw else 0.0

    clamped = min(max(score, 1e-4), 1.0 - 1e-4)
    elo = int(round(-400.0 * math.log10(1.0 / clamped - 1.0)))

    return {
        "promoted": promoted,
        "games": games,
        "score": score,
        "se2": se2,
        "cand_raw": cand_raw,
        "base_raw": base_raw,
        "raw_diff": cand_raw - base_raw,
        "elo": elo,
    }


def parse_train_log(text: str) -> dict:
    m_pos = re.search(r"Dataset\s*:\s*([\d,]+)\s+positions", text)
    n_pos = int(m_pos.group(1).replace(",", "")) if m_pos else 0

    # Grab the last printed epoch's Top1 % (or best across epochs)
    top1_matches = re.findall(r"^\s*\d+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)%", text, re.MULTILINE)
    top1 = float(top1_matches[-1]) if top1_matches else 0.0

    return {
        "n_pos": n_pos,
        "pos_millions": f"{n_pos / 1e6:.2f}M" if n_pos > 0 else "N/A",
        "top1": top1,
    }


def _gen_num(tag: str) -> str:
    m = re.search(r"(\d+)$", tag)
    return m.group(1) if m else tag


def _replace_once(path: Path, old: str, new: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        return False
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n" if "\r\n" not in text else "\r\n")
    return True


def _write_text_preserve_eol(path: Path, new_text: str, orig_text: str) -> None:
    nl = "\r\n" if "\r\n" in orig_text else "\n"
    normalized = new_text.replace("\r\n", "\n")
    with open(path, "w", encoding="utf-8", newline=nl) as f:
        f.write(normalized)


def promote_files(
    repo_root: Path,
    tag: str,
    prev: str,
    hidden: int,
    ffa: dict,
    tr: dict,
    king_buckets: int = 1,
    val_hidden: int = 0,
) -> list[str]:
    changed: list[str] = []
    gen_n = _gen_num(tag)
    prev_n = _gen_num(prev)
    score_str = f"{ffa['score']:.3f} ± {ffa['se2']:.3f}"
    elo_str = f"+{ffa['elo']} Elo" if ffa["elo"] >= 0 else f"{ffa['elo']} Elo"
    raw_diff_str = f"{ffa['raw_diff']:+.2f} pts/g"
    is_v4 = (king_buckets > 1 or val_hidden > 0)
    arch_ver = "NNUE v4" if is_v4 else "NNUE v3"
    arch_desc = (
        f"{king_buckets}×1408 → 256 + 20 dense → {hidden} → val:{val_hidden}"
        if is_v4
        else f"1408 → 256 + 20 dense → {hidden}"
    )

    # 1. pubspec.yaml
    p = repo_root / "pubspec.yaml"
    txt = p.read_text(encoding="utf-8")
    entry = f"    - nnue/checkpoints/{tag}.nnue"
    anchor = f"    - nnue/checkpoints/{prev}.nnue"
    if entry not in txt and anchor in txt:
        _write_text_preserve_eol(p, txt.replace(anchor, f"{entry}\n{anchor}", 1), txt)
        changed.append("pubspec.yaml")

    # 2. lib/engine/engine_loader_io.dart
    p = repo_root / "lib/engine/engine_loader_io.dart"
    txt = p.read_text(encoding="utf-8")
    if f"'{tag}.nnue'" not in txt:
        new_txt = txt
        for indent in ("      ", "        "):
            old_first = f"{indent}p.join(Directory.current.path, 'nnue', 'checkpoints', '{prev}.nnue'),"
            block = "\n".join([
                f"{indent}p.join(Directory.current.path, 'nnue', 'checkpoints', '{tag}.nnue'),",
                f"{indent}p.join(exeDir, 'nnue', 'checkpoints', '{tag}.nnue'),",
                f"{indent}p.join(exeDir, 'checkpoints', '{tag}.nnue'),",
                f"{indent}p.join(exeDir, '{tag}.nnue'),",
                f"{indent}p.join(exeDir, 'data', 'flutter_assets', 'nnue', 'checkpoints', '{tag}.nnue'),",
                old_first,
            ])
            if old_first in new_txt:
                new_txt = new_txt.replace(old_first, block, 1)
        if new_txt != txt:
            _write_text_preserve_eol(p, new_txt, txt)
            changed.append("lib/engine/engine_loader_io.dart")

    # 3. lib/gui/chaturaji_controller.dart
    p = repo_root / "lib/gui/chaturaji_controller.dart"
    txt = p.read_text(encoding="utf-8")
    if f"nnue/checkpoints/{tag}.nnue" not in txt:
        old_line = f"        ('nnue/checkpoints/{prev}.nnue',"
        if old_line in txt:
            insert = (
                f"        ('nnue/checkpoints/{tag}.nnue', 'Gen {gen_n} ({arch_ver})'),\n"
                f"        ('assets/nnue/checkpoints/{tag}.nnue', 'Gen {gen_n} ({arch_ver})'),\n"
                f"{old_line}"
            )
            _write_text_preserve_eol(p, txt.replace(old_line, insert, 1), txt)
            changed.append("lib/gui/chaturaji_controller.dart")

    # 4. tool/package_release.py
    p = repo_root / "tool/package_release.py"
    txt = p.read_text(encoding="utf-8")
    if f"'{tag}.nnue'" not in txt:
        old_tup = f"for ckpt in ('{prev}.nnue',"
        if old_tup in txt:
            _write_text_preserve_eol(
                p,
                txt.replace(old_tup, f"for ckpt in ('{tag}.nnue', '{prev}.nnue',", 1),
                txt,
            )
            changed.append("tool/package_release.py")

    # 5. tool/arena/arena.py
    p = repo_root / "tool/arena/arena.py"
    txt = p.read_text(encoding="utf-8")
    old_arg = f'default=REPO_ROOT / "nnue" / "checkpoints" / "{prev}.nnue"'
    new_arg = f'default=REPO_ROOT / "nnue" / "checkpoints" / "{tag}.nnue"'
    if old_arg in txt:
        _write_text_preserve_eol(p, txt.replace(old_arg, new_arg, 1), txt)
        changed.append("tool/arena/arena.py")

    # 6. tool/arena/flutteraji_worker/main.cpp
    p = repo_root / "tool/arena/flutteraji_worker/main.cpp"
    txt = p.read_text(encoding="utf-8")
    old_cpp = f'"nnue/checkpoints/{prev}.nnue"'
    new_cpp = f'"nnue/checkpoints/{tag}.nnue"'
    if old_cpp in txt:
        _write_text_preserve_eol(p, txt.replace(old_cpp, new_cpp, 1), txt)
        changed.append("tool/arena/flutteraji_worker/main.cpp")

    # 7. README.md
    p = repo_root / "README.md"
    txt = p.read_text(encoding="utf-8")
    new_txt = txt
    # Update NNUE bullet line
    new_txt = re.sub(
        r"^- \*\*NNUE \(Dual-Head Policy\+Value v\d+\)\*\*:.*$",
        (
            f"- **NNUE (Dual-Head Policy+Value {'v4' if is_v4 else 'v3'})**: Relative-perspective network serving as both MCTS leaf value "
            f"evaluator and tactical move-prior PolicyNet (`{arch_desc}`, with 10 position-conditioned "
            f"per-move tactical features). Gen {gen_n} (trained on {tr['pos_millions']} positions from cloud self-play) is "
            f"the current champion loaded by the UI (`nnue/checkpoints/{tag}.nnue`), beating Gen {prev_n} by "
            f"`{score_str}` ({elo_str}) across {ffa['games']} symmetric 1v3 FFA games."
        ),
        new_txt,
        count=1,
        flags=re.MULTILINE,
    )
    # Update Windows fallback line
    old_win = f"if present, `nnue/checkpoints/{prev}.nnue` (falling back to "
    if old_win in new_txt and f"`nnue/checkpoints/{tag}.nnue`" not in new_txt.split("On Windows desktop")[1][:200]:
        new_txt = new_txt.replace(
            old_win,
            f"if present, `nnue/checkpoints/{tag}.nnue` (falling back to `{prev}.nnue` / ",
            1,
        )
    # Unbold previous champion row and append new row
    if f"| **{gen_n}** |" not in new_txt:
        new_txt = re.sub(
            rf"^\| \*\*{re.escape(prev_n)}\*\* \| \*\*([^*]+)\*\* \| \*\*NEW CHAMPION[^|]*\*\*([^|]*)\|$",
            rf"| {prev_n} | \1 | \2|",
            new_txt,
            count=1,
            flags=re.MULTILINE,
        )
        marker = "\nTraining details, root-cause diagnosis"
        new_row = (
            f"| **{gen_n}** | **{score_str} vs Gen {prev_n} ({ffa['games']}g 1v3 FFA)** | "
            f"**NEW CHAMPION ({elo_str} over Gen {prev_n}).** {arch_ver} (`{arch_desc}`, "
            f"{tr['pos_millions']} pos, {tr['top1']:.1f}% top-1 policy acc, {raw_diff_str}) |\n"
        )
        if marker in new_txt:
            new_txt = new_txt.replace(marker, new_row + marker, 1)
    if new_txt != txt:
        _write_text_preserve_eol(p, new_txt, txt)
        changed.append("README.md")

    # 8. .antigravity/nnue_roadmap.md
    p = repo_root / ".antigravity/nnue_roadmap.md"
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        new_txt = re.sub(
            r"^\| Default Production Model \|.*$",
            (
                f"| Default Production Model | ✅ Active | `nnue/checkpoints/{tag}.nnue` | "
                f"**Gen {gen_n} (`{arch_desc}`, {arch_ver})** — `{score_str}` vs Gen {prev_n} "
                f"({ffa['games']}g 1v3 FFA, **{elo_str}**) |"
            ),
            txt,
            count=1,
            flags=re.MULTILINE,
        )
        if f"| **Gen {gen_n}** |" not in new_txt:
            marker = "\n---\n\n## 🔬 Root-Cause Diagnosis"
            row = (
                f"| **Gen {gen_n}** | **{tr['pos_millions']} (`CHT4`, Playout-Cap cloud self-play, "
                f"`{arch_desc}`, {arch_ver})** | **`{score_str}` vs Gen {prev_n} ({ffa['games']}g 1v3 FFA, "
                f"{elo_str})** | **NEW CHAMPION.** {arch_ver} ({tr['top1']:.1f}% top-1 policy acc, "
                f"{raw_diff_str})! 🏆 |\n"
            )
            if marker in new_txt:
                new_txt = new_txt.replace(marker, row + marker, 1)
        if new_txt != txt:
            _write_text_preserve_eol(p, new_txt, txt)
            changed.append(".antigravity/nnue_roadmap.md")

    return changed


def write_outputs(out_env: Path | None, kv: dict[str, str]) -> None:
    if out_env is None:
        return
    with open(out_env, "a", encoding="utf-8") as f:
        for k, v in kv.items():
            # Single-line safe format for GITHUB_OUTPUT
            safe_v = str(v).replace("\n", " ").strip()
            f.write(f"{k}={safe_v}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-promote NNUE checkpoint if 1v3 FFA verdict is PROMOTE")
    ap.add_argument("--tag", required=True, help="New model tag (e.g. gen13)")
    ap.add_argument("--prev", required=True, help="Previous teacher tag (e.g. gen12)")
    ap.add_argument("--ffa", type=Path, required=True, help="Path to ffa_result_<tag>.txt")
    ap.add_argument("--train-log", type=Path, default=None, help="Path to training log txt")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--king-buckets", type=int, default=1)
    ap.add_argument("--val-hidden", type=int, default=0)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--out-env", type=Path, default=None, help="Write key=value outputs (e.g. $GITHUB_OUTPUT)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ffa = parse_ffa_result(args.ffa.read_text(encoding="utf-8"))
    tr = parse_train_log(args.train_log.read_text(encoding="utf-8")) if (args.train_log and args.train_log.exists()) else {"n_pos": 0, "pos_millions": "N/A", "top1": 0.0}

    gen_n = _gen_num(args.tag)
    prev_n = _gen_num(args.prev)
    elo_str = f"+{ffa['elo']} Elo" if ffa["elo"] >= 0 else f"{ffa['elo']} Elo"
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    is_v4 = (args.king_buckets > 1 or args.val_hidden > 0)
    ver_tag = "v4" if is_v4 else "v3"
    tournament_id = f"{today}_4way_150ms_{args.tag}_{ver_tag}"
    arena_title = f"4-Way Chaturaji Engine Championship (Gen {gen_n} NNUE {ver_tag})"
    arch_str = (
        f"{args.king_buckets}x1408->256+20->{args.hidden}->val:{args.val_hidden}"
        if is_v4
        else f"1408->256+20->{args.hidden}"
    )
    arena_note = (
        f"FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, "
        f"and Gen {gen_n} Dual-Head NNUE {ver_tag} ({arch_str} value + tactical 10-feature PolicyNet, "
        f"{tr['top1']:.1f}% top-1 policy accuracy, {elo_str} over Gen {prev_n})."
    )

    print(f"FFA Verdict : {'PROMOTE' if ffa['promoted'] else 'DO NOT PROMOTE'}")
    print(f"FFA Score   : {ffa['score']:.3f} +- {ffa['se2']:.3f} ({elo_str}, {ffa['raw_diff']:+.2f} raw pts/g over {ffa['games']}g)")
    print(f"Training    : {tr['pos_millions']} positions, {tr['top1']:.1f}% top-1 policy acc")

    outputs = {
        "promoted": "true" if ffa["promoted"] else "false",
        "ffa_score": f"{ffa['score']:.3f} +- {ffa['se2']:.3f}",
        "elo_str": elo_str,
        "top1_acc": f"{tr['top1']:.1f}%",
        "pos_millions": tr["pos_millions"],
        "tournament_id": tournament_id,
        "arena_title": arena_title,
        "arena_note": arena_note,
    }

    if not ffa["promoted"]:
        print("Candidate did not earn PROMOTE verdict; leaving repository files untouched.")
        write_outputs(args.out_env, outputs)
        return

    nnue_file = args.repo_root / "nnue" / "checkpoints" / f"{args.tag}.nnue"
    if not args.dry_run and (not nnue_file.exists() or nnue_file.stat().st_size < 100_000):
        raise SystemExit(f"Missing or corrupt exported NNUE file: {nnue_file}")

    if args.dry_run:
        print("[dry-run] Would promote files and emit:", outputs)
    else:
        changed = promote_files(
            args.repo_root, args.tag, args.prev, args.hidden, ffa, tr,
            king_buckets=args.king_buckets, val_hidden=args.val_hidden,
        )
        print(f"Updated {len(changed)} files: {', '.join(changed)}")

    write_outputs(args.out_env, outputs)


if __name__ == "__main__":
    main()
