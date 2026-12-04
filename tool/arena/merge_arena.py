"""Merge parallel arena shard JSONs into publishable tournament artifacts.

Produces in --out-dir:
  - tournament.json        (full results + per-ply transcripts)
  - tournament.pgn4        (human-readable 4-player Chaturaji PGN4)
  - tournament_graph.txt   (native Flutteraji analysis graph)
  - README.md              (GitHub-ready standings, H2H, engine memo & game index)

Optionally updates tournaments/manifest.json for the GitHub Pages viewer.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from arena import placements


def format_pgn4_game(g: dict, event_name: str, time_ms: int, date_str: str) -> str:
    seats = g["seats"]
    pts = g["points"]
    rp = g["rank_points"]
    lines = [
        f'[Event "{event_name}"]',
        f'[Site "Flutteraji 4-Way FFA Arena"]',
        f'[Date "{date_str}"]',
        f'[Round "{g["game"]}"]',
        f'[Variant "Chaturaji"]',
        f'[RuleVariants "FFA"]',
        f'[Red "{seats[0]}"]',
        f'[Blue "{seats[1]}"]',
        f'[Yellow "{seats[2]}"]',
        f'[Green "{seats[3]}"]',
        f'[RedPoints "{pts[0]}"]',
        f'[BluePoints "{pts[1]}"]',
        f'[YellowPoints "{pts[2]}"]',
        f'[GreenPoints "{pts[3]}"]',
        f'[RankPoints "{rp[0]:.1f}/{rp[1]:.1f}/{rp[2]:.1f}/{rp[3]:.1f}"]',
        f'[TimeControl "{time_ms / 1000.0:.2f}s/move"]',
        f'[OpeningPlies "{len(g["opening"])}"]',
        f'[StartFen4 "{g["start_fen"]}"]',
        f'[FinalFen4 "{g["final_fen"]}"]',
        f'[Termination "{"ply-cap" if g["capped"] else "normal"}"]',
        f'[Result "R:{pts[0]} B:{pts[1]} Y:{pts[2]} G:{pts[3]}"]',
        "",
    ]

    round_num = 1
    expected_turn = 0
    current_row: list[str] = []
    move_lines: list[str] = []

    for rec in g["transcript"]:
        t = rec["turn_idx"]
        while expected_turn != t:
            current_row.append("-")
            expected_turn += 1
            if expected_turn == 4:
                move_lines.append(f"{round_num}. " + " .. ".join(current_row))
                current_row = []
                expected_turn = 0
                round_num += 1
        tok = "R" if rec["uci"] == "resign" else rec["san"]
        if rec.get("is_opening"):
            tok += " {book}"
        current_row.append(tok)
        expected_turn += 1
        if expected_turn == 4:
            move_lines.append(f"{round_num}. " + " .. ".join(current_row))
            current_row = []
            expected_turn = 0
            round_num += 1

    if current_row:
        move_lines.append(f"{round_num}. " + " .. ".join(current_row))

    lines.extend(move_lines)
    lines.append(
        f'{{Final points: R={pts[0]}, B={pts[1]}, Y={pts[2]}, G={pts[3]}; '
        f'RankPts: {rp[0]:.1f}/{rp[1]:.1f}/{rp[2]:.1f}/{rp[3]:.1f}}}'
    )
    lines.append("")
    return "\n".join(lines)


def write_flutteraji_graph(graph_nodes: dict[str, dict], out_path: Path) -> None:
    buf: list[str] = []
    for fen, data in graph_nodes.items():
        q = data["Q"]
        n = data["N"]
        buf.append(f"N {fen} {q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f}/{q[3]:.4f} {n}")
        for san, cnt in data["edges"].items():
            buf.append(f"E {san} {cnt}")
    out_path.write_text("\n".join(buf) + "\n", encoding="utf-8")


def build_engine_meta(flutteraji_note: str, rust_sha: str, chaturaj_sha: str) -> dict:
    return {
        "Flutteraji": {
            "repo": "https://github.com/Foobork/flutteraji",
            "repoLabel": "Foobork/flutteraji",
            "lang": "C++ (AVX2) / Flutter",
            "summary": flutteraji_note,
        },
        "chaturaji-engine": {
            "repo": "https://github.com/manfredmirsch/chaturaji-engine",
            "repoLabel": "manfredmirsch/chaturaji-engine",
            "lang": "Rust (release + LTO)",
            "summary": (
                f"FPU-PUCT MCTS with subtree reuse, an embedded learned PolicyNet, "
                f"and a 7.2M-step self-play NNUE (nnue-state release weights, commit {rust_sha})."
            ),
        },
        "Chaturaj-Greedy": {
            "repo": "https://github.com/ArnoUUU/Chaturaj",
            "repoLabel": "ArnoUUU/Chaturaj",
            "lang": "Python",
            "summary": (
                f"Paranoid alpha-beta search with a hand-crafted material and threat "
                f"evaluation heuristic from the Chaturaj project (commit {chaturaj_sha})."
            ),
        },
        "Chaturaj-MLP": {
            "repo": "https://github.com/ArnoUUU/Chaturaj",
            "repoLabel": "ArnoUUU/Chaturaj",
            "lang": "Python / PyTorch",
            "summary": (
                f"AlphaZero-style PUCT MCTS paired with Chaturaj's 3M-parameter PyTorch MLP "
                f"(BEST_taran0915_model.pt), running single-threaded on CPU (commit {chaturaj_sha})."
            ),
        },
    }


def format_readme(
    event_name: str,
    tournament_id: str,
    date_str: str,
    time_ms: int,
    seed: int,
    ranked: list[str],
    summary: dict,
    h2h: dict,
    game_logs: list[dict],
    engines_meta: dict,
) -> str:
    n_games = len(game_logs)
    rounds = max(1, n_games // 24)
    lines = [
        f"# {event_name}",
        "",
        f"- **Date:** {date_str}",
        f"- **Format:** {n_games}-game balanced 4-player Free-For-All (6 cyclic neighbor orders × 4 seat rotations × {rounds} round(s))",
        f"- **Time Control:** `{time_ms} ms/move` (single-threaded CPU on identical GitHub Actions runners, 4-ply paired clean openings, `seed={seed}`)",
        "- **Rules Referee:** Flutteraji C++ rules engine (6/4/2/0 rank points, double/triple check bonuses, threefold repetition +2 survivor bonus, standing dead-king splits)",
        f"- **Interactive Replay:** [Watch all {n_games} games in the browser (GitHub Pages)](https://foobork.github.io/flutteraji/tournaments/#t={tournament_id}&g=1&p=0)",
        "- **Full Game Scores:**",
        f"  - [`tournament.pgn4`](tournament.pgn4) — all {n_games} games in human-readable 4-player Chaturaji PGN4 format",
        "  - [`tournament.json`](tournament.json) — complete per-ply JSON (moves, running scores, sims/nodes, wall-clock ms, FENs)",
        "  - [`tournament_graph.txt`](tournament_graph.txt) — native analysis graph importable directly into [Flutteraji (WebAssembly or Desktop)](https://foobork.github.io/flutteraji/)",
        "",
        "## Competing Engines",
        "",
        "| Engine | Project | Language | Architecture & Configuration |",
        "|---|---|---|---|",
    ]
    for name in ranked:
        info = engines_meta.get(name, {})
        proj = f"[{info.get('repoLabel', name)}]({info.get('repo', '#')})"
        lines.append(f"| **{name}** | {proj} | {info.get('lang', '')} | {info.get('summary', '')} |")

    lines.extend([
        "",
        "## Standings",
        "",
        "| Rank | Engine | FFA Pairwise | Rank Pts / 6 | Avg Raw Pts | 1st / 2nd / 3rd / 4th | Avg Sims/Nodes per Move | Resigns |",
        "|---:|---|---:|---:|---:|---|---:|---:|",
    ])
    for rank_idx, n in enumerate(ranked, 1):
        s = summary[n]
        p_str = " / ".join(f"{x:.1f}" for x in s["placements"])
        lines.append(
            f"| {rank_idx} | **{n}** | `{s['ffa_pairwise']:.3f} ± {s['ffa_2se']:.3f}` | "
            f"`{s['rank_points_mean']:.2f}` | `{s['raw_points_mean']:.2f}` | "
            f"{p_str} | `{s['avg_units_per_move']:.1f}` ({s['avg_ms_per_move']:.1f}ms) | {s['resigns']} |"
        )

    lines.extend([
        "",
        "## Head-to-Head Pairwise Score (Row vs Column)",
        "",
        "| Engine | " + " | ".join(ranked) + " |",
        "|---|" + "|".join("---:" for _ in ranked) + "|",
    ])
    for a in ranked:
        cells = []
        for b in ranked:
            if a == b:
                cells.append("—")
            else:
                v = h2h[a][b]
                cells.append(f"{(v if v is not None else 0.0):.3f}")
        lines.append(f"| **{a}** | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Game Index",
        "",
        "| # | Plies | Red | Blue | Yellow | Green | Scores (R/B/Y/G) | Opening |",
        "|---:|---:|---|---|---|---|---|---|",
    ])
    for g in game_logs:
        s = g["seats"]
        p = g["points"]
        cap = " (cap)" if g["capped"] else ""
        op = " ".join(g["opening"])
        lines.append(
            f"| {g['game']} | {g['plies']}{cap} | {s[0]} | {s[1]} | {s[2]} | {s[3]} | "
            f"`{p[0]}/{p[1]}/{p[2]}/{p[3]}` | `{op}` |"
        )
    lines.append("")
    return "\n".join(lines)


def merge_shards(
    shard_paths: list[Path],
    out_dir: Path,
    event_override: str | None = None,
    tournament_id: str | None = None,
    manifest_path: Path | None = None,
    title: str | None = None,
    flutteraji_note: str = "FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Dual-Head NNUE v2.",
    rust_sha: str = "main",
    chaturaj_sha: str = "main",
    summary_md_out: Path | None = None,
) -> dict:
    shards = [json.loads(p.read_text(encoding="utf-8")) for p in shard_paths]
    if not shards:
        raise ValueError("No shard files provided")

    cfg = dict(shards[0]["config"])
    event_name = event_override or cfg.get("event", "4-Way Chaturaji Engine Championship")
    names: list[str] = shards[0]["names"]
    date_dot = time.strftime("%Y.%m.%d")
    date_iso = time.strftime("%Y-%m-%d")
    tid = tournament_id or out_dir.name

    all_games: list[dict] = []
    move_stats = {n: {"moves": 0, "units_sum": 0, "ms_sum": 0.0, "resigns": 0} for n in names}
    merged_graph: dict[str, dict] = {}

    for sh in shards:
        all_games.extend(sh["games"])
        for n in names:
            ms = sh["move_stats"][n]
            move_stats[n]["moves"] += ms["moves"]
            move_stats[n]["units_sum"] += ms["units_sum"]
            move_stats[n]["ms_sum"] += ms["ms_sum"]
            move_stats[n]["resigns"] += ms["resigns"]
        for fen, node in sh.get("graph_nodes", {}).items():
            dst = merged_graph.get(fen)
            if dst is None:
                merged_graph[fen] = {
                    "N": node["N"],
                    "Q": list(node["Q"]),
                    "edges": dict(node["edges"]),
                }
            else:
                dst["N"] += node["N"]
                for c in range(4):
                    dst["Q"][c] += node["Q"][c]
                for san, cnt in node["edges"].items():
                    dst["edges"][san] = dst["edges"].get(san, 0) + cnt

    all_games.sort(key=lambda g: g["game"])

    # Aggregate standings & H2H from all merged games
    per_eng = {n: {"pw": [], "rp": [], "raw_pts": [], "places": [0.0, 0.0, 0.0, 0.0]} for n in names}
    h2h_raw = {a: {b: [0.0, 0] for b in names} for a in names}

    for g in all_games:
        seats = g["seats"]
        pts = g["points"]
        pw = g["pairwise"]
        rp = g["rank_points"]
        pl = placements(pts)
        for s_idx, name in enumerate(seats):
            st = per_eng[name]
            st["pw"].append(pw[s_idx])
            st["rp"].append(rp[s_idx])
            st["raw_pts"].append(pts[s_idx])
            for p in range(4):
                st["places"][p] += pl[s_idx][p]
            for o_idx, other in enumerate(seats):
                if s_idx == o_idx:
                    continue
                sc = 1.0 if pts[s_idx] > pts[o_idx] else (0.5 if pts[s_idx] == pts[o_idx] else 0.0)
                h2h_raw[name][other][0] += sc
                h2h_raw[name][other][1] += 1

    ranked = sorted(names, key=lambda n: sum(per_eng[n]["pw"]) / max(1, len(per_eng[n]["pw"])), reverse=True)
    summary: dict[str, dict] = {}
    print(f"\n=== MERGED STANDINGS ({len(all_games)} games across {len(shards)} shard(s)) ===")
    for n in ranked:
        st = per_eng[n]
        ms = move_stats[n]
        g_cnt = len(st["pw"])
        pw_mean = sum(st["pw"]) / g_cnt
        pw_var = sum((x - pw_mean) ** 2 for x in st["pw"]) / max(1, g_cnt - 1) if g_cnt > 1 else 0.0
        pw_2se = 2.0 * math.sqrt(pw_var / g_cnt) if g_cnt > 1 else 0.0
        rp_mean = sum(st["rp"]) / g_cnt
        pts_mean = sum(st["raw_pts"]) / g_cnt
        avg_units = ms["units_sum"] / max(1, ms["moves"])
        avg_ms = ms["ms_sum"] / max(1, ms["moves"])
        p_str = "/".join(f"{x:.1f}" for x in st["places"])
        print(
            f"  {n:18s} | FFA: {pw_mean:.3f} ± {pw_2se:.3f} | RankPts: {rp_mean:.2f}/6 | "
            f"RawPts: {pts_mean:5.2f} | 1st/2nd/3rd/4th: {p_str} | "
            f"Units/mv: {avg_units:7.1f} ({avg_ms:5.1f}ms) | Resigns: {ms['resigns']}"
        )
        summary[n] = {
            "games": g_cnt,
            "ffa_pairwise": pw_mean,
            "ffa_2se": pw_2se,
            "rank_points_mean": rp_mean,
            "raw_points_mean": pts_mean,
            "placements": st["places"],
            "moves": ms["moves"],
            "avg_units_per_move": avg_units,
            "avg_ms_per_move": avg_ms,
            "resigns": ms["resigns"],
        }

    h2h = {
        a: {b: (h2h_raw[a][b][0] / h2h_raw[a][b][1] if h2h_raw[a][b][1] else None) for b in names}
        for a in names
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "tournament.json"
    pgn4_path = out_dir / "tournament.pgn4"
    graph_path = out_dir / "tournament_graph.txt"
    readme_path = out_dir / "README.md"

    json_path.write_text(
        json.dumps(
            {
                "config": cfg | {"games": len(all_games), "event": event_name},
                "summary": summary,
                "h2h": h2h,
                "games": all_games,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pgn4_path.write_text(
        "\n".join(format_pgn4_game(g, event_name, cfg["time_ms"], date_dot) for g in all_games),
        encoding="utf-8",
    )
    write_flutteraji_graph(merged_graph, graph_path)

    engines_meta = build_engine_meta(flutteraji_note, rust_sha, chaturaj_sha)
    readme_text = format_readme(
        event_name, tid, date_dot, cfg["time_ms"], cfg["seed"],
        ranked, summary, h2h, all_games, engines_meta,
    )
    readme_path.write_text(readme_text, encoding="utf-8")
    if summary_md_out is not None:
        summary_md_out.write_text(readme_text, encoding="utf-8")

    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fl = summary.get("Flutteraji", {})
        ru = summary.get("chaturaji-engine", {})
        entry = {
            "id": tid,
            "title": title or event_name,
            "date": date_iso,
            "subtitle": (
                f"{len(all_games)} games · {cfg['time_ms']} ms/move · "
                f"Flutteraji ({fl.get('ffa_pairwise', 0):.3f}) vs chaturaji-engine ({ru.get('ffa_pairwise', 0):.3f}) vs Chaturaj"
            ),
            "json": f"{tid}/tournament.json",
            "pgn4": f"{tid}/tournament.pgn4",
            "graph": f"{tid}/tournament_graph.txt",
            "readme": f"{tid}/README.md",
            "notes": (
                f"{len(all_games)} balanced clean-opening games (seed={cfg['seed']}, {cfg['time_ms']} ms/move "
                f"single-threaded on identical GitHub Actions ubuntu-latest runners). "
                f"Winner: {ranked[0]} ({summary[ranked[0]]['ffa_pairwise']:.3f} ± {summary[ranked[0]]['ffa_2se']:.3f} FFA)."
            ),
            "engines": engines_meta,
        }
        existing = [t for t in manifest.get("tournaments", []) if t.get("id") != tid]
        manifest["tournaments"] = [entry, *existing]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Updated manifest: {manifest_path}")

    print(f"Wrote tournament bundle to {out_dir}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge parallel arena shard JSON files")
    ap.add_argument("--shards", nargs="+", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--event", type=str, default=None)
    ap.add_argument("--tournament-id", type=str, default=None)
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--flutteraji-note", type=str, default="FPU-PUCT MCTS (C=5.0, FPU=2.2) with cross-move subtree reuse, 2-player Claim-Win filter, and Dual-Head NNUE v2.")
    ap.add_argument("--rust-sha", type=str, default="main")
    ap.add_argument("--chaturaj-sha", type=str, default="main")
    ap.add_argument("--summary-md-out", type=Path, default=None)
    args = ap.parse_args()

    merge_shards(
        shard_paths=args.shards,
        out_dir=args.out_dir,
        event_override=args.event,
        tournament_id=args.tournament_id,
        manifest_path=args.manifest,
        title=args.title,
        flutteraji_note=args.flutteraji_note,
        rust_sha=args.rust_sha,
        chaturaj_sha=args.chaturaj_sha,
        summary_md_out=args.summary_md_out,
    )


if __name__ == "__main__":
    main()
