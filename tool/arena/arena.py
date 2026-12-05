"""4-Way Chaturaji Engine Strength Arena (Cross-Platform + Shardable).

Pits all three projects head-to-head in a balanced 4-player Free-For-All (FFA)
tournament at equal wall-clock time per move:
  1. Flutteraji       (C++ AVX2 FPU-PUCT MCTS + Dual-Head NNUE v2)
  2. chaturaji-engine (Rust MCTS + PolicyNet + 7.2M-step NNUE)
  3. Chaturaj-Greedy  (Python Paranoid Alpha-Beta + hand-crafted threat eval)
  4. Chaturaj-MLP     (Python AlphaZero PUCT MCTS + BEST_taran0915 3M-param MLP)

Uses Flutteraji's C++ shared library (chaturaji.dll / libchaturaji.so) as the
authoritative rules referee. Supports parallel sharding via --shard-idx /
--num-shards (merged with tool/arena/merge_arena.py).
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parent
REPO_ROOT = ARENA_DIR.parents[1]
COLORS = ("R", "B", "Y", "G")
START_KING_SQUARES = {"d1", "a5", "e8", "h4"}


def _default_referee_lib() -> Path:
    if os.name == "nt":
        return REPO_ROOT / "engine" / "chaturaji.dll"
    for cand in (
        REPO_ROOT / "engine" / "build" / "libchaturaji.so",
        REPO_ROOT / "engine" / "build" / "libchaturaji.dylib",
        REPO_ROOT / "engine" / "libchaturaji.so",
    ):
        if cand.exists():
            return cand
    return REPO_ROOT / "engine" / "build" / "libchaturaji.so"


def _default_flutteraji_exe() -> Path:
    if os.name == "nt":
        return ARENA_DIR / "flutteraji_worker" / "build" / "Release" / "flutteraji_worker.exe"
    return ARENA_DIR / "flutteraji_worker" / "build" / "flutteraji_worker"


def _default_rust_exe() -> Path:
    name = "chaturaji_engine_worker.exe" if os.name == "nt" else "chaturaji_engine_worker"
    return ARENA_DIR / "chaturaji_engine_worker" / "target" / "release" / name


class Referee:
    """Authoritative rules referee backed by Flutteraji's C++ shared library."""

    def __init__(self, lib_path: Path) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.engine_create.restype = ctypes.c_void_p
        self.lib.engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.engine_get_fen.argtypes = [ctypes.c_void_p]
        self.lib.engine_get_fen.restype = ctypes.c_char_p
        self.lib.engine_is_game_over.argtypes = [ctypes.c_void_p]
        self.lib.engine_is_game_over.restype = ctypes.c_int
        self.lib.engine_apply_move.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.engine_apply_move.restype = ctypes.c_int
        self.lib.engine_get_turn.argtypes = [ctypes.c_void_p]
        self.lib.engine_get_turn.restype = ctypes.c_int
        self.lib.engine_get_points.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.engine_get_points.restype = ctypes.c_int
        self.handle = None

    def reset(self) -> None:
        if self.handle is not None:
            self.lib.engine_destroy(self.handle)
        self.handle = self.lib.engine_create()

    def close(self) -> None:
        if self.handle is not None:
            self.lib.engine_destroy(self.handle)
            self.handle = None

    def is_game_over(self) -> bool:
        return bool(self.lib.engine_is_game_over(self.handle))

    def turn(self) -> int:
        return int(self.lib.engine_get_turn(self.handle))

    def fen(self) -> str:
        return self.lib.engine_get_fen(self.handle).decode("ascii")

    def points(self) -> list[int]:
        return [int(self.lib.engine_get_points(self.handle, c)) for c in range(4)]

    def apply(self, uci: str) -> bool:
        return bool(self.lib.engine_apply_move(self.handle, uci.encode("ascii")))

    def finalize_if_capped(self) -> list[int]:
        """If the game hit the ply cap with >=2 active players, apply RULES.md §5 draw bonus."""
        pts = self.points()
        if self.is_game_over():
            return pts
        pos_str = self.fen().split()[0]
        live_colors: set[int] = set()
        standing_dead_kings = 0
        cmap = {"r": 0, "b": 1, "y": 2, "g": 3}
        i = 0
        while i < len(pos_str):
            ch = pos_str[i]
            if ch == "/" or ch.isdigit():
                i += 1
                continue
            dead = False
            if ch == "*":
                dead = True
                i += 1
                ch = pos_str[i]
            c = cmap[ch]
            pt = pos_str[i + 1]
            if pt == "K":
                if dead:
                    standing_dead_kings += 1
                else:
                    live_colors.add(c)
            i += 2
        if len(live_colors) >= 2:
            bonus = 2 + (standing_dead_kings * 3) // len(live_colors)
            for c in live_colors:
                pts[c] += bonus
        return pts


class SubprocessEngine:
    def __init__(self, name: str, cmd: list[str]) -> None:
        self.name = name
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _send(self, line: str) -> str:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"{self.name} exited unexpectedly. stderr:\n{err}")
        return resp.strip()

    def new_game(self, seed: int) -> None:
        resp = self._send(f"NEW {seed}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"{self.name} NEW failed: {resp}")

    def apply_move(self, uci: str) -> None:
        resp = self._send(f"MOVE {uci}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"{self.name} MOVE {uci} failed: {resp}")

    def choose_move(self, time_ms: int) -> tuple[str, int, float]:
        t0 = time.perf_counter()
        resp = self._send(f"GO {time_ms}")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        parts = resp.split()
        if len(parts) < 2 or parts[0] != "BEST":
            raise RuntimeError(f"{self.name} GO failed: {resp}")
        uci = parts[1]
        units = int(parts[2]) if len(parts) >= 3 else 0
        return uci, units, wall_ms

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def pairwise_scores(points: list[int]) -> list[float]:
    out = [0.0] * 4
    for i in range(4):
        s = 0.0
        for j in range(4):
            if i == j:
                continue
            if points[i] > points[j]:
                s += 1.0
            elif points[i] == points[j]:
                s += 0.5
        out[i] = s / 3.0
    return out


def rank_points_6420(points: list[int]) -> list[float]:
    place_pts = [6.0, 4.0, 2.0, 0.0]
    order = sorted(range(4), key=lambda i: points[i], reverse=True)
    res = [0.0] * 4
    i = 0
    while i < 4:
        j = i
        while j < 4 and points[order[j]] == points[order[i]]:
            j += 1
        avg = sum(place_pts[i:j]) / (j - i)
        for k in range(i, j):
            res[order[k]] = avg
        i = j
    return res


def placements(points: list[int]) -> list[list[float]]:
    order = sorted(range(4), key=lambda i: points[i], reverse=True)
    mat = [[0.0] * 4 for _ in range(4)]
    i = 0
    while i < 4:
        j = i
        while j < 4 and points[order[j]] == points[order[i]]:
            j += 1
        frac = 1.0 / (j - i)
        for k in range(i, j):
            for p in range(i, j):
                mat[order[k]][p] += frac
        i = j
    return mat


def uci_to_san(uci: str) -> str:
    if uci == "resign":
        return "resign"
    return f"{uci[:2]}-{uci[2:]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Way Chaturaji Engine Arena")
    ap.add_argument("--time-ms", type=int, default=150)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--event", type=str, default="4-Way Chaturaji Engine Championship (150ms/move)")
    ap.add_argument("--raw-openings", action="store_true")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-only", action="store_true", help="Write shard JSON only (merge later via merge_arena.py)")
    ap.add_argument("--flutteraji-lib", type=Path, default=_default_referee_lib())
    ap.add_argument("--flutteraji-exe", type=Path, default=_default_flutteraji_exe())
    ap.add_argument("--flutteraji-nnue", type=Path, default=REPO_ROOT / "nnue" / "checkpoints" / "gen16.nnue")
    ap.add_argument("--rust-exe", type=Path, default=_default_rust_exe())
    ap.add_argument("--rust-weights", type=Path, default=ARENA_DIR / "external" / "weights.json")
    ap.add_argument("--chaturaj-dir", type=Path, default=ARENA_DIR / "external" / "Chaturaj")
    ap.add_argument("--chaturaj-mlp", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ARENA_DIR / "results.json")
    args = ap.parse_args()

    chaturaj_dir = args.chaturaj_dir.resolve()
    sys.path.insert(0, str(chaturaj_dir))
    mlp_path = args.chaturaj_mlp or (chaturaj_dir / "models" / "opponent_pool" / "BEST_taran0915_model.pt")

    import torch
    from chaturaji.game import apply_action
    from chaturaji.moves import RESIGN, legal_moves
    from chaturaji.state import ChaturajiState, board_key
    from bot import greedy as chaturaj_greedy
    from bot.mcts import MCTS as ChaturajMCTS, Node as ChaturajNode
    from bot.registry import evaluator as chaturaj_evaluator, load_model as chaturaj_load_model

    torch.set_num_threads(args.threads)

    def uci_to_chaturaj_action(state: ChaturajiState, uci: str):
        if uci == "resign":
            return RESIGN
        for m in legal_moves(state):
            if m.uci == uci:
                return m
        raise RuntimeError(f"Move {uci!r} not legal in Chaturaj state (turn={state.current_player()})")

    class ChaturajGreedyEngine:
        def __init__(self, name: str = "Chaturaj-Greedy") -> None:
            self.name = name
            self.state = ChaturajiState.initial()
            self.bot = chaturaj_greedy.Bot("greedy", time_ms=250)

        def new_game(self, seed: int) -> None:
            self.state = ChaturajiState.initial()
            self.bot = chaturaj_greedy.Bot("greedy", time_ms=250)

        def apply_move(self, uci: str) -> None:
            if len(self.state.active_players()) <= 1:
                return
            act = uci_to_chaturaj_action(self.state, uci)
            self.state, _ = apply_action(self.state, act)
            k = board_key(self.state.board)
            if self.state.position_counts.get(k, 0) >= 3:
                self.state.position_counts[k] = 2

        def choose_move(self, time_ms: int) -> tuple[str, int, float]:
            self.bot.time_ms = float(time_ms)
            t0 = time.perf_counter()
            act = self.bot.best_move(self.state)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            uci = "resign" if act is RESIGN else act.uci
            nodes = int(self.bot.stats.get("nodes", 0))
            return uci, nodes, wall_ms

        def close(self) -> None:
            pass

    class ChaturajMLPEngine:
        def __init__(self, name: str = "Chaturaj-MLP") -> None:
            self.name = name
            model, kind, _, _ = chaturaj_load_model(mlp_path, device="cpu")
            self.ev = chaturaj_evaluator(kind, model, "cpu")
            self.mcts = ChaturajMCTS(self.ev, num_simulations=None, max_turn=None)
            self.state = ChaturajiState.initial()
            self.root: ChaturajNode | None = None

        def new_game(self, seed: int) -> None:
            self.state = ChaturajiState.initial()
            self.root = None
            self.mcts = ChaturajMCTS(self.ev, num_simulations=None, max_turn=None)

        def apply_move(self, uci: str) -> None:
            if len(self.state.active_players()) <= 1:
                return
            act = uci_to_chaturaj_action(self.state, uci)
            self.root = ChaturajMCTS.advance(self.root, act)
            self.state, _ = apply_action(self.state, act)
            k = board_key(self.state.board)
            if self.state.position_counts.get(k, 0) >= 3:
                self.state.position_counts[k] = 2
                self.root = None

        def choose_move(self, time_ms: int) -> tuple[str, int, float]:
            t0 = time.perf_counter()
            if self.root is None or self.root.state.turn != self.state.turn or self.root.terminal:
                self.root = ChaturajNode(self.state)
            self.mcts.search(
                self.root,
                add_noise=False,
                time_limit=time_ms / 1000.0,
                early_stop=False,
            )
            idx = self.mcts.choose(self.root, temperature=0.0)
            act = self.root.moves[idx]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            uci = "resign" if act is RESIGN else act.uci
            return uci, int(self.mcts.last_simulations), wall_ms

        def close(self) -> None:
            pass

    def generate_opening(rng: random.Random, plies: int = 4, clean: bool = True) -> list[str]:
        state = ChaturajiState.initial()
        moves_uci: list[str] = []
        for _ in range(plies):
            ms = legal_moves(state)
            if clean:
                safe = [m for m in ms if m.uci[:2] not in START_KING_SQUARES]
                if safe:
                    ms = safe
            m = rng.choice(ms)
            moves_uci.append(m.uci)
            state, _ = apply_action(state, m)
        return moves_uci

    def build_schedule(names: list[str]) -> list[tuple[int, list[str], list[str]]]:
        rng = random.Random(args.seed)
        others = names[1:]
        full: list[tuple[int, list[str], list[str]]] = []
        g_num = 1
        for _ in range(args.rounds):
            for perm in itertools.permutations(others):
                base = [names[0], *perm]
                opening = generate_opening(rng, plies=4, clean=not args.raw_openings)
                for rot in range(4):
                    seats = base[rot:] + base[:rot]
                    full.append((g_num, seats, opening))
                    g_num += 1
        if args.games is not None:
            full = full[: args.games]
        return full

    engines = {
        "Flutteraji": SubprocessEngine("Flutteraji", [str(args.flutteraji_exe), str(args.flutteraji_nnue)]),
        "chaturaji-engine": SubprocessEngine("chaturaji-engine", [str(args.rust_exe), str(args.rust_weights)]),
        "Chaturaj-Greedy": ChaturajGreedyEngine("Chaturaj-Greedy"),
        "Chaturaj-MLP": ChaturajMLPEngine("Chaturaj-MLP"),
    }
    names = list(engines.keys())
    ref = Referee(args.flutteraji_lib)
    full_schedule = build_schedule(names)
    shard_schedule = [
        item for item in full_schedule if (item[0] - 1) % args.num_shards == args.shard_idx
    ]

    move_stats = {n: {"moves": 0, "units_sum": 0, "ms_sum": 0.0, "resigns": 0} for n in names}
    game_logs: list[dict] = []
    graph_nodes: dict[str, dict] = {}

    t_start = time.perf_counter()
    print(
        f"=== 4-Way Chaturaji Arena Shard {args.shard_idx}/{args.num_shards}: "
        f"{len(shard_schedule)}/{len(full_schedule)} games @ {args.time_ms} ms/move ===",
        flush=True,
    )

    try:
        for local_idx, (g_idx, seats, opening) in enumerate(shard_schedule, 1):
            gt0 = time.perf_counter()
            ref.reset()
            start_fen = ref.fen()
            for eng in engines.values():
                eng.new_game(args.seed * 100 + g_idx)

            moves_played: list[str] = []
            transcript: list[dict] = []
            visited_fens: list[tuple[str, str | None]] = []

            for op_ply, uci in enumerate(opening):
                fen_before = ref.fen()
                turn = ref.turn()
                assert ref.apply(uci), f"Opening move illegal: {uci}"
                for eng in engines.values():
                    eng.apply_move(uci)
                san = uci_to_san(uci)
                moves_played.append(uci)
                visited_fens.append((fen_before, san))
                transcript.append({
                    "ply": op_ply + 1,
                    "turn": COLORS[turn],
                    "turn_idx": turn,
                    "engine": seats[turn],
                    "uci": uci,
                    "san": san,
                    "points": ref.points(),
                    "units": 0,
                    "ms": 0.0,
                    "is_opening": True,
                })

            ply = len(opening)
            while not ref.is_game_over() and ply < args.max_plies:
                fen_before = ref.fen()
                turn = ref.turn()
                mover_name = seats[turn]
                uci, units, wall_ms = engines[mover_name].choose_move(args.time_ms)
                if not ref.apply(uci):
                    raise RuntimeError(
                        f"Game {g_idx} ply {ply}: {mover_name} ({COLORS[turn]}) illegal move {uci!r} on {fen_before}"
                    )
                for eng in engines.values():
                    eng.apply_move(uci)
                san = uci_to_san(uci)
                moves_played.append(uci)
                visited_fens.append((fen_before, san))
                transcript.append({
                    "ply": ply + 1,
                    "turn": COLORS[turn],
                    "turn_idx": turn,
                    "engine": mover_name,
                    "uci": uci,
                    "san": san,
                    "points": ref.points(),
                    "units": int(units),
                    "ms": round(float(wall_ms), 2),
                    "is_opening": False,
                })
                ms = move_stats[mover_name]
                ms["moves"] += 1
                ms["units_sum"] += int(units)
                ms["ms_sum"] += float(wall_ms)
                if uci == "resign":
                    ms["resigns"] += 1
                ply += 1

            final_fen = ref.fen()
            visited_fens.append((final_fen, None))
            capped = not ref.is_game_over()
            final_pts = ref.finalize_if_capped()
            pw = pairwise_scores(final_pts)
            rp = rank_points_6420(final_pts)

            for fen_key, edge_san in visited_fens:
                node = graph_nodes.get(fen_key)
                if node is None:
                    node = {"N": 0, "Q": [0.0, 0.0, 0.0, 0.0], "edges": {}}
                    graph_nodes[fen_key] = node
                node["N"] += 1
                for c in range(4):
                    node["Q"][c] += rp[c]
                if edge_san is not None:
                    node["edges"][edge_san] = node["edges"].get(edge_san, 0) + 1

            dur = time.perf_counter() - gt0
            seat_summary = " | ".join(f"{COLORS[i]}:{seats[i]}={final_pts[i]}" for i in range(4))
            tag = " [CAP]" if capped else ""
            print(
                f"[{local_idx:02d}/{len(shard_schedule):02d}] G{g_idx:02d} ({ply:3d}p, {dur:4.1f}s){tag}: {seat_summary}",
                flush=True,
            )
            game_logs.append({
                "game": g_idx,
                "seats": seats,
                "opening": opening,
                "start_fen": start_fen,
                "final_fen": final_fen,
                "plies": ply,
                "capped": capped,
                "points": final_pts,
                "pairwise": pw,
                "rank_points": rp,
                "moves": moves_played,
                "transcript": transcript,
            })
    finally:
        ref.close()
        for eng in engines.values():
            eng.close()

    elapsed_s = time.perf_counter() - t_start
    shard_payload = {
        "config": {
            "time_ms": args.time_ms,
            "rounds": args.rounds,
            "games": len(full_schedule),
            "max_plies": args.max_plies,
            "seed": args.seed,
            "threads": args.threads,
            "event": args.event,
            "raw_openings": args.raw_openings,
            "flutteraji_nnue": str(args.flutteraji_nnue),
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
        },
        "elapsed_s": elapsed_s,
        "names": names,
        "move_stats": move_stats,
        "games": game_logs,
        "graph_nodes": graph_nodes,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.shard_only or args.num_shards > 1:
        args.out.write_text(json.dumps(shard_payload), encoding="utf-8")
        print(f"Saved shard {args.shard_idx} ({len(game_logs)} games, {elapsed_s:.1f}s) to {args.out}")
    else:
        # Single-process run: delegate final formatting to merge_arena.py directly
        tmp_shard = args.out.with_suffix(".shard.tmp.json")
        tmp_shard.write_text(json.dumps(shard_payload), encoding="utf-8")
        from merge_arena import merge_shards
        merge_shards([tmp_shard], args.out.parent, event_override=args.event)
        tmp_shard.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
