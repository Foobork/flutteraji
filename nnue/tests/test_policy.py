"""
nnue/tests/test_policy.py
~~~~~~~~~~~~~~~~~~~~~~~~~
End-to-end tests for Dual-Head Policy+Value NNUE (CHT3 dataset, v2 .nnue binary,
and Python <-> C++ exact value + policy parity across all 4 player perspectives).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from chaturaji_board import ChaturajiBoard
from dataset import SelfplayDataset
from export import export
from features import (
    encode, encode_move,
    encode_v3, encode_move_tactics, make_tactics_context, unpack_mov_bits_array,
    DENSE_SIZE_V3, POL_MOV_FEATS,
)
from merge_datasets import merge_datasets
from model import ChaturajiNNUE
from parse_selfplay import parse_selfplay, MAGIC_V3, MAGIC_V4
from train import train

REPO_ROOT = Path(__file__).resolve().parents[2]
EXE_PATH = REPO_ROOT / "engine" / "chaturaji.exe"


def _parse_probe_output(stdout: str) -> tuple[np.ndarray, dict[str, float]]:
    val_probs = None
    pol_priors: dict[str, float] = {}
    in_policy = False
    for line in stdout.splitlines():
        if val_probs is None and "[" in line and "]" in line and "/" in line:
            bracket = line[line.find("[") + 1 : line.find("]")]
            parts = [p.strip() for p in bracket.split("/")]
            try:
                val_probs = np.array([float(p) for p in parts], dtype=np.float64)
            except ValueError:
                pass
        if "PolicyNet priors" in line:
            in_policy = True
            continue
        if in_policy:
            if not line.strip():
                in_policy = False
                continue
            m = re.match(r"^\s*([a-h][1-8][a-h][1-8])\s+([0-9.]+)%", line)
            if m:
                pol_priors[m.group(1)] = float(m.group(2)) / 100.0
    assert val_probs is not None, f"Failed to parse value probs from:\n{stdout}"
    assert pol_priors, f"Failed to parse policy priors from:\n{stdout}"
    return val_probs, pol_priors


def test_encode_move_rotations_and_tactics():
    # Start position: Red to move, a2a3 is quiet pawn push
    fen_r = "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r 0"
    b = ChaturajiBoard.from_fen(fen_r)
    cf, pto, tac = encode_move(b, "a2a3")
    assert cf == 6 * 8 + 0       # a2 -> row 6, col 0
    assert pto == 0 * 64 + (5 * 8 + 0)  # PAWN (0), a3 -> row 5, col 0
    assert tac == 0              # quiet, non-promo

    # Pawn promotion for Blue (moving right to col 7, e.g. g5h5 -> canonical row 0)
    fen_b = "4yK3/8/8/6bP1/8/8/8/rK6 0/0/0/0 b 10"
    bb = ChaturajiBoard.from_fen(fen_b)
    cf_b, pto_b, tac_b = encode_move(bb, "g5h5")
    # Blue rotates (r, c) -> (7-c, r): h5 is (3, 7) -> (0, 3) -> canon_to = 3 (< 8!)
    assert pto_b == 0 * 64 + 3
    assert tac_b == 8  # quiet + promo (0 + 8)

    # Pawn promotion + capturing dead king for Yellow (row 6 -> row 7)
    fen_y = "4yK3/8/8/8/8/8/3yP4/rK1*gK4 0/0/0/0 y 20"
    by = ChaturajiBoard.from_fen(fen_y)
    _, _, tac_y = encode_move(by, "d2c1")
    assert tac_y == 7 + 8  # dead_king (7) + promo (8) = 15


def test_end_to_end_selfplay_train_export_and_cpp_parity(tmp_path: Path):
    if not EXE_PATH.exists():
        pytest.skip("C++ chaturaji.exe not built")

    # 1. Generate 4 tiny self-play games with policy visit counts
    sp_txt = tmp_path / "sp.txt"
    subprocess.run(
        [
            str(EXE_PATH), "selfplay",
            "--games", "4",
            "--iters", "50",
            "--temp-plies", "4",
            "--dirichlet", "0.20",
            "--threads", "2",
            "--seed", "123",
            "--out", str(sp_txt),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert sp_txt.exists() and sp_txt.stat().st_size > 0

    # 2. Parse into CHT3 binary & verify merge_datasets handles CHT3
    bin1 = tmp_path / "shard1.bin"
    n_rec = parse_selfplay(sp_txt, bin1, skip_opening=0, verbose=False)
    assert n_rec > 20

    merged = tmp_path / "merged.bin"
    n_merged = merge_datasets([bin1, bin1], merged)
    assert n_merged == 2 * n_rec

    ds = SelfplayDataset(merged, q_weight=0.25, include_policy=True)
    assert ds.magic == MAGIC_V3
    assert ds.has_policy
    feat, dense, tgt, mf, mp, mt, mpr, mm = ds[0]
    assert mm.any()
    assert abs(float(mpr[mm].sum()) - 1.0) < 1e-3

    # 3. Train a small hidden=64 dual-head model for 2 epochs and export to v2 .nnue
    pt_path = tmp_path / "pol_test.pt"
    nnue_path = tmp_path / "pol_test.nnue"
    train(
        data_path=merged,
        out_path=pt_path,
        epochs=2,
        batch_size=32,
        lr=2e-3,
        q_weight=0.25,
        hidden_size=64,
        policy_weight=0.50,
        threads=2,
        seed=7,
    )
    export(pt_path, nnue_path)

    # 4. Verify exact Python <-> C++ Value AND Policy parity across all 4 perspectives!
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = ChaturajiNNUE(hidden_size=64, with_policy=True)
    model.load_state_dict(state)
    model.eval()

    fens = [
        "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r 0",
        "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 b 1",
        "bRbP2yKyByNyR/bN1bP1yPyPyPyP/bBbP6/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 y 2",
        "bRbP2yKyByNyR/bN1bP1yP1yPyP/bBbP3yP2/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 g 3",
    ]
    for fen in fens:
        res = subprocess.run(
            [str(EXE_PATH), "probe", "--nnue", str(nnue_path), "--fen", fen],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_val, cpp_pol = _parse_probe_output(res.stdout)

        board = ChaturajiBoard.from_fen(fen)
        idx, den = encode(board)
        moves_list = list(cpp_pol.keys())
        enc_moves = [encode_move(board, m) for m in moves_list]
        py_val, py_pol = model.evaluate_value_and_policy(idx, den, enc_moves)

        np.testing.assert_allclose(py_val, cpp_val, atol=1e-4, err_msg=f"Value mismatch on {fen}")
        cpp_pol_arr = np.array([cpp_pol[m] for m in moves_list])
        np.testing.assert_allclose(py_pol, cpp_pol_arr, atol=5e-4, err_msg=f"Policy mismatch on {fen}")

    # 5. Smoke-test C++ 1v3 FFA with the v2 PolicyNet model
    ffa_res = subprocess.run(
        [
            str(EXE_PATH), "ffa",
            "--candidate", str(nnue_path),
            "--baseline", str(REPO_ROOT / "nnue" / "checkpoints" / "gen9.nnue"),
            "--openings", "1",
            "--iters", "100",
            "--threads", "2",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "hidden=64, policy" in ffa_res.stdout


def test_nnue_v3_tactical_features_unit():
    # Position with:
    # - Red king at e1 IN CHECK from Blue rook at e5
    # - Red rook at d4 defending f4, Yellow bishop at f4 (undefended), Blue king at a5, Yellow king at e8, dead Green king at h1
    # - Points 12/7/3/5, ply 42
    fen = "4yK3/8/8/bK3bR3/3rR1yB2/8/8/4rK2*gK 12/7/3/5 r 42"
    b = ChaturajiBoard.from_fen(fen)
    ctx = make_tactics_context(b)
    _, dense = encode_v3(b, ctx)
    assert dense.shape == (DENSE_SIZE_V3,)
    # points/25: Red=12/25, Blue=7/25, Yellow=3/25, Green=5/25
    np.testing.assert_allclose(dense[0:4], [12/25, 7/25, 3/25, 5/25], atol=1e-6)
    # alive: r, b, y alive; g dead
    np.testing.assert_allclose(dense[4:8], [1.0, 1.0, 1.0, 0.0], atol=1e-6)
    # ply/512
    assert abs(dense[8] - 42/512) < 1e-6
    # live material: Red=K(3)+R(5)=8, Blue=K(3)+R(5)=8, Yellow=K(3)+B(5)=8, Green=0
    np.testing.assert_allclose(dense[9:13], [8/20, 8/20, 8/20, 0.0], atol=1e-6)
    # score lead: Red 12-7=+5/20, Blue 7-12=-5/20, Yellow 3-12=-9/20, Green 5-12=-7/20
    np.testing.assert_allclose(dense[13:17], [5/20, -5/20, -9/20, -7/20], atol=1e-6)
    # total live mat = 24/80
    assert abs(dense[17] - 24/80) < 1e-6
    # 1 standing dead king
    assert abs(dense[18] - 1/3) < 1e-6
    # Red king on e1 is in check from Blue rook on e5
    assert dense[19] == 1.0

    # Move 1: Red king escapes check e1d1 (safe -> evasionCode=2 -> 1.0)
    _, _, _, bits_esc = encode_move_tactics(b, "e1d1", ctx)
    f_esc = unpack_mov_bits_array(np.array([bits_esc], dtype=np.uint16))[0]
    assert f_esc[0] == 1.0  # srcAtk (e1 attacked by e5 rook)
    assert f_esc[1] == 0.0  # dstAtk (d1 safe)
    assert f_esc[2] == 1.0  # dstDef (d4 rook defends d1)
    assert f_esc[9] == 1.0  # evasionCode=2 -> 2/2=1.0

    # Move 2: Red rook captures Yellow bishop d4f4 (winning trade, target != empty while in check -> evasionCode=1)
    _, _, _, bits_cap = encode_move_tactics(b, "d4f4", ctx)
    f_cap = unpack_mov_bits_array(np.array([bits_cap], dtype=np.uint16))[0]
    assert f_cap[1] == 0.0  # dstAtk (f4 not attacked by Blue/Yellow)
    assert abs(f_cap[3] - 5/5) < 1e-6  # atkPts=5
    assert abs(f_cap[4] - 5/5) < 1e-6  # vicPts=5
    assert f_cap[5] == 1.0  # winTrade
    assert f_cap[6] == 0.0  # loseHang
    assert abs(f_cap[9] - 0.5) < 1e-6  # evasionCode=1 -> 1/2=0.5

    # Double-check fork test: Red knight d4 -> c6 checks both Blue king a5 and Yellow king e7
    fen_fork = "8/4yK3/8/bK6/3rN4/8/8/4rK3 0/0/0/0 r 10"
    bf = ChaturajiBoard.from_fen(fen_fork)
    ctxf = make_tactics_context(bf)
    _, _, _, bits_fork = encode_move_tactics(bf, "d4c6", ctxf)
    f_fork = unpack_mov_bits_array(np.array([bits_fork], dtype=np.uint16))[0]
    assert abs(f_fork[7] - 2/3) < 1e-6  # directChecks=2 -> 2/3
    assert f_fork[8] == 1.0             # multiCheck=1


def test_end_to_end_nnue_v3_cht4_and_cpp_parity(tmp_path: Path):
    if not EXE_PATH.exists():
        pytest.skip("C++ chaturaji.exe not built")

    # 1. Generate 4 tiny self-play games
    sp_txt = tmp_path / "sp_v3.txt"
    subprocess.run(
        [
            str(EXE_PATH), "selfplay",
            "--games", "4",
            "--iters", "50",
            "--temp-plies", "4",
            "--dirichlet", "0.25",
            "--threads", "2",
            "--seed", "321",
            "--out", str(sp_txt),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # 2. Parse into CHT4 binary & verify merge_datasets handles CHT4
    bin1 = tmp_path / "shard_v3.bin"
    n_rec = parse_selfplay(sp_txt, bin1, skip_opening=0, verbose=False, rich_features=True)
    assert n_rec > 20

    merged = tmp_path / "merged_v3.bin"
    n_merged = merge_datasets([bin1, bin1], merged)
    assert n_merged == 2 * n_rec

    ds = SelfplayDataset(merged, q_weight=0.50, include_policy=True)
    assert ds.magic == MAGIC_V4
    assert ds.dense_size == DENSE_SIZE_V3
    assert ds.has_policy and ds.has_mov_feats
    feat, dense, tgt, mf, mp, mt, mpr, mm, mfe = ds[0]
    assert dense.shape == (DENSE_SIZE_V3,)
    assert mfe.shape == (64, POL_MOV_FEATS)
    assert mm.any()

    # 3. Train a hidden=128 NNUE v3 model for 2 epochs and export to v3 .nnue
    pt_path = tmp_path / "v3_test.pt"
    nnue_path = tmp_path / "v3_test.nnue"
    train(
        data_path=merged,
        out_path=pt_path,
        epochs=2,
        batch_size=32,
        lr=2e-3,
        q_weight=0.50,
        hidden_size=128,
        policy_weight=0.50,
        threads=2,
        seed=99,
    )
    export(pt_path, nnue_path)

    # 4. Verify EXACT Python <-> C++ Value AND Policy parity across all 4 perspectives
    #    PLUS complex tactical positions (in-check, hanging pieces, dead kings, forks, promos)!
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = ChaturajiNNUE(
        hidden_size=128,
        dense_size=DENSE_SIZE_V3,
        with_policy=True,
        with_mov_feats=True,
    )
    model.load_state_dict(state)
    model.eval()

    fens = [
        # All 4 perspectives from opening
        "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r 0",
        "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 b 1",
        "bRbP2yKyByNyR/bN1bP1yPyPyPyP/bBbP6/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 y 2",
        "bRbP2yKyByNyR/bN1bP1yP1yPyP/bBbP3yP2/bKbP6/6gPgK/rP5gPgB/1rPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 g 3",
        # Tactical: Red in check, captures, dead Green king, unequal points
        "4yK3/8/8/bK3bR3/3rR1yB2/8/8/4rK2*gK 12/7/3/5 r 42",
        # Tactical: Blue pawn promotion + double check fork + dead Yellow pieces
        "4*yK3/6bP1/8/1bK2rR3/3bN4/4gK3/2rP5/4rK3 18/22/6/14 b 88",
        # Tactical: Yellow to move, pawn promo capture of dead king, Red rook defending
        "4yK3/8/8/1bK6/4yB3/8/3yP4/rK1*gK1rR3 4/19/11/8 y 120",
        # Tactical: Green to move, king in check from Yellow bishop, hanging knight
        "4yK3/8/2yB5/8/4gK3/3rN1gR2/1gP6/4rK3 15/2/9/20 g 75",
    ]

    for fen in fens:
        res = subprocess.run(
            [str(EXE_PATH), "probe", "--nnue", str(nnue_path), "--fen", fen],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_val, cpp_pol = _parse_probe_output(res.stdout)

        board = ChaturajiBoard.from_fen(fen)
        ctx = make_tactics_context(board)
        idx, den = encode_v3(board, ctx)
        moves_list = list(cpp_pol.keys())
        enc_t = [encode_move_tactics(board, m, ctx) for m in moves_list]
        enc_moves = [(e[0], e[1], e[2]) for e in enc_t]
        mov_bits = np.array([e[3] for e in enc_t], dtype=np.uint16)
        mov_feats = unpack_mov_bits_array(mov_bits)

        py_val, py_pol = model.evaluate_value_and_policy(idx, den, enc_moves, move_feats_np=mov_feats)

        np.testing.assert_allclose(py_val, cpp_val, atol=1e-4, err_msg=f"v3 Value mismatch on {fen}")
        cpp_pol_arr = np.array([cpp_pol[m] for m in moves_list])
        np.testing.assert_allclose(py_pol, cpp_pol_arr, atol=5e-4, err_msg=f"v3 Policy mismatch on {fen}")

    # 5. Smoke-test C++ 1v3 FFA with the hidden=128 v3 model vs gen11.nnue
    ffa_res = subprocess.run(
        [
            str(EXE_PATH), "ffa",
            "--candidate", str(nnue_path),
            "--baseline", str(REPO_ROOT / "nnue" / "checkpoints" / "gen11.nnue"),
            "--openings", "1",
            "--iters", "100",
            "--threads", "2",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "hidden=128, policy" in ffa_res.stdout


def test_end_to_end_nnue_v4_king_buckets_warmstart_playout_cap_and_parity(tmp_path: Path):
    if not EXE_PATH.exists():
        pytest.skip("C++ chaturaji.exe not built")

    # 1. Self-play with Playout Cap Randomization + Random Clean Openings
    sp_txt = tmp_path / "sp_v4.txt"
    subprocess.run(
        [
            str(EXE_PATH), "selfplay",
            "--games", "8",
            "--iters", "60",
            "--fast-iters", "15",
            "--full-prob", "0.40",
            "--open-random", "0.50",
            "--temp-plies", "4",
            "--dirichlet", "0.25",
            "--threads", "2",
            "--seed", "444",
            "--out", str(sp_txt),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert sp_txt.exists() and sp_txt.stat().st_size > 0

    bin1 = tmp_path / "shard_v4.bin"
    n_rec = parse_selfplay(sp_txt, bin1, skip_opening=0, verbose=False, rich_features=True)
    assert n_rec > 15

    # 2. Train NNUE v4 (4 king buckets + dedicated val_hidden=64), warm-starting from gen13.pt if present
    pt_path = tmp_path / "v4_test.pt"
    nnue_path = tmp_path / "v4_test.nnue"
    gen13_pt = REPO_ROOT / "nnue" / "checkpoints" / "gen13.pt"
    train(
        data_path=bin1,
        out_path=pt_path,
        epochs=2,
        batch_size=32,
        lr=1e-3,
        q_weight=0.50,
        hidden_size=128,
        policy_weight=0.50,
        king_buckets=4,
        val_hidden_size=64,
        init_from=gen13_pt if gen13_pt.exists() else None,
        threads=2,
        seed=77,
    )
    export(pt_path, nnue_path)

    # 3. Verify EXACT Python <-> C++ parity across ALL 4 king quadrants (buckets 0, 1, 2, 3)
    #    and ALL 4 active player perspectives!
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = ChaturajiNNUE(
        hidden_size=128,
        dense_size=DENSE_SIZE_V3,
        with_policy=True,
        with_mov_feats=True,
        king_buckets=4,
        val_hidden_size=64,
    )
    model.load_state_dict(state)
    model.eval()

    # FENs covering every canonical king quadrant (0=TL, 1=TR, 2=BL, 3=BR) + all 4 turns
    fens = [
        # Red king at d1 (row 7, col 3 -> bucket 2 BL)
        "bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r 0",
        # Red king at e1 (row 7, col 4 -> bucket 3 BR), in check from Blue rook, dead Green king
        "4yK3/8/8/bK3bR3/3rR1yB2/8/8/4rK2*gK 12/7/3/5 r 42",
        # Red king at b6 (row 2, col 1 -> bucket 0 TL)
        "4yK3/8/1rK6/bK3bR3/3rR1yB2/8/8/7*gK 12/7/3/5 r 55",
        # Red king at f7 (row 1, col 5 -> bucket 1 TR)
        "4yK3/5rK2/8/bK3bR3/3rR1yB2/8/8/7*gK 12/7/3/5 r 66",
        # Blue to move, Blue king at b5 -> canon(7-1, 3)=(6,3) bucket 2 BL
        "4*yK3/6bP1/8/1bK2rR3/3bN4/4gK3/2rP5/4rK3 18/22/6/14 b 88",
        # Yellow to move, Yellow king at e8 -> canon(7,3) bucket 2 BL
        "4yK3/8/8/1bK6/4yB3/8/3yP4/rK1*gK1rR3 4/19/11/8 y 120",
        # Green to move, Green king at e4 -> canon(4,3) bucket 2 BL
        "4yK3/8/2yB5/8/4gK3/3rN1gR2/1gP6/4rK3 15/2/9/20 g 75",
    ]

    for fen in fens:
        res = subprocess.run(
            [str(EXE_PATH), "probe", "--nnue", str(nnue_path), "--fen", fen],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_val, cpp_pol = _parse_probe_output(res.stdout)

        board = ChaturajiBoard.from_fen(fen)
        ctx = make_tactics_context(board)
        idx, den = encode_v3(board, ctx)
        moves_list = list(cpp_pol.keys())
        enc_t = [encode_move_tactics(board, m, ctx) for m in moves_list]
        enc_moves = [(e[0], e[1], e[2]) for e in enc_t]
        mov_bits = np.array([e[3] for e in enc_t], dtype=np.uint16)
        mov_feats = unpack_mov_bits_array(mov_bits)

        py_val, py_pol = model.evaluate_value_and_policy(idx, den, enc_moves, move_feats_np=mov_feats)

        np.testing.assert_allclose(py_val, cpp_val, atol=1e-4, err_msg=f"v4 Value mismatch on {fen}")
        cpp_pol_arr = np.array([cpp_pol[m] for m in moves_list])
        np.testing.assert_allclose(py_pol, cpp_pol_arr, atol=5e-4, err_msg=f"v4 Policy mismatch on {fen}")

    # 4. Smoke-test C++ 1v3 FFA with NNUE v4 vs gen13.nnue (exercises incremental king-bucket updates!)
    ffa_res = subprocess.run(
        [
            str(EXE_PATH), "ffa",
            "--candidate", str(nnue_path),
            "--baseline", str(REPO_ROOT / "nnue" / "checkpoints" / "gen13.nnue"),
            "--openings", "1",
            "--iters", "100",
            "--threads", "2",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "hidden=128, policy" in ffa_res.stdout
