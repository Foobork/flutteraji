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
from features import encode, encode_move
from merge_datasets import merge_datasets
from model import ChaturajiNNUE
from parse_selfplay import parse_selfplay, MAGIC_V3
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
