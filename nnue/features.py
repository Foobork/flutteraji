"""
features.py
~~~~~~~~~~~
Converts a ChaturajiBoard into sparse feature indices and a dense vector
for the ChaturajiNNUE accumulator.

Feature layout (total 1,408):
    Alive pieces [0..1279]:   4 relationships × 5 piece types × 64 squares
    Dead pieces  [1280..1407]: 2 classes (non-king=0, king=1) × 64 squares
                               Colour is IGNORED — dead pieces are grey.

Always call encode() on the canonical board (active player = south = RED).
The canonical() method on ChaturajiBoard handles the rotation.
"""

from __future__ import annotations
import numpy as np
from chaturaji_board import ChaturajiBoard, KING, PAWN, _rotate

# ---------------------------------------------------------------------------
# Feature space constants
# ---------------------------------------------------------------------------
NUM_PIECE_TYPES = 5   # pawn, knight, bishop, rook, king
NUM_RELATIONS   = 4   # self, left, across, right
NUM_SQUARES     = 64

# Policy head dimensions (NNUE v2)
POL_FROM_SIZE = 64
POL_PTO_SIZE  = NUM_PIECE_TYPES * NUM_SQUARES  # 320
POL_TAC_SIZE  = 16  # cap_class (0..7) + (is_promo ? 8 : 0)

# Alive features: 4 × 5 × 64 = 1,280
ALIVE_SIZE   = NUM_RELATIONS * NUM_PIECE_TYPES * NUM_SQUARES   # 1,280
ALIVE_OFFSET = 0

# Dead features: 2 × 64 = 128  (no colour/relationship — grey pieces)
DEAD_SIZE    = 2 * NUM_SQUARES   # 128
DEAD_OFFSET  = ALIVE_SIZE        # 1,280

FEATURE_SIZE = ALIVE_SIZE + DEAD_SIZE  # 1,408

# Dense vector size
DENSE_SIZE = 9   # points[4] + alive[4] + ply_norm[1]

# Normalisation constants
MAX_POINTS = 54.0   # approximate upper bound on earned points
MAX_PLY    = 512.0  # safety cap from selfplay.h


# ---------------------------------------------------------------------------
# Index helpers (also useful for the C++ accumulator implementation)
# ---------------------------------------------------------------------------
def alive_index(relation: int, piece_type: int, square: int) -> int:
    """
    Encode a live piece as a feature index.

    Args:
        relation:   0=self, 1=left, 2=across, 3=right
        piece_type: 0=pawn, 1=knight, 2=bishop, 3=rook, 4=king
        square:     0..63 (row*8 + col in the canonical board frame)
    """
    assert 0 <= relation < 4,         f"relation out of range: {relation}"
    assert 0 <= piece_type < 5,       f"piece_type out of range: {piece_type}"
    assert 0 <= square < 64,          f"square out of range: {square}"
    return ALIVE_OFFSET + relation * NUM_PIECE_TYPES * NUM_SQUARES + piece_type * NUM_SQUARES + square


def dead_index(dead_class: int, square: int) -> int:
    """
    Encode a dead piece as a feature index.

    Args:
        dead_class: 0=non-king (0 pts when dead), 1=king (3 pts to last survivor)
        square:     0..63 (position on the canonical board — rotation irrelevant for dead)
    """
    assert dead_class in (0, 1),  f"dead_class must be 0 or 1, got {dead_class}"
    assert 0 <= square < 64,      f"square out of range: {square}"
    return DEAD_OFFSET + dead_class * NUM_SQUARES + square


# ---------------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------------
def encode(board: ChaturajiBoard) -> tuple[list[int], np.ndarray]:
    """
    Encode a board position into NNUE inputs.

    The board should already be in canonical form (active player = RED seat).
    If not, call board.canonical() first.

    Returns:
        indices: list of active feature indices (typically ~16-32 entries)
        dense:   np.ndarray of shape (9,) with dtype float32
    """
    # Work on the canonical frame
    b = board if board.turn == 0 else board.canonical()

    indices: list[int] = []

    for row in range(8):
        for col in range(8):
            piece = b.board[row][col]
            if piece is None:
                continue

            sq = row * 8 + col

            if not piece.is_dead:
                # Alive piece: colour determines relationship
                rel = b.relation(piece.color)  # 0=self, 1=left, 2=across, 3=right
                indices.append(alive_index(rel, piece.piece_type, sq))
            else:
                # Dead piece: colour is irrelevant — just 2 classes
                dead_class = 1 if piece.piece_type == KING else 0
                indices.append(dead_index(dead_class, sq))

    # Build dense vector
    dense = np.zeros(DENSE_SIZE, dtype=np.float32)
    for i in range(4):
        dense[i]     = b.points[i] / MAX_POINTS    # normalised earned points
        dense[4 + i] = 1.0 if b.alive[i] else 0.0 # alive/dead status
    dense[8] = b.ply / MAX_PLY                      # game length normalised

    return indices, dense


def encode_move(board: ChaturajiBoard, move_str: str) -> tuple[int, int, int]:
    """
    Encode a legal coordinate move (e.g. 'a2a3') from `board` (in original
    orientation, before canonical rotation) into canonical policy indices:
        (canon_from: 0..63, pto_idx: 0..319, tac_idx: 0..15)

    Matches C++ NNUEModel::evaluate_value_and_policy and Dart NNUEModel.
    """
    if len(move_str) != 4:
        raise ValueError(f"Expected 4-char coordinate move, got {move_str!r}")
    fc = ord(move_str[0]) - ord('a')
    fr = 8 - int(move_str[1])
    tc = ord(move_str[2]) - ord('a')
    tr = 8 - int(move_str[3])
    if not (0 <= fc < 8 and 0 <= fr < 8 and 0 <= tc < 8 and 0 <= tr < 8):
        raise ValueError(f"Move square out of range: {move_str!r}")

    moving = board.board[fr][fc]
    if moving is None:
        raise ValueError(f"No piece on source square for move {move_str!r}")
    target = board.board[tr][tc]

    active = board.turn
    cfr, cfc = _rotate(fr, fc, active)
    ctr, ctc = _rotate(tr, tc, active)
    canon_from = cfr * 8 + cfc
    canon_to   = ctr * 8 + ctc

    pid = moving.piece_type
    pto_idx = pid * NUM_SQUARES + canon_to

    cap_class = 0
    if target is not None:
        if not target.is_dead:
            cap_class = 1 + target.piece_type  # 1..5
        else:
            cap_class = 7 if target.piece_type == KING else 6

    is_promo = (pid == PAWN and canon_to < 8)
    tac_idx = cap_class + (8 if is_promo else 0)

    return canon_from, pto_idx, tac_idx
