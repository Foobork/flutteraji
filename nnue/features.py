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
from typing import Optional
import numpy as np
from chaturaji_board import (
    ChaturajiBoard, Piece,
    PAWN, KNIGHT, BISHOP, ROOK, KING,
    ROTATION_MAP, _rotate,
)

# ---------------------------------------------------------------------------
# Feature space constants
# ---------------------------------------------------------------------------
NUM_PIECE_TYPES = 5   # pawn, knight, bishop, rook, king
NUM_RELATIONS   = 4   # self, left, across, right
NUM_SQUARES     = 64

# Policy head dimensions (NNUE v2 & v3)
POL_FROM_SIZE = 64
POL_PTO_SIZE  = NUM_PIECE_TYPES * NUM_SQUARES  # 320
POL_TAC_SIZE  = 16  # cap_class (0..7) + (is_promo ? 8 : 0)
POL_MOV_FEATS = 10  # position-conditioned tactical per-move features (NNUE v3)

# Alive features: 4 × 5 × 64 = 1,280
ALIVE_SIZE   = NUM_RELATIONS * NUM_PIECE_TYPES * NUM_SQUARES   # 1,280
ALIVE_OFFSET = 0

# Dead features: 2 × 64 = 128  (no colour/relationship — grey pieces)
DEAD_SIZE    = 2 * NUM_SQUARES   # 128
DEAD_OFFSET  = ALIVE_SIZE        # 1,280

FEATURE_SIZE = ALIVE_SIZE + DEAD_SIZE  # 1,408

# NNUE v4: King quadrant buckets (4 quadrants in canonical active-player frame)
KING_BUCKETS_V4 = 4
_SELF_KING_OFFSET = ALIVE_OFFSET + 0 * NUM_PIECE_TYPES * NUM_SQUARES + KING * NUM_SQUARES  # 256


def king_bucket_from_indices(indices: list[int], num_buckets: int = KING_BUCKETS_V4) -> int:
    """
    Derive the active player's canonical king quadrant bucket (0..3) directly
    from sparse feature indices (matches C++ nnue_king_bucket & Dart kingBucket).
    """
    if num_buckets <= 1:
        return 0
    for fi in indices:
        if _SELF_KING_OFFSET <= fi < _SELF_KING_OFFSET + NUM_SQUARES:
            csq = fi - _SELF_KING_OFFSET
            kr = csq >> 3
            kc = csq & 7
            return ((kr >> 2) << 1) | (kc >> 2)
    return 2  # home quadrant fallback


def king_buckets_from_batch(features_u16: np.ndarray, n_active: np.ndarray) -> np.ndarray:
    """Vectorized king quadrant bucket extraction for a batch of CHT records."""
    arange_f = np.arange(features_u16.shape[1], dtype=np.uint16)[None, :]
    fmask = arange_f < n_active[:, None]
    is_k = fmask & (features_u16 >= _SELF_KING_OFFSET) & (features_u16 < _SELF_KING_OFFSET + NUM_SQUARES)
    has_k = is_k.any(axis=1)
    pos = is_k.argmax(axis=1)
    ksq = features_u16[np.arange(len(n_active)), pos].astype(np.int64) - _SELF_KING_OFFSET
    kr = ksq >> 3
    kc = ksq & 7
    return np.where(has_k, ((kr >> 2) << 1) | (kc >> 2), 2).astype(np.int64)

# Dense vector sizes
DENSE_SIZE    = 9   # v1/v2: points[4] + alive[4] + ply_norm[1]
DENSE_SIZE_V3 = 20  # v3: points/25[4] + alive[4] + ply/512 + live_mat/20[4] + score_lead[4] + total_mat/80 + dead_kings/3 + my_in_check

# Normalisation constants
MAX_POINTS = 54.0   # v1/v2 points divisor
MAX_PLY    = 512.0  # safety cap from selfplay.h

# Piece capture values (indexed by piece_type: PAWN, KNIGHT, BISHOP, ROOK, KING)
_CAPTURE_POINTS = (1, 3, 5, 5, 3)

# Pawn diagonal capture deltas (dr, dc) per color (matching C++ PAWN_OFFSETS[c][1..2])
_PAWN_CAP_DELTAS = (
    ((-1, -1), (-1,  1)),  # RED    (-17, -15)
    ((-1,  1), ( 1,  1)),  # BLUE   (-15, +17)
    (( 1,  1), ( 1, -1)),  # YELLOW (+17, +15)
    (( 1, -1), (-1, -1)),  # GREEN  (+15, -17)
)
_KNIGHT_DELTAS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_KING_DELTAS   = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_ROOK_DELTAS   = ((-1, 0), (1, 0), (0, -1), (0, 1))
_BISHOP_DELTAS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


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


# ---------------------------------------------------------------------------
# NNUE v3: Rich 20-float Dense State + 10 Tactical Per-Move Features
# ---------------------------------------------------------------------------
def capture_points(piece: Optional[Piece]) -> int:
    """Capture value of a piece (dead king = 3, dead non-king = 0)."""
    if piece is None:
        return 0
    if piece.is_dead:
        return 3 if piece.piece_type == KING else 0
    return _CAPTURE_POINTS[piece.piece_type]


def is_square_attacked_except(
    board: ChaturajiBoard,
    r: int,
    c: int,
    by_colors_mask: int,
    ignore_r: int = -1,
    ignore_c: int = -1,
) -> bool:
    """
    Matches C++ Board::isSquareAttackedExcept(sq, byColors, ignoreSq).
    Checks whether square (r, c) is attacked by any live piece belonging to
    a color bit in `by_colors_mask`, treating (ignore_r, ignore_c) as empty.
    """
    grid = board.board

    # Knights
    for dr, dc in _KNIGHT_DELTAS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and (nr != ignore_r or nc != ignore_c):
            p = grid[nr][nc]
            if p is not None and not p.is_dead and p.piece_type == KNIGHT and (by_colors_mask & (1 << p.color)):
                return True

    # Kings
    for dr, dc in _KING_DELTAS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and (nr != ignore_r or nc != ignore_c):
            p = grid[nr][nc]
            if p is not None and not p.is_dead and p.piece_type == KING and (by_colors_mask & (1 << p.color)):
                return True

    # Sliders (Rook & Bishop)
    for deltas, ptype in ((_ROOK_DELTAS, ROOK), (_BISHOP_DELTAS, BISHOP)):
        for dr, dc in deltas:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                if nr == ignore_r and nc == ignore_c:
                    nr += dr
                    nc += dc
                    continue
                p = grid[nr][nc]
                if p is not None:
                    if not p.is_dead and p.piece_type == ptype and (by_colors_mask & (1 << p.color)):
                        return True
                    break
                nr += dr
                nc += dc

    # Pawns
    for color in range(4):
        if not (by_colors_mask & (1 << color)):
            continue
        for dr, dc in _PAWN_CAP_DELTAS[color]:
            pr, pc = r - dr, c - dc
            if 0 <= pr < 8 and 0 <= pc < 8 and (pr != ignore_r or pc != ignore_c):
                p = grid[pr][pc]
                if p is not None and not p.is_dead and p.piece_type == PAWN and p.color == color:
                    return True

    return False


def piece_directly_attacks_sq(
    board: ChaturajiBoard,
    fr: int,
    fc: int,
    tr: int,
    tc: int,
    kr: int,
    kc: int,
    piece_type: int,
    active_color: int,
) -> bool:
    """Matches C++ piece_directly_attacks_sq(...) in engine/nnue.cpp."""
    if kr < 0 or (tr == kr and tc == kc):
        return False
    if piece_type == PAWN:
        for dr, dc in _PAWN_CAP_DELTAS[active_color]:
            if tr + dr == kr and tc + dc == kc:
                return True
        return False
    if piece_type == KNIGHT:
        adr, adc = abs(kr - tr), abs(kc - tc)
        return (adr == 1 and adc == 2) or (adr == 2 and adc == 1)
    if piece_type == KING:
        return max(abs(kr - tr), abs(kc - tc)) == 1

    dr = kr - tr
    dc = kc - tc
    if piece_type == ROOK:
        if dr == 0 and dc != 0:
            sr, sc = 0, (1 if dc > 0 else -1)
        elif dc == 0 and dr != 0:
            sr, sc = (1 if dr > 0 else -1), 0
        else:
            return False
    elif piece_type == BISHOP:
        if dr != 0 and (dr == dc or dr == -dc):
            sr = 1 if dr > 0 else -1
            sc = 1 if dc > 0 else -1
        else:
            return False
    else:
        return False

    grid = board.board
    r, c = tr + sr, tc + sc
    while 0 <= r < 8 and 0 <= c < 8:
        if r == kr and c == kc:
            return True
        if (r != fr or c != fc) and grid[r][c] is not None:
            return False
        r += sr
        c += sc
    return False


def make_tactics_context(board: ChaturajiBoard) -> dict:
    """Precompute per-position board metadata shared by encode_v3 and move encoding."""
    alive = [False, False, False, False]
    live_mat = [0, 0, 0, 0]
    king_pos: list[Optional[tuple[int, int]]] = [None, None, None, None]
    live_mask = 0
    dead_kings = 0

    grid = board.board
    for r in range(8):
        row = grid[r]
        for c in range(8):
            p = row[c]
            if p is None:
                continue
            if not p.is_dead:
                live_mat[p.color] += _CAPTURE_POINTS[p.piece_type]
                if p.piece_type == KING:
                    alive[p.color] = True
                    king_pos[p.color] = (r, c)
                    live_mask |= (1 << p.color)
            elif p.piece_type == KING:
                dead_kings += 1

    active = board.turn
    enemy_mask = live_mask & ~(1 << active)
    my_mask = 1 << active
    my_k = king_pos[active]
    my_in_check = (my_k is not None) and is_square_attacked_except(
        board, my_k[0], my_k[1], enemy_mask
    )

    return {
        'alive': alive,
        'live_mat': live_mat,
        'king_pos': king_pos,
        'live_mask': live_mask,
        'enemy_mask': enemy_mask,
        'my_mask': my_mask,
        'dead_kings': dead_kings,
        'my_in_check': my_in_check,
        'src_atk_cache': {},
    }


def encode_v3(
    board: ChaturajiBoard,
    ctx: Optional[dict] = None,
) -> tuple[list[int], np.ndarray]:
    """
    Encode a board position into NNUE v3 inputs:
        indices: list of active sparse feature indices (identical to v1/v2)
        dense:   np.ndarray of shape (20,) float32 matching engine/nnue.cpp
    """
    if ctx is None:
        ctx = make_tactics_context(board)

    active = board.turn
    rmap = ROTATION_MAP[active]
    grid = board.board

    indices: list[int] = []
    for r in range(8):
        row = grid[r]
        for c in range(8):
            p = row[c]
            if p is None:
                continue
            cr, cc = _rotate(r, c, active)
            sq = cr * 8 + cc
            if not p.is_dead:
                indices.append(alive_index(rmap[p.color], p.piece_type, sq))
            else:
                indices.append(dead_index(1 if p.piece_type == KING else 0, sq))

    alive = ctx['alive']
    live_mat = ctx['live_mat']
    total_live_mat = sum(live_mat)
    pts = board.points

    dense = np.zeros(DENSE_SIZE_V3, dtype=np.float32)
    for c in range(4):
        ci = rmap[c]
        dense[ci] = pts[c] / 25.0
        dense[4 + ci] = 1.0 if alive[c] else 0.0
        dense[9 + ci] = live_mat[c] / 20.0
        max_other = max(pts[o] for o in range(4) if o != c)
        lead = (pts[c] - max_other) / 20.0
        if lead < -1.0:
            lead = -1.0
        elif lead > 1.0:
            lead = 1.0
        dense[13 + ci] = lead

    dense[8] = board.ply / MAX_PLY
    dense[17] = total_live_mat / 80.0
    dense[18] = ctx['dead_kings'] / 3.0
    dense[19] = 1.0 if ctx['my_in_check'] else 0.0
    return indices, dense


def encode_move_tactics(
    board: ChaturajiBoard,
    move_str: str,
    ctx: Optional[dict] = None,
) -> tuple[int, int, int, int]:
    """
    Encode a legal coordinate move (e.g. 'a2a3') into canonical NNUE v3 policy
    indices PLUS lossless 16-bit packed tactical move features:
        (canon_from, pto_idx, tac_idx, mov_bits_u16)
    """
    if ctx is None:
        ctx = make_tactics_context(board)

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

    # Tactical per-move features (matches engine/nnue.cpp lines 300-342)
    enemy_mask = ctx['enemy_mask']
    my_mask    = ctx['my_mask']
    src_cache  = ctx['src_atk_cache']
    src_key    = (fr, fc)
    if src_key not in src_cache:
        src_cache[src_key] = is_square_attacked_except(board, fr, fc, enemy_mask)
    src_atk = src_cache[src_key]

    dst_atk = is_square_attacked_except(board, tr, tc, enemy_mask, fr, fc)
    dst_def = is_square_attacked_except(board, tr, tc, my_mask, fr, fc)

    atk_pts = capture_points(moving)
    vic_pts = capture_points(target)
    win_trade = (target is not None) and ((not dst_atk) or (vic_pts >= atk_pts))
    lose_hang = dst_atk and (vic_pts < atk_pts)

    post_type = ROOK if is_promo else pid
    direct_checks = 0
    alive = ctx['alive']
    king_pos = ctx['king_pos']
    for c in range(4):
        if c == active or not alive[c]:
            continue
        kp = king_pos[c]
        if kp is not None and piece_directly_attacks_sq(
            board, fr, fc, tr, tc, kp[0], kp[1], post_type, active
        ):
            direct_checks += 1
    if direct_checks > 3:
        direct_checks = 3
    multi_check = direct_checks >= 2

    evasion_code = 0
    if ctx['my_in_check']:
        if pid == KING and not dst_atk:
            evasion_code = 2
        elif target is not None:
            evasion_code = 1

    bits = (
        (1 if src_atk else 0)
        | ((1 if dst_atk else 0) << 1)
        | ((1 if dst_def else 0) << 2)
        | ((1 if win_trade else 0) << 3)
        | ((1 if lose_hang else 0) << 4)
        | ((1 if multi_check else 0) << 5)
        | ((atk_pts & 0x7) << 6)
        | ((vic_pts & 0x7) << 9)
        | ((direct_checks & 0x3) << 12)
        | ((evasion_code & 0x3) << 14)
    )
    return canon_from, pto_idx, tac_idx, bits


def unpack_mov_bits_array(bits: np.ndarray) -> np.ndarray:
    """
    Vectorized unpacking of uint16 packed move bits of shape (...,) into
    float32 tactical feature array of shape (..., 10) matching engine/nnue.cpp.
    """
    b = bits.astype(np.uint32, copy=False)
    out = np.empty(b.shape + (POL_MOV_FEATS,), dtype=np.float32)
    out[..., 0] = (b & 1)
    out[..., 1] = ((b >> 1) & 1)
    out[..., 2] = ((b >> 2) & 1)
    out[..., 3] = ((b >> 6) & 7) * (1.0 / 5.0)
    out[..., 4] = ((b >> 9) & 7) * (1.0 / 5.0)
    out[..., 5] = ((b >> 3) & 1)
    out[..., 6] = ((b >> 4) & 1)
    out[..., 7] = ((b >> 12) & 3) * (1.0 / 3.0)
    out[..., 8] = ((b >> 5) & 1)
    out[..., 9] = ((b >> 14) & 3) * (1.0 / 2.0)
    return out
