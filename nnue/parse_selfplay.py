"""
parse_selfplay.py
~~~~~~~~~~~~~~~~~
Convert engine/selfplay.txt → a packed binary .bin dataset for training.

Binary format
-------------
Header (16 bytes):
    magic       : 4 bytes  = b'CHT1'
    n_records   : uint32   — total number of positions
    max_features: uint16   — fixed slots per record (padded with 0)
    dense_size  : uint8    — 9
    target_size : uint8    — 4
    record_size : uint32   — bytes per record (2 + max_features*2 + dense*4 + target)

Records (n_records × record_size bytes):
    n_active    : uint16           — actual number of active feature indices
    features    : uint16[40]       — active indices, rest padded with 0
    dense       : float32[9]       — normalised game state features
    target      : uint8[4]         — rank points in CANONICAL order [self, left, across, right]

Usage
-----
    cd c:\\vscode\\flutteraji
    nnue\\.venv\\Scripts\\python nnue\\parse_selfplay.py
    # writes nnue/data/gen0.bin

    # With options:
    nnue\\.venv\\Scripts\\python nnue\\parse_selfplay.py \\
        --input engine/selfplay_gen1.txt \\
        --output nnue/data/gen1.bin \\
        --skip-opening 8
"""

from __future__ import annotations

import argparse
import struct
import sys
import os
from pathlib import Path

# Allow running from any working directory
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from chaturaji_board import ChaturajiBoard, ROTATION_MAP
from features import encode, encode_move

# ---------------------------------------------------------------------------
# Binary format constants
# ---------------------------------------------------------------------------
MAGIC            = b'CHT2'
MAGIC_V3         = b'CHT3'
MAX_FEATURES     = 40          # exact maximum is lower, but 40 is safe padding
DENSE_SIZE       = 9
TARGET_SIZE      = 4
MAX_POLICY_MOVES = 64          # legal non-resign moves stored per CHT3 record

# Struct formats (little-endian)
# Header: magic(4s) n_records(I) max_features(H) dense_size(B) target_size(B) record_size(I)
HEADER_FMT  = '<4sIHBBI'
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 16 bytes

# CHT2 Record: n_active(H) features(40H) dense(9f) target(4B) q_target(4f)
RECORD_FMT  = f'<H{MAX_FEATURES}H{DENSE_SIZE}f{TARGET_SIZE}B4f'
RECORD_SIZE = struct.calcsize(RECORD_FMT)   # 2 + 80 + 36 + 4 + 16 = 138 bytes

# CHT3 Record: CHT2 + n_policy(H) + 64x[from(B), pto(H), tac(B), prob_u16(H)]
# Pack arrays contiguously for fast numpy/struct unpacking:
#   n_policy(H), from(64B), pto(64H), tac(64B), prob_u16(64H)
POLICY_FMT     = f'<H{MAX_POLICY_MOVES}B{MAX_POLICY_MOVES}H{MAX_POLICY_MOVES}B{MAX_POLICY_MOVES}H'
POLICY_SIZE    = struct.calcsize(POLICY_FMT)  # 2 + 64 + 128 + 64 + 128 = 386 bytes
RECORD_FMT_V3  = RECORD_FMT + POLICY_FMT[1:]
RECORD_SIZE_V3 = struct.calcsize(RECORD_FMT_V3)  # 138 + 386 = 524 bytes


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def parse_selfplay(
    input_path: Path,
    output_path: Path,
    skip_opening: int = 0,
    verbose: bool = True,
) -> int:
    """
    Parse selfplay.txt and write binary dataset.

    Args:
        input_path:    Path to selfplay.txt
        output_path:   Path to output .bin file
        skip_opening:  Skip the first N positions of each game (opening noise).
                       Set to 0 to keep all positions.
        verbose:       Print progress.

    Returns:
        Number of records written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    records_v2: list[bytes] = []
    records_pol: list[bytes] = []
    has_any_policy = False
    skipped = 0
    errors  = 0

    with open(input_path, encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split(' | ')
            if len(parts) < 2:
                print(f"  Warning: line {lineno} unexpected format, skipping", file=sys.stderr)
                errors += 1
                continue

            fen_full = parts[0].strip()
            target_str = parts[1].strip()
            q_str = parts[2].strip() if len(parts) > 2 else None
            pol_str = parts[3].strip() if len(parts) > 3 else None

            # New FEN format: <pieces> <points> <turn_char> <ply>
            # Example: ... 0/0/0/0 r 0
            fen_parts = fen_full.split()
            if len(fen_parts) < 4:
                 print(f"  Warning: line {lineno} FEN incomplete, skipping", file=sys.stderr)
                 errors += 1
                 continue
            
            try:
                game_ply = int(fen_parts[3])
            except ValueError:
                 print(f"  Warning: line {lineno} ply not an int, skipping", file=sys.stderr)
                 errors += 1
                 continue

            # Opening skip
            if game_ply < skip_opening:
                skipped += 1
                continue

            # Encode position
            try:
                board = ChaturajiBoard.from_fen(fen_full)
                indices, dense = encode(board)
            except Exception as e:
                print(f"  Error at line {lineno}: {e}", file=sys.stderr)
                errors += 1
                continue

            # Validate
            if len(indices) > MAX_FEATURES:
                if verbose:
                    print(
                        f"  Warning: line {lineno} has {len(indices)} features > MAX_FEATURES={MAX_FEATURES}, "
                        f"truncating", file=sys.stderr
                    )
                indices = indices[:MAX_FEATURES]

            # Canonicalize target: raw [r,b,y,g] → [self, left, across, right]
            try:
                target_ints = list(map(int, target_str.split()))
                if len(target_ints) != 4:
                    raise ValueError(f"Expected 4 target points, got {len(target_ints)}")
            except ValueError as e:
                print(f"  Error parsing target at line {lineno}: {e}", file=sys.stderr)
                errors += 1
                continue

            rmap = ROTATION_MAP[board.turn]
            canon_target = [0] * 4
            for orig_color, rank_pts in enumerate(target_ints):
                canon_target[rmap[orig_color]] = rank_pts

            # Canonicalize Q-values
            canon_q = [0.0] * 4
            if q_str:
                try:
                    q_floats = list(map(float, q_str.split()))
                    for orig_color, q_val in enumerate(q_floats):
                        canon_q[rmap[orig_color]] = q_val
                except ValueError:
                    canon_q = [3.0] * 4
            else:
                canon_q = [float(x) for x in canon_target]

            # Pack base CHT2 record
            n_active = len(indices)
            padded   = indices + [0] * (MAX_FEATURES - n_active)
            rec_v2   = struct.pack(RECORD_FMT, n_active, *padded, *dense.tolist(), *canon_target, *canon_q)
            records_v2.append(rec_v2)

            # Parse optional 4th column: MCTS legal move visit counts
            pol_entries: list[tuple[int, int, int, int]] = []
            if pol_str:
                for tok in pol_str.split():
                    if ':' not in tok:
                        continue
                    m_str, v_str = tok.split(':', 1)
                    if m_str == 'resign':
                        continue
                    try:
                        c_from, pto_idx, tac_idx = encode_move(board, m_str)
                        visits = int(v_str)
                        pol_entries.append((c_from, pto_idx, tac_idx, max(0, visits)))
                    except Exception:
                        continue

            if pol_entries:
                has_any_policy = True
                # If > MAX_POLICY_MOVES, keep highest-visit moves first
                if len(pol_entries) > MAX_POLICY_MOVES:
                    pol_entries.sort(key=lambda e: e[3], reverse=True)
                    pol_entries = pol_entries[:MAX_POLICY_MOVES]
                total_v = sum(e[3] for e in pol_entries)
                n_pol = len(pol_entries)
                p_from = [0] * MAX_POLICY_MOVES
                p_pto  = [0] * MAX_POLICY_MOVES
                p_tac  = [0] * MAX_POLICY_MOVES
                p_prob = [0] * MAX_POLICY_MOVES
                for k, (cf, pto, tac, v) in enumerate(pol_entries):
                    p_from[k] = cf
                    p_pto[k]  = pto
                    p_tac[k]  = tac
                    if total_v > 0:
                        p_prob[k] = min(65535, int(round((v / total_v) * 65535.0)))
                    else:
                        p_prob[k] = min(65535, int(round(65535.0 / n_pol)))
                records_pol.append(struct.pack(POLICY_FMT, n_pol, *p_from, *p_pto, *p_tac, *p_prob))
            else:
                records_pol.append(b'\x00' * POLICY_SIZE)

    if errors:
        print(f"  {errors} lines had errors and were skipped.", file=sys.stderr)

    n_records = len(records_v2)
    out_magic = MAGIC_V3 if has_any_policy else MAGIC
    out_rec_size = RECORD_SIZE_V3 if has_any_policy else RECORD_SIZE

    # Write binary file
    with open(output_path, 'wb') as f:
        # Header
        header = struct.pack(
            HEADER_FMT,
            out_magic,
            n_records,
            MAX_FEATURES,
            DENSE_SIZE,
            TARGET_SIZE,
            out_rec_size,
        )
        f.write(header)
        if has_any_policy:
            for r2, rp in zip(records_v2, records_pol):
                f.write(r2)
                f.write(rp)
        else:
            for r2 in records_v2:
                f.write(r2)

    size_kb = output_path.stat().st_size / 1024
    if verbose:
        print(f"\nWrote {n_records:,} records to {output_path} (format={out_magic.decode()})")
        print(f"Skipped {skipped:,} opening positions (skip_opening={skip_opening})")
        print(f"File size: {size_kb:.1f} KB  ({out_rec_size} bytes/record)")
        if n_records > 0:
            print(f"\nSample record 0:")
            _print_sample(records_v2[0])

    return n_records


def _print_sample(record_bytes: bytes) -> None:
    """Pretty-print a single packed record for verification."""
    unpacked = struct.unpack(RECORD_FMT, record_bytes)
    n_active = unpacked[0]
    features = list(unpacked[1:1 + MAX_FEATURES])[:n_active]
    dense    = list(unpacked[1 + MAX_FEATURES: 1 + MAX_FEATURES + DENSE_SIZE])
    target   = list(unpacked[1 + MAX_FEATURES + DENSE_SIZE: 1 + MAX_FEATURES + DENSE_SIZE + TARGET_SIZE])
    q_target = list(unpacked[1 + MAX_FEATURES + DENSE_SIZE + TARGET_SIZE:])
    
    print(f"  n_active : {n_active}")
    print(f"  features : {features[:8]}{'...' if n_active > 8 else ''}")
    print(f"  dense    : pts={[f'{d:.3f}' for d in dense[:4]]}  "
          f"alive={[int(a) for a in dense[4:8]]}  ply={dense[8]:.3f}")
    print(f"  target   : {target}  (canonical result [self/left/across/right], sum={sum(target)})")
    print(f"  q_target : {[f'{q:.2f}' for q in q_target]} (MCTS Q-values)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Convert Chaturaji selfplay.txt to packed binary dataset"
    )
    parser.add_argument(
        '--input', '-i',
        type=Path,
        default=repo_root / 'engine' / 'selfplay.txt',
        help='Path to selfplay.txt (default: engine/selfplay.txt)',
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path(__file__).parent / 'data' / 'gen0.bin',
        help='Path to output .bin file (default: nnue/data/gen0.bin)',
    )
    parser.add_argument(
        '--skip-opening', '-s',
        type=int,
        default=0,
        metavar='N',
        help='Skip first N positions of each game (default: 0)',
    )
    args = parser.parse_args()

    print(f"Input : {args.input}")
    print(f"Output: {args.output}")
    print(f"Skip opening plies: {args.skip_opening}")

    n = parse_selfplay(args.input, args.output, skip_opening=args.skip_opening)
    print(f"\nDone. {n:,} training positions ready.")


if __name__ == '__main__':
    main()
