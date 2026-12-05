"""
dataset.py
~~~~~~~~~~
PyTorch Dataset and DataLoader for the packed Chaturaji binary dataset
produced by parse_selfplay.py.

Usage
-----
    from dataset import SelfplayDataset
    from torch.utils.data import DataLoader

    ds     = SelfplayDataset('nnue/data/gen0.bin')
    loader = DataLoader(ds, batch_size=256, shuffle=True,
                        collate_fn=SelfplayDataset.collate)

    for feature_indices, offsets, dense, target in loader:
        output = model(feature_indices, offsets, dense)
        loss   = criterion(output, target)
        ...

Batch tensors
-------------
    feature_indices : LongTensor (total_active_features,)
        Concatenated active feature indices for all positions in the batch.
    offsets         : LongTensor (batch_size,)
        Start position of each sample's features in feature_indices.
        Compatible with nn.EmbeddingBag.
    dense           : FloatTensor (batch_size, 9)
        Normalised game-state features.
    target          : FloatTensor (batch_size, 4)
        Rank probability targets (normalised so each row sums to 1).
        Derived from raw rank points [6/4/2/0] by dividing by their sum (=12).
"""

from __future__ import annotations

import struct
import mmap
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Import binary format constants from parse_selfplay
import sys
sys.path.insert(0, str(Path(__file__).parent))
from parse_selfplay import (
    MAGIC, MAGIC_V3, MAGIC_V4, HEADER_FMT, HEADER_SIZE,
    RECORD_FMT, RECORD_SIZE,
    POLICY_FMT, POLICY_SIZE, RECORD_SIZE_V3,
    RECORD_FMT_V4_BASE, RECORD_SIZE_V4_BASE, RECORD_SIZE_V4,
    MAX_FEATURES, DENSE_SIZE, DENSE_SIZE_V3, TARGET_SIZE, MAX_POLICY_MOVES,
)
from features import unpack_mov_bits_array, king_buckets_from_batch, FEATURE_SIZE

# Structured NumPy dtypes matching parse_selfplay.py binary record layouts
_DTYPE_CHT2 = np.dtype([
    ('n_active', '<u2'),
    ('features', '<u2', (MAX_FEATURES,)),
    ('dense',    '<f4', (DENSE_SIZE,)),
    ('target',   'u1',  (TARGET_SIZE,)),
    ('q_target', '<f4', (TARGET_SIZE,)),
])
_DTYPE_CHT3 = np.dtype(_DTYPE_CHT2.descr + [
    ('n_pol',    '<u2'),
    ('m_from',   'u1',  (MAX_POLICY_MOVES,)),
    ('m_pto',    '<u2', (MAX_POLICY_MOVES,)),
    ('m_tac',    'u1',  (MAX_POLICY_MOVES,)),
    ('m_prob',   '<u2', (MAX_POLICY_MOVES,)),
])
_DTYPE_CHT4 = np.dtype([
    ('n_active', '<u2'),
    ('features', '<u2', (MAX_FEATURES,)),
    ('dense',    '<f4', (DENSE_SIZE_V3,)),
    ('target',   'u1',  (TARGET_SIZE,)),
    ('q_target', '<f4', (TARGET_SIZE,)),
    ('n_pol',    '<u2'),
    ('m_from',   'u1',  (MAX_POLICY_MOVES,)),
    ('m_pto',    '<u2', (MAX_POLICY_MOVES,)),
    ('m_tac',    'u1',  (MAX_POLICY_MOVES,)),
    ('m_prob',   '<u2', (MAX_POLICY_MOVES,)),
    ('m_bits',   '<u2', (MAX_POLICY_MOVES,)),
])
_FEAT_ARANGE = np.arange(MAX_FEATURES, dtype=np.uint16)[None, :]
_POL_ARANGE  = np.arange(MAX_POLICY_MOVES, dtype=np.uint16)[None, :]

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SelfplayDataset(Dataset):
    """
    Memory-mapped binary dataset of Chaturaji self-play positions (CHT2, CHT3, or CHT4).

    When include_policy=False (default):
        returns (indices: list[int], dense: np.ndarray[9|20], target: np.ndarray[4])
    When include_policy=True and format is CHT3:
        returns (indices, dense, target, m_from, m_pto, m_tac, m_prob, m_mask)
    When include_policy=True and format is CHT4:
        returns (indices, dense, target, m_from, m_pto, m_tac, m_prob, m_mask, m_feats)
    """

    def __init__(
        self,
        bin_path: str | Path,
        q_weight: float = 0.0,
        include_policy: bool = False,
    ) -> None:
        self.path = Path(bin_path)
        self.q_weight = q_weight
        self.include_policy = include_policy

        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")

        with open(self.path, 'rb') as f:
            header_bytes = f.read(HEADER_SIZE)

        magic, n_records, max_features, dense_size, target_size, record_size = \
            struct.unpack(HEADER_FMT, header_bytes)

        if magic == MAGIC:
            if record_size != RECORD_SIZE:
                raise ValueError(
                    f"Record size mismatch: file has {record_size}, "
                    f"code expects {RECORD_SIZE}"
                )
            self.has_policy = False
            self.has_mov_feats = False
            self._base_fmt = RECORD_FMT
            self._base_size = RECORD_SIZE
        elif magic == MAGIC_V3:
            if record_size != RECORD_SIZE_V3:
                raise ValueError(
                    f"Record size mismatch: file has {record_size}, "
                    f"code expects {RECORD_SIZE_V3}"
                )
            self.has_policy = True
            self.has_mov_feats = False
            self._base_fmt = RECORD_FMT
            self._base_size = RECORD_SIZE
        elif magic == MAGIC_V4:
            if record_size != RECORD_SIZE_V4 or dense_size != DENSE_SIZE_V3:
                raise ValueError(
                    f"CHT4 mismatch: file has rec_size={record_size}, dense={dense_size}, "
                    f"expected rec_size={RECORD_SIZE_V4}, dense={DENSE_SIZE_V3}"
                )
            self.has_policy = True
            self.has_mov_feats = True
            self._base_fmt = RECORD_FMT_V4_BASE
            self._base_size = RECORD_SIZE_V4_BASE
        else:
            raise ValueError(
                f"Bad magic bytes: {magic!r}, expected {MAGIC!r}, {MAGIC_V3!r}, or {MAGIC_V4!r}"
            )

        if self.include_policy and not self.has_policy:
            raise ValueError(f"Dataset {self.path} is {magic!r} and does not contain policy targets")

        self.magic        = magic
        self.dense_size   = dense_size
        self.record_size  = record_size
        self.n_records    = n_records
        self.max_features = max_features
        self._dtype = (
            _DTYPE_CHT4 if magic == MAGIC_V4
            else (_DTYPE_CHT3 if magic == MAGIC_V3 else _DTYPE_CHT2)
        )
        self._file = open(self.path, 'rb')
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._arr  = np.frombuffer(
            self._mmap, dtype=self._dtype, count=self.n_records, offset=HEADER_SIZE
        )

    def iter_batches(
        self,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool = False,
        rng: Optional[np.random.Generator] = None,
        king_buckets: int = 1,
    ):
        """
        High-throughput vectorized batch iterator directly over the memory-mapped
        structured array (eliminates per-sample Python __getitem__/collate overhead).
        When king_buckets > 1, appends `t_bfeat` (bucket-offset sparse feature
        indices) as the final element of each yielded tuple.
        """
        if shuffle:
            if rng is None:
                rng = np.random.default_rng()
            order = rng.permutation(indices)
        else:
            order = indices

        arr = self._arr
        qw = float(self.q_weight)
        inv_res = np.float32((1.0 - qw) / 12.0)
        inv_q   = np.float32(qw / 12.0)
        inv_u16 = np.float32(1.0 / 65535.0)
        n = len(order)

        for start in range(0, n, batch_size):
            batch_idx = order[start: start + batch_size]
            chunk = arr[batch_idx]

            n_act = chunk['n_active']
            fmask = _FEAT_ARANGE < n_act[:, None]
            flat_feat = chunk['features'][fmask].astype(np.int64, copy=False)
            offsets = np.empty(len(batch_idx), dtype=np.int64)
            offsets[0] = 0
            if len(batch_idx) > 1:
                np.cumsum(n_act[:-1], dtype=np.int64, out=offsets[1:])

            t_bfeat = None
            if king_buckets > 1:
                buckets = king_buckets_from_batch(chunk['features'], n_act)
                bucket_shifts = np.repeat(buckets * FEATURE_SIZE, n_act)
                t_bfeat = torch.from_numpy(flat_feat + bucket_shifts)

            dense = np.array(chunk['dense'], dtype=np.float32, copy=True)
            target = (
                chunk['target'].astype(np.float32) * inv_res
                + chunk['q_target'].astype(np.float32) * inv_q
            )

            t_feat = torch.from_numpy(flat_feat)
            t_off  = torch.from_numpy(offsets)
            t_den  = torch.from_numpy(dense)
            t_tgt  = torch.from_numpy(target)

            if not self.include_policy:
                if t_bfeat is not None:
                    yield t_feat, t_off, t_den, t_tgt, t_bfeat
                else:
                    yield t_feat, t_off, t_den, t_tgt
                continue

            n_pol = chunk['n_pol']
            pmask = _POL_ARANGE < n_pol[:, None]
            m_from = chunk['m_from'].astype(np.int64)
            m_pto  = chunk['m_pto'].astype(np.int64)
            m_tac  = chunk['m_tac'].astype(np.int64)
            m_prob = chunk['m_prob'].astype(np.float32) * inv_u16
            m_prob *= pmask
            p_sum = m_prob.sum(axis=1, keepdims=True)
            np.divide(m_prob, np.where(p_sum > 0.0, p_sum, 1.0), out=m_prob)

            if not self.has_mov_feats:
                out = (
                    t_feat, t_off, t_den, t_tgt,
                    torch.from_numpy(m_from),
                    torch.from_numpy(m_pto),
                    torch.from_numpy(m_tac),
                    torch.from_numpy(m_prob),
                    torch.from_numpy(pmask),
                )
                yield (*out, t_bfeat) if t_bfeat is not None else out
            else:
                m_feats = unpack_mov_bits_array(chunk['m_bits'])
                out = (
                    t_feat, t_off, t_den, t_tgt,
                    torch.from_numpy(m_from),
                    torch.from_numpy(m_pto),
                    torch.from_numpy(m_tac),
                    torch.from_numpy(m_prob),
                    torch.from_numpy(pmask),
                    torch.from_numpy(m_feats),
                )
                yield (*out, t_bfeat) if t_bfeat is not None else out

    def __len__(self) -> int:
        return self.n_records

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self.n_records:
            raise IndexError(f"Index {idx} out of range [0, {self.n_records})")

        offset = HEADER_SIZE + idx * self.record_size
        base_bytes = self._mmap[offset: offset + self._base_size]
        unpacked = struct.unpack(self._base_fmt, base_bytes)

        d_size = self.dense_size
        n_active = unpacked[0]
        features = list(unpacked[1: 1 + MAX_FEATURES])[:n_active]
        dense    = np.array(unpacked[1 + MAX_FEATURES: 1 + MAX_FEATURES + d_size],
                            dtype=np.float32)

        # Result target (canonical rank points [6/4/2/0])
        raw_res = np.array(unpacked[1 + MAX_FEATURES + d_size: 1 + MAX_FEATURES + d_size + TARGET_SIZE],
                           dtype=np.float32)
        res_target = raw_res / 12.0

        # Q target (MCTS evaluations)
        raw_q = np.array(unpacked[1 + MAX_FEATURES + d_size + TARGET_SIZE:],
                         dtype=np.float32)
        q_target = raw_q / 12.0

        # Blend targets
        target = (1.0 - self.q_weight) * res_target + self.q_weight * q_target

        if not self.include_policy:
            return features, dense, target

        pol_off = offset + self._base_size
        n_pol = struct.unpack_from('<H', self._mmap, pol_off)[0]
        p_off = pol_off + 2
        m_from = np.frombuffer(self._mmap, dtype='<u1', count=MAX_POLICY_MOVES, offset=p_off).astype(np.int64)
        p_off += MAX_POLICY_MOVES
        m_pto  = np.frombuffer(self._mmap, dtype='<u2', count=MAX_POLICY_MOVES, offset=p_off).astype(np.int64)
        p_off += MAX_POLICY_MOVES * 2
        m_tac  = np.frombuffer(self._mmap, dtype='<u1', count=MAX_POLICY_MOVES, offset=p_off).astype(np.int64)
        p_off += MAX_POLICY_MOVES
        m_prob = np.frombuffer(self._mmap, dtype='<u2', count=MAX_POLICY_MOVES, offset=p_off).astype(np.float32) / 65535.0
        p_off += MAX_POLICY_MOVES * 2
        p_sum = float(m_prob[:n_pol].sum()) if n_pol > 0 else 0.0
        if p_sum > 0.0:
            m_prob[:n_pol] /= p_sum
        m_mask = np.zeros(MAX_POLICY_MOVES, dtype=np.bool_)
        if n_pol > 0:
            m_mask[:n_pol] = True

        if not self.has_mov_feats:
            return features, dense, target, m_from, m_pto, m_tac, m_prob, m_mask

        m_bits = np.frombuffer(self._mmap, dtype='<u2', count=MAX_POLICY_MOVES, offset=p_off)
        m_feats = unpack_mov_bits_array(m_bits)
        return features, dense, target, m_from, m_pto, m_tac, m_prob, m_mask, m_feats

    def __del__(self) -> None:
        try:
            if hasattr(self, '_mmap') and self._mmap:
                self._mmap.close()
            if hasattr(self, '_file') and self._file:
                self._file.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Collate function for DataLoader
    # ------------------------------------------------------------------
    @staticmethod
    def collate(
        batch: list[tuple[list[int], np.ndarray, np.ndarray]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collate a batch of (indices, dense, target) tuples into tensors
        compatible with ChaturajiNNUE.forward().

        Returns:
            feature_indices : LongTensor  (total_features,)
            offsets         : LongTensor  (batch_size,)
            dense           : FloatTensor (batch_size, 9)
            target          : FloatTensor (batch_size, 4)
        """
        all_indices: list[int] = []
        offsets:     list[int] = []
        dense_rows:  list[np.ndarray] = []
        target_rows: list[np.ndarray] = []

        for indices, dense, target in batch:
            offsets.append(len(all_indices))
            all_indices.extend(indices)
            dense_rows.append(dense)
            target_rows.append(target)

        return (
            torch.tensor(all_indices, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            torch.tensor(np.stack(dense_rows), dtype=torch.float32),
            torch.tensor(np.stack(target_rows), dtype=torch.float32),
        )

    @staticmethod
    def collate_policy(batch):
        """Collate CHT3 (indices, dense, target, m_from, m_pto, m_tac, m_prob, m_mask) tuples."""
        all_indices: list[int] = []
        offsets:     list[int] = []
        dense_rows:  list[np.ndarray] = []
        target_rows: list[np.ndarray] = []
        from_rows:   list[np.ndarray] = []
        pto_rows:    list[np.ndarray] = []
        tac_rows:    list[np.ndarray] = []
        prob_rows:   list[np.ndarray] = []
        mask_rows:   list[np.ndarray] = []

        for indices, dense, target, mf, mp, mt, mpr, mm in batch:
            offsets.append(len(all_indices))
            all_indices.extend(indices)
            dense_rows.append(dense)
            target_rows.append(target)
            from_rows.append(mf)
            pto_rows.append(mp)
            tac_rows.append(mt)
            prob_rows.append(mpr)
            mask_rows.append(mm)

        return (
            torch.tensor(all_indices, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            torch.tensor(np.stack(dense_rows), dtype=torch.float32),
            torch.tensor(np.stack(target_rows), dtype=torch.float32),
            torch.tensor(np.stack(from_rows), dtype=torch.long),
            torch.tensor(np.stack(pto_rows), dtype=torch.long),
            torch.tensor(np.stack(tac_rows), dtype=torch.long),
            torch.tensor(np.stack(prob_rows), dtype=torch.float32),
            torch.tensor(np.stack(mask_rows), dtype=torch.bool),
        )

    @staticmethod
    def collate_policy_v3(batch):
        """Collate CHT4 (..., m_mask, m_feats[64, 10]) tuples."""
        all_indices: list[int] = []
        offsets:     list[int] = []
        dense_rows:  list[np.ndarray] = []
        target_rows: list[np.ndarray] = []
        from_rows:   list[np.ndarray] = []
        pto_rows:    list[np.ndarray] = []
        tac_rows:    list[np.ndarray] = []
        prob_rows:   list[np.ndarray] = []
        mask_rows:   list[np.ndarray] = []
        feat_rows:   list[np.ndarray] = []

        for indices, dense, target, mf, mp, mt, mpr, mm, mfe in batch:
            offsets.append(len(all_indices))
            all_indices.extend(indices)
            dense_rows.append(dense)
            target_rows.append(target)
            from_rows.append(mf)
            pto_rows.append(mp)
            tac_rows.append(mt)
            prob_rows.append(mpr)
            mask_rows.append(mm)
            feat_rows.append(mfe)

        return (
            torch.tensor(all_indices, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            torch.tensor(np.stack(dense_rows), dtype=torch.float32),
            torch.tensor(np.stack(target_rows), dtype=torch.float32),
            torch.tensor(np.stack(from_rows), dtype=torch.long),
            torch.tensor(np.stack(pto_rows), dtype=torch.long),
            torch.tensor(np.stack(tac_rows), dtype=torch.long),
            torch.tensor(np.stack(prob_rows), dtype=torch.float32),
            torch.tensor(np.stack(mask_rows), dtype=torch.bool),
            torch.tensor(np.stack(feat_rows), dtype=torch.float32),
        )

    # ------------------------------------------------------------------
    # Convenience: build a DataLoader
    # ------------------------------------------------------------------
    @classmethod
    def make_loader(
        cls,
        bin_path: str | Path,
        batch_size: int = 256,
        shuffle: bool = True,
        num_workers: int = 0,
    ) -> DataLoader:
        ds = cls(bin_path)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=cls.collate,
            num_workers=num_workers,
        )

    # ------------------------------------------------------------------
    # Dataset statistics
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Compute summary statistics over the entire dataset."""
        rank_counts: dict[tuple, int] = {}
        total_features = 0
        alive_counts   = np.zeros(4)

        for i in range(self.n_records):
            indices, dense, target = self[i]
            total_features += len(indices)
            alive_counts   += dense[4:8]
            key = tuple((target * 12).astype(int).tolist())
            rank_counts[key] = rank_counts.get(key, 0) + 1

        return {
            'n_records':          self.n_records,
            'avg_features':       total_features / self.n_records,
            'avg_alive_players':  float(alive_counts.sum() / self.n_records),
            'top_rank_outcomes':  sorted(rank_counts.items(), key=lambda x: -x[1])[:5],
        }


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys
    bin_path = Path(__file__).parent / 'data' / 'gen0.bin'
    if len(sys.argv) > 1:
        bin_path = Path(sys.argv[1])

    print(f"Loading dataset: {bin_path}")
    ds = SelfplayDataset(bin_path)
    print(f"Records: {len(ds):,}")

    # Sample first item
    idx0, dense0, target0 = ds[0]
    print(f"\nItem 0:")
    print(f"  n_active features : {len(idx0)}")
    print(f"  dense             : {dense0}")
    print(f"  target (probs)    : {target0}  sum={target0.sum():.4f}")

    # One batch via DataLoader
    loader = SelfplayDataset.make_loader(bin_path, batch_size=4, shuffle=False)
    feat, off, den, tgt = next(iter(loader))
    print(f"\nBatch of 4:")
    print(f"  feature_indices shape : {feat.shape}")
    print(f"  offsets               : {off.tolist()}")
    print(f"  dense shape           : {den.shape}")
    print(f"  target shape          : {tgt.shape}")
    print(f"  target row sums       : {tgt.sum(dim=1).tolist()}")

    # Stats
    print("\nDataset statistics:")
    s = ds.stats()
    for k, v in s.items():
        print(f"  {k}: {v}")
