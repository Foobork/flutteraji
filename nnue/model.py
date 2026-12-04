"""
model.py
~~~~~~~~
ChaturajiNNUE — a value network for 4-player Chaturaji MCTS.

Architecture:
    Sparse accumulator (EmbeddingBag, 1,408 → 256) + ClippedReLU
    Dense bypass          (9 floats: points + alive + ply)
    Concatenate           [256 + 9 = 265]
    Hidden layer          (265 → 32) + ClippedReLU
    Value head            (32 → 4) + softmax

Output: probability distribution over rank outcomes [self, left, across, right]
        (trained against the 6/4/2/0 rank-point target, normalised to sum=1).

Note on EmbeddingBag vs a plain Linear layer:
    During training, EmbeddingBag(mode='sum') is mathematically equivalent to
    a one-hot sparse matrix × weight matrix.  It is far more memory-efficient
    for sparse inputs (~16-32 active out of 1,408).  During C++ inference the
    same matrix is used incrementally (add/subtract columns on make/unmake).
"""

from __future__ import annotations
import torch
import torch.nn as nn
from features import (
    FEATURE_SIZE, DENSE_SIZE,
    POL_FROM_SIZE, POL_PTO_SIZE, POL_TAC_SIZE, POL_MOV_FEATS,
)


class ChaturajiNNUE(nn.Module):
    """
    NNUE value (+ optional policy + optional v3 tactical move features) network for Chaturaji.

    Forward signature:
        feature_indices : LongTensor (total_active_features,)
            Concatenated active feature indices for all positions in the batch.
        offsets         : LongTensor (batch_size,)
            Start position of each sample's features in `feature_indices`.
        dense           : FloatTensor (batch_size, dense_size)
            9 (v1/v2) or 20 (v3) dense features per position.

    Returns:
        FloatTensor (batch_size, 4)  — rank probabilities, summing to 1 per row.
    """

    ACCUMULATOR_SIZE = 256
    HIDDEN_SIZE      = 32
    OUTPUT_SIZE      = 4   # one value per player (in canonical [self,left,across,right] order)

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        dense_size: int = DENSE_SIZE,
        with_policy: bool = False,
        with_mov_feats: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size    = int(hidden_size)
        self.dense_size     = int(dense_size)
        self.with_policy    = bool(with_policy)
        self.with_mov_feats = bool(with_mov_feats)

        # Sparse accumulator layer.
        self.accumulator = nn.EmbeddingBag(
            num_embeddings=FEATURE_SIZE,
            embedding_dim=self.ACCUMULATOR_SIZE,
            mode='sum',
            sparse=True,
        )
        self.acc_bias = nn.Parameter(torch.zeros(self.ACCUMULATOR_SIZE))

        # Hidden layer: concatenated [accumulator(256) + dense(9|20)] → hidden_size
        self.hidden = nn.Linear(
            self.ACCUMULATOR_SIZE + self.dense_size,
            self.hidden_size,
        )

        # Value head: hidden_size → 4
        self.value_head = nn.Linear(self.hidden_size, self.OUTPUT_SIZE)

        # Optional factorized Policy head (NNUE v2 & v3)
        if self.with_policy:
            self.pol_from = nn.Linear(self.hidden_size, POL_FROM_SIZE)
            self.pol_pto  = nn.Linear(self.hidden_size, POL_PTO_SIZE)
            self.pol_tac  = nn.Linear(self.hidden_size, POL_TAC_SIZE)
            if self.with_mov_feats:
                self.pol_mov = nn.Linear(self.hidden_size, POL_MOV_FEATS)

        # Weight initialisation: small uniform for accumulator, default for linear layers
        nn.init.uniform_(self.accumulator.weight, -0.01, 0.01)

    # ------------------------------------------------------------------
    # Trunk & Forward
    # ------------------------------------------------------------------
    def forward_trunk(
        self,
        feature_indices: torch.Tensor,
        offsets: torch.Tensor,
        dense: torch.Tensor,
    ) -> torch.Tensor:
        acc = self.accumulator(feature_indices, offsets) + self.acc_bias
        acc = torch.clamp(acc, 0.0, 1.0)
        x = torch.cat([acc, dense], dim=1)
        return torch.clamp(self.hidden(x), 0.0, 1.0)

    def forward(
        self,
        feature_indices: torch.Tensor,  # (total_features,) LongTensor
        offsets: torch.Tensor,           # (batch_size,)    LongTensor
        dense: torch.Tensor,             # (batch_size, D)  FloatTensor
        return_logits: bool = False,
    ) -> torch.Tensor:                   # (batch_size, 4)  FloatTensor
        h = self.forward_trunk(feature_indices, offsets, dense)
        logits = self.value_head(h)
        if return_logits:
            return logits
        return torch.softmax(logits, dim=1)

    def forward_value_and_policy(
        self,
        feature_indices: torch.Tensor,  # (total_features,)
        offsets: torch.Tensor,           # (B,)
        dense: torch.Tensor,             # (B, D)
        move_from: torch.Tensor,         # (B, M) LongTensor 0..63
        move_pto: torch.Tensor,          # (B, M) LongTensor 0..319
        move_tac: torch.Tensor,          # (B, M) LongTensor 0..15
        move_mask: torch.Tensor,         # (B, M) BoolTensor
        move_feats: torch.Tensor | None = None,  # (B, M, 10) FloatTensor (v3)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (value_logits [B, 4], masked_policy_logits [B, M])."""
        if not self.with_policy:
            raise RuntimeError("Model was constructed with with_policy=False")
        h = self.forward_trunk(feature_indices, offsets, dense)
        val_logits = self.value_head(h)

        from_all = self.pol_from(h)  # (B, 64)
        pto_all  = self.pol_pto(h)   # (B, 320)
        tac_all  = self.pol_tac(h)   # (B, 16)

        pol_logits = (
            from_all.gather(1, move_from)
            + pto_all.gather(1, move_pto)
            + tac_all.gather(1, move_tac)
        )
        if self.with_mov_feats:
            if move_feats is None:
                raise RuntimeError("move_feats required when with_mov_feats=True")
            mov_coeff = self.pol_mov(h)  # (B, 10)
            pol_logits = pol_logits + (move_feats * mov_coeff.unsqueeze(1)).sum(dim=-1)

        pol_logits = pol_logits.masked_fill(~move_mask, -1e9)
        return val_logits, pol_logits

    @torch.no_grad()
    def evaluate_value_and_policy(
        self,
        feature_indices: list[int],
        dense_np,
        encoded_moves: list[tuple[int, int, int]],
        move_feats_np=None,
    ) -> tuple[list[float], list[float]]:
        """Single-position inference returning (value_probs[4], policy_priors[M])."""
        t_idx = torch.tensor(feature_indices, dtype=torch.long)
        t_off = torch.zeros(1, dtype=torch.long)
        t_den = torch.tensor(dense_np, dtype=torch.float32).unsqueeze(0)
        if not encoded_moves:
            val_probs = self(t_idx, t_off, t_den).squeeze(0).tolist()
            return val_probs, []
        mf = torch.tensor([[m[0] for m in encoded_moves]], dtype=torch.long)
        mp = torch.tensor([[m[1] for m in encoded_moves]], dtype=torch.long)
        mt = torch.tensor([[m[2] for m in encoded_moves]], dtype=torch.long)
        mm = torch.ones((1, len(encoded_moves)), dtype=torch.bool)
        mfe = (
            torch.tensor(move_feats_np, dtype=torch.float32).unsqueeze(0)
            if move_feats_np is not None else None
        )
        val_logits, pol_logits = self.forward_value_and_policy(
            t_idx, t_off, t_den, mf, mp, mt, mm, move_feats=mfe
        )
        return (
            torch.softmax(val_logits, dim=-1).squeeze(0).tolist(),
            torch.softmax(pol_logits, dim=-1).squeeze(0).tolist(),
        )

    # ------------------------------------------------------------------
    # Convenience: single-position inference (no batching)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(
        self,
        feature_indices: list[int],
        dense_np,
    ) -> list[float]:
        """
        Evaluate a single position. Returns 4 rank probabilities.

        Args:
            feature_indices: list of active feature indices (from features.encode())
            dense_np:        numpy array of shape (9,) from features.encode()
        """
        import numpy as np
        t_idx = torch.tensor(feature_indices, dtype=torch.long)
        t_off = torch.zeros(1, dtype=torch.long)
        t_den = torch.tensor(dense_np, dtype=torch.float32).unsqueeze(0)
        probs = self(t_idx, t_off, t_den)
        return probs.squeeze(0).tolist()
