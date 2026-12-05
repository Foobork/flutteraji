"""
train.py
~~~~~~~~
Train the ChaturajiNNUE value network on self-play data.

Usage
-----
    cd c:\\vscode\\flutteraji
    nnue\\.venv\\Scripts\\python nnue\\train.py

    # With options:
    nnue\\.venv\\Scripts\\python nnue\\train.py \\
        --data   nnue/data/gen0.bin \\
        --out    nnue/checkpoints/gen0.pt \\
        --epochs 20 \\
        --batch  256 \\
        --lr     1e-3 \\
        --val-split 0.1

Training loop
-------------
  Loss   : cross_entropy(predicted_rank_probs, target_rank_probs)
  Opt    : Adam with cosine-annealing LR schedule
  Device : CPU (AMD GPU, no CUDA/ROCm configured)

Output
------
  nnue/checkpoints/gen0.pt   — best model weights by validation loss
  Training progress printed each epoch.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import SelfplayDataset
from model import ChaturajiNNUE


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def value_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable cross-entropy / KL-divergence loss.
    Computes -(target * log_softmax(logits)).sum(dim=1).mean().
    """
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def policy_loss(
    pol_logits: torch.Tensor,
    pol_target: torch.Tensor,
    pol_mask: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    """
    Masked cross-entropy loss over legal moves.
    Returns (loss, top1_correct, valid_positions).
    """
    has_moves = pol_mask.any(dim=-1) & (pol_target.sum(dim=-1) > 0.0)
    n_valid = int(has_moves.sum().item())
    if n_valid == 0:
        return pol_logits.sum() * 0.0, 0, 0

    vl = pol_logits[has_moves]
    vt = pol_target[has_moves]
    log_p = F.log_softmax(vl, dim=-1)
    loss = -(vt * log_p).sum(dim=-1).mean()

    pred_top1 = vl.argmax(dim=-1)
    tgt_top1  = vt.argmax(dim=-1)
    correct = int((pred_top1 == tgt_top1).sum().item())
    return loss, correct, n_valid


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _warm_start(model: ChaturajiNNUE, init_path: Path) -> None:
    """
    Initialize weights from a previous .pt checkpoint.
    Supports both exact same-architecture warm-starts (v4 -> v4) AND
    cross-version warm-starts (v3 -> v4, copying v3 accumulator into v4's
    shared_accumulator while leaving king-bucket deltas at zero).
    """
    prev = torch.load(init_path, map_location='cpu', weights_only=True)
    cur = model.state_dict()
    copied = []

    for k, v in prev.items():
        if k in cur and cur[k].shape == v.shape:
            cur[k].copy_(v)
            copied.append(k)

    # Cross-version v3 -> v4: transfer v3's 1408x256 accumulator into shared_accumulator
    if (
        'shared_accumulator.weight' in cur
        and 'shared_accumulator.weight' not in prev
        and 'accumulator.weight' in prev
        and prev['accumulator.weight'].shape == cur['shared_accumulator.weight'].shape
    ):
        cur['shared_accumulator.weight'].copy_(prev['accumulator.weight'])
        copied.append('accumulator.weight->shared_accumulator.weight')

    model.load_state_dict(cur)
    print(f"Warm-started from {init_path} ({len(copied)}/{len(cur)} tensors transferred)")


def train(
    data_path:       Path,
    out_path:        Path,
    epochs:          int   = 25,
    batch_size:      int   = 1024,
    lr:              float = 1e-3,
    val_split:       float = 0.05,
    q_weight:        float = 0.10,
    hidden_size:     int   = 32,
    policy_weight:   float = 0.50,
    king_buckets:    int   = 1,
    val_hidden_size: int   = 0,
    init_from:       Path | None = None,
    threads:         int   = 4,
    seed:            int   = 42,
) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Probe dataset header to see dense size and whether policy / move features are available
    probe_ds = SelfplayDataset(data_path, q_weight=q_weight, include_policy=False)
    dense_size    = probe_ds.dense_size
    use_policy    = probe_ds.has_policy and policy_weight > 0.0
    use_mov_feats = use_policy and probe_ds.has_mov_feats
    del probe_ds

    # --- Dataset split ---
    full_ds = SelfplayDataset(data_path, q_weight=q_weight, include_policy=use_policy)
    n_total = len(full_ds)
    n_val   = max(1, int(n_total * val_split))
    n_train = n_total - n_val
    rng = np.random.default_rng(seed)
    all_idx = rng.permutation(n_total)
    train_idx = all_idx[:n_train]
    val_idx   = all_idx[n_train:]

    print(f"Dataset : {n_total:,} positions  "
          f"(train {n_train:,} / val {n_val:,})  format={full_ds.magic.decode()}  dense={dense_size}")
    print(f"Epochs  : {epochs}   Batch: {batch_size}   LR: {lr}   Q-Weight: {q_weight}   "
          f"Hidden: {hidden_size}   ValHid: {val_hidden_size}   Buckets: {king_buckets}   "
          f"PolicyW: {policy_weight if use_policy else 0.0}   "
          f"MovFeats: {use_mov_feats}   Threads: {threads}")
    print(f"Output  : {out_path}\n")

    # --- Model ---
    model = ChaturajiNNUE(
        hidden_size=hidden_size,
        dense_size=dense_size,
        with_policy=use_policy,
        with_mov_feats=use_mov_feats,
        king_buckets=king_buckets,
        val_hidden_size=val_hidden_size,
    )
    if init_from is not None and init_from.exists():
        _warm_start(model, init_from)

    sparse_names = {'accumulator.weight', 'shared_accumulator.weight'}
    sparse_params = [p for name, p in model.named_parameters() if name in sparse_names]
    dense_params  = [p for name, p in model.named_parameters() if name not in sparse_names]

    optimizer = torch.optim.SparseAdam(sparse_params, lr=lr)
    optimizer_dense = torch.optim.Adam(
        dense_params, lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dense, T_max=epochs, eta_min=1e-5)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}  (buckets={king_buckets}, dense={dense_size}, "
          f"val_hid={val_hidden_size}, policy={use_policy}, mov_feats={use_mov_feats})\n")

    # --- Training loop ---
    best_val_loss = float('inf')
    if use_policy:
        header = (f"{'Epoch':>5}  {'TrTotal':>8}  {'TrVal':>7}  {'TrPol':>7}  "
                  f"{'VaTotal':>8}  {'VaVal':>7}  {'VaPol':>7}  {'Top1':>6}  {'LR':>9}  {'Time':>6}")
    else:
        header = f"{'Epoch':>5}  {'Train Loss':>10}  {'Val Loss':>10}  {'LR':>9}  {'Time':>6}"
    print(header)
    print('-' * len(header))

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, epochs))))
        cur_lr = max(cur_lr, 1e-5)
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr

        # Train
        model.train()
        tr_tot_sum = 0.0
        tr_val_sum = 0.0
        tr_pol_sum = 0.0
        train_batches = 0
        for batch in full_ds.iter_batches(
            train_idx, batch_size=batch_size, shuffle=True, rng=rng, king_buckets=king_buckets
        ):
            optimizer.zero_grad()
            optimizer_dense.zero_grad()
            bfeat = batch[-1] if king_buckets > 1 else None
            core = batch[:-1] if king_buckets > 1 else batch
            if use_mov_feats:
                feat, off, den, tgt, mf, mp, mt, mpr, mm, mfe = core
                v_logits, p_logits = model.forward_value_and_policy(
                    feat, off, den, mf, mp, mt, mm, move_feats=mfe, bucketed_indices=bfeat
                )
                v_loss = value_loss(v_logits, tgt)
                p_loss, _, _ = policy_loss(p_logits, mpr, mm)
                loss = v_loss + policy_weight * p_loss
                tr_val_sum += v_loss.item()
                tr_pol_sum += p_loss.item()
            elif use_policy:
                feat, off, den, tgt, mf, mp, mt, mpr, mm = core
                v_logits, p_logits = model.forward_value_and_policy(
                    feat, off, den, mf, mp, mt, mm, bucketed_indices=bfeat
                )
                v_loss = value_loss(v_logits, tgt)
                p_loss, _, _ = policy_loss(p_logits, mpr, mm)
                loss = v_loss + policy_weight * p_loss
                tr_val_sum += v_loss.item()
                tr_pol_sum += p_loss.item()
            else:
                feat, off, den, tgt = core
                logits = model(feat, off, den, return_logits=True, bucketed_indices=bfeat)
                loss = value_loss(logits, tgt)
            loss.backward()
            optimizer.step()
            optimizer_dense.step()
            tr_tot_sum += loss.item()
            train_batches += 1

        # Validate
        model.eval()
        va_tot_sum = 0.0
        va_val_sum = 0.0
        va_pol_sum = 0.0
        va_top1_ok = 0
        va_top1_n  = 0
        val_batches = 0
        with torch.no_grad():
            for batch in full_ds.iter_batches(
                val_idx, batch_size=batch_size, shuffle=False, king_buckets=king_buckets
            ):
                bfeat = batch[-1] if king_buckets > 1 else None
                core = batch[:-1] if king_buckets > 1 else batch
                if use_mov_feats:
                    feat, off, den, tgt, mf, mp, mt, mpr, mm, mfe = core
                    v_logits, p_logits = model.forward_value_and_policy(
                        feat, off, den, mf, mp, mt, mm, move_feats=mfe, bucketed_indices=bfeat
                    )
                    v_loss = value_loss(v_logits, tgt)
                    p_loss, ok, nv = policy_loss(p_logits, mpr, mm)
                    loss = v_loss + policy_weight * p_loss
                    va_val_sum += v_loss.item()
                    va_pol_sum += p_loss.item()
                    va_top1_ok += ok
                    va_top1_n  += nv
                elif use_policy:
                    feat, off, den, tgt, mf, mp, mt, mpr, mm = core
                    v_logits, p_logits = model.forward_value_and_policy(
                        feat, off, den, mf, mp, mt, mm, bucketed_indices=bfeat
                    )
                    v_loss = value_loss(v_logits, tgt)
                    p_loss, ok, nv = policy_loss(p_logits, mpr, mm)
                    loss = v_loss + policy_weight * p_loss
                    va_val_sum += v_loss.item()
                    va_pol_sum += p_loss.item()
                    va_top1_ok += ok
                    va_top1_n  += nv
                else:
                    feat, off, den, tgt = core
                    logits = model(feat, off, den, return_logits=True, bucketed_indices=bfeat)
                    loss = value_loss(logits, tgt)
                va_tot_sum += loss.item()
                val_batches += 1

        scheduler.step()

        avg_tr = tr_tot_sum / max(train_batches, 1)
        avg_va = va_tot_sum / max(val_batches, 1)
        elapsed = time.time() - t0

        improved = ''
        if avg_va < best_val_loss:
            best_val_loss = avg_va
            torch.save(model.state_dict(), out_path)
            improved = ' *'

        if use_policy:
            top1_pct = (100.0 * va_top1_ok / max(va_top1_n, 1))
            print(f"{epoch:>5}  {avg_tr:>8.4f}  {tr_val_sum/max(train_batches,1):>7.4f}  "
                  f"{tr_pol_sum/max(train_batches,1):>7.4f}  "
                  f"{avg_va:>8.4f}  {va_val_sum/max(val_batches,1):>7.4f}  "
                  f"{va_pol_sum/max(val_batches,1):>7.4f}  {top1_pct:>5.1f}%  "
                  f"{cur_lr:>9.2e}  {elapsed:>5.1f}s{improved}")
        else:
            print(f"{epoch:>5}  {avg_tr:>10.4f}  {avg_va:>10.4f}  "
                  f"{cur_lr:>9.2e}  {elapsed:>5.1f}s{improved}")

    print(f"\nBest val loss: {best_val_loss:.4f}")
    print(f"Saved to: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChaturajiNNUE")
    parser.add_argument('--data',          type=Path,  default=Path('nnue/data/merged_replay.bin'))
    parser.add_argument('--out',           type=Path,  default=Path('nnue/checkpoints/gen10.pt'))
    parser.add_argument('--epochs',        type=int,   default=25)
    parser.add_argument('--batch',         type=int,   default=1024)
    parser.add_argument('--lr',            type=float, default=1e-3)
    parser.add_argument('--val-split',     type=float, default=0.05)
    parser.add_argument('--q-weight',      type=float, default=0.10, help='Weight for MCTS Q-values (0.0=Result, 1.0=Q)')
    parser.add_argument('--hidden',        type=int,   default=32,   help='Hidden layer width (default: 32, max: 256)')
    parser.add_argument('--val-hidden',    type=int,   default=0,    help='Dedicated value 2nd hidden layer width (0=v1-v3, 64=v4)')
    parser.add_argument('--king-buckets',  type=int,   default=1,    help='King quadrant buckets (1=v1-v3, 4=v4)')
    parser.add_argument('--init-from',     type=Path,  default=None, help='Optional .pt checkpoint to warm-start from')
    parser.add_argument('--policy-weight', type=float, default=0.50, help='Policy cross-entropy loss weight (0 disables)')
    parser.add_argument('--threads',       type=int,   default=4)
    parser.add_argument('--seed',          type=int,   default=42)
    args = parser.parse_args()

    train(
        data_path       = args.data,
        out_path        = args.out,
        epochs          = args.epochs,
        batch_size      = args.batch,
        lr              = args.lr,
        val_split       = args.val_split,
        q_weight        = args.q_weight,
        hidden_size     = args.hidden,
        policy_weight   = args.policy_weight,
        king_buckets    = args.king_buckets,
        val_hidden_size = args.val_hidden,
        init_from       = args.init_from,
        threads         = args.threads,
        seed            = args.seed,
    )


if __name__ == '__main__':
    main()
