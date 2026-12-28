"""Vectorized Old-vs-New candidate-level L2-regularized gated meta-fusion fitter for 5-fold OOF CV (<0.3s/fold)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def fit_old_new_gated_oof_fold(
    z_mat: np.ndarray,
    logp_mat: np.ndarray,
    is_old_flat: np.ndarray,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    cand_indptr: np.ndarray,
    gold_idx: np.ndarray,
    init_w: np.ndarray,
) -> np.ndarray:
    """Fits separate L2-regularized old-candidate vs new-candidate weights on `train_rows` via padded batch softmax NLL."""
    n_m = z_mat.shape[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_all = (0.55 * logp_mat + 0.45 * z_mat).astype(np.float32)

    n_tr = len(train_rows)
    starts = cand_indptr[train_rows]
    ends = cand_indptr[train_rows + 1]
    max_c = int((ends - starts).max()) if n_tr > 0 else 1

    pad_feat = np.zeros((n_tr, max_c, n_m), dtype=np.float32)
    pad_old = np.zeros((n_tr, max_c), dtype=np.float32)
    pad_valid = np.zeros((n_tr, max_c), dtype=np.bool_)
    g_tr = gold_idx[train_rows].astype(np.int64)

    for i, (cs, ce) in enumerate(zip(starts.tolist(), ends.tolist())):
        cl = ce - cs
        pad_feat[i, :cl] = feat_all[:, cs:ce].T
        pad_old[i, :cl] = is_old_flat[cs:ce].astype(np.float32)
        pad_valid[i, :cl] = True

    feat_t = torch.from_numpy(pad_feat).to(dev)
    old_t = torch.from_numpy(pad_old).to(dev)
    valid_t = torch.from_numpy(pad_valid).to(dev)
    gold_t = torch.from_numpy(g_tr).to(dev)
    b_idx = torch.arange(n_tr, device=dev)
    init_t = torch.tensor(init_w, dtype=torch.float32, device=dev)

    w_new = torch.tensor(np.log(np.maximum(init_w, 1e-3)), dtype=torch.float32, device=dev, requires_grad=True)
    w_old = torch.tensor(np.log(np.maximum(init_w, 1e-3)), dtype=torch.float32, device=dev, requires_grad=True)
    tau = torch.tensor(0.0, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([w_new, w_old, tau], lr=0.05)

    for _ in range(60):
        opt.zero_grad()
        pn, po = F.softmax(w_new, dim=0), F.softmax(w_old, dim=0)
        scale = F.softplus(tau) + 0.5
        sc_new = scale * torch.matmul(feat_t, pn)
        sc_old = scale * torch.matmul(feat_t, po)
        sc = old_t * sc_old + (1.0 - old_t) * sc_new
        sc_masked = torch.where(valid_t, sc, torch.full_like(sc, -1e9))
        lp = F.log_softmax(sc_masked, dim=-1)
        nll = -lp[b_idx, gold_t].mean()
        reg = 0.25 * ((pn - init_t).square().sum() + (po - init_t).square().sum())
        (nll + reg).backward()
        opt.step()

    with torch.no_grad():
        pn = F.softmax(w_new, dim=0).cpu().numpy()
        po = F.softmax(w_old, dim=0).cpu().numpy()
    val_out = np.zeros(int(cand_indptr[-1]), dtype=np.float64)
    for r in val_rows.tolist():
        cs, ce = int(cand_indptr[r]), int(cand_indptr[r + 1])
        seg_f = feat_all[:, cs:ce]
        seg_o = is_old_flat[cs:ce].astype(np.float64)
        val_out[cs:ce] = seg_o * (po @ seg_f) + (1.0 - seg_o) * (pn @ seg_f)
    return val_out
