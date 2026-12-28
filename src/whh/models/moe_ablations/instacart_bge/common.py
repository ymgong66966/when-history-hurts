# Shared architecture & evaluation contract for english_bench/build/v2 .
# Ported from scale_v10/code/common_v10.py's SymmetricLogitSpaceMoEHead, re-indexed for the 18-d
# Instacart feature vector (see stage0_build_cache_english.py for the exact feature layout):
#   0=is_old(exact repurchase) 1=is_old(same-category) 2=log personal repurchase count
#   3=log personal category count 4=log total purchase frequency 5=last-category match
#   6=e5 cos(query,candidate) 7=log train-prior pop 8/9=LOUO causal item impr/purchase(log)
#   10=LOUO item purchase rate 11/12=LOUO causal (query,item) impr/purchase(log)
#   13=LOUO (query,item) purchase rate 14/15=order-gap recency decay(item/cat)
#   16/17=e5 title-cos vs recent-5/top-frequency purchase history
# STRICTLY locked dev5000 ONLY (5,000 sessions from english_bench/build/v2/dev5000_session_ids.json's
# "dev5000" key). NEVER touch dev_holdout (20,384) or test (24,873). NEVER read items.parquet's
# product_key. NEVER feed sessions.parquet's cls/trap/n_positives_in_memory/n_old_in_candidates into
# model features or gates -- those are eval-only labels, already kept out of feats_flat at Stage-0.
import collections, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# This dataset has no click signal and no "reclick"/"new_in_clicked_category" classes (Instacart is
# purchase-only baskets); summarize_dev5000 skips any slice with zero members, so listing them is
# harmless and keeps the reporting shape compatible with scale_v10's tooling.
ALL_SLICES = (
    'ALL', 'TRAP', 'repurchase', 'reclick', 'new_category',
    'new_in_bought_category', 'new_in_clicked_category', 'no_history',
)

# History-derived feature columns (zeroed for the no-hist arm). Note 0/1 (is_old flags) are included
# because they are themselves derived from purchase history -- zeroing them is what makes the shared
# head's old/new gating branch never fire for this arm, which is the intended "no personalization,
# pure population + query signal" behavior, not an accident.
HIST_COLS = (0, 1, 2, 3, 4, 5, 14, 15, 16, 17)
E5_COL = 6  # e5 cos(query, candidate) -- stands in for scale_v10's feats[:,34]
HIST_SIM_COL = 16  # recent-5 purchase-history title e5-cos -- stands in for scale_v10's feats[:,37]
QI_RATE_COL = 13  # LOUO (query,item) purchase rate -- stands in for scale_v10's feats[:,30]
PURCHASE_FREQ_COL = 4  # log total purchase frequency (constant within a session) -- for feats[0,16] analog


def zero_history_cols(feats):
    """feats: (N, 18) tensor or ndarray. Returns a copy with HIST_COLS zeroed (no-hist arm)."""
    out = feats.clone() if torch.is_tensor(feats) else feats.copy()
    for c in HIST_COLS:
        out[:, c] = 0
    return out


def cgroup_mem_gb():
    import os
    for p in ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'):
        if os.path.exists(p):
            try:
                return round(int(open(p).read().strip()) / (1024 ** 3), 2)
            except Exception:
                pass
    return -1.0


def compute_multi_metrics(rks):
    r = np.array(rks, dtype=np.float64)
    return dict(
        mrr=round(float(np.mean(1.0 / r)), 4),
        ndcg5=round(float(np.mean(np.where(r <= 5, 1.0 / np.log2(r + 1), 0.0))), 4),
        ndcg10=round(float(np.mean(np.where(r <= 10, 1.0 / np.log2(r + 1), 0.0))), 4),
        r1=round(float(np.mean(r <= 1)), 4),
        r3=round(float(np.mean(r <= 3)), 4),
        r5=round(float(np.mean(r <= 5)), 4),
        r10=round(float(np.mean(r <= 10)), 4),
    )


def paired_user_bootstrap_ci(pairs, B=1000):
    by_u = collections.defaultdict(list)
    for u, x in pairs:
        by_u[u].append(x)
    us = list(by_u)
    rng = np.random.default_rng(0)
    m = np.array([np.sum(by_u[u]) for u in us], dtype=np.float64)
    w = np.array([len(by_u[u]) for u in us], dtype=np.float64)
    bs = [(m[ix].sum() / w[ix].sum()) for ix in (rng.integers(0, len(us), len(us)) for _ in range(B))]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summarize_dev5000(per_records, compute_ci=True):
    out = {}
    for sn in ALL_SLICES:
        if sn == 'ALL':
            ps = per_records
        elif sn == 'TRAP':
            ps = [p for p in per_records if p['trap']]
        else:
            ps = [p for p in per_records if p['cls'] == sn]
        if not ps:
            continue
        d = {'n': len(ps), **compute_multi_metrics([p['rk'] for p in ps])}
        d['mem_pop_mrr'] = round(float(np.mean([p['mp_rr'] for p in ps])), 4)
        d['vs_mem_pop'] = round(d['mrr'] - d['mem_pop_mrr'], 4)
        d['mem_cnt_pop_mrr'] = round(float(np.mean([p['mcp_rr'] for p in ps])), 4)
        d['vs_mem_cnt_pop'] = round(d['mrr'] - d['mem_cnt_pop_mrr'], 4)
        if compute_ci:
            d['mrr_ci'] = paired_user_bootstrap_ci([(p['user'], p['rr']) for p in ps])
            d['vs_mem_pop_ci'] = paired_user_bootstrap_ci([(p['user'], p['rr'] - p['mp_rr']) for p in ps])
            d['vs_mem_cnt_pop_ci'] = paired_user_bootstrap_ci([(p['user'], p['rr'] - p['mcp_rr']) for p in ps])
        out[sn] = d
    return out


class EBLogitSpaceMoEHead(nn.Module):
    """
    Logit-Space Gated MoE head for english_bench/build/v2 (18-d features), ported from scale_v10's
    SymmetricLogitSpaceMoEHead. `force_single_list=True` makes this also serve as the "Single-List"
    ablation arm: the old/new gating branch is skipped entirely regardless of is_old, so the model
    sees one flat ranked list with no partition-aware bonus/penalty. The no-hist arm uses this same
    class with force_single_list=True AND HIST_COLS zeroed at the data level (so is_old is always
    False anyway -- the flag is set defensively, not because it changes behavior for that arm).
    """
    def __init__(self, enc_dim, feat_dim=18, d_model=256, init_alpha_rel=0.35, force_single_list=False):
        super().__init__()
        self.force_single_list = force_single_list
        self.in_f = feat_dim + 6  # 18 + [rel_c, rel_vs_max, rel_vs_old, bp_c, bp_vs_old, e5_vs_old] = 24
        self.rel_proj = nn.Sequential(nn.LayerNorm(enc_dim), nn.Linear(enc_dim, d_model), nn.GELU())
        self.pt_trunk = nn.Sequential(
            nn.Linear(d_model + self.in_f, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        el = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=512, dropout=0.1,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.listwise_tf = nn.TransformerEncoder(el, num_layers=2)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))

        self.exp_head = nn.Linear(d_model, 1)
        self.exp_direct = nn.Linear(self.in_f, 1)
        self.rep_head = nn.Linear(d_model, 1)
        self.rep_direct = nn.Linear(self.in_f, 1)

        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_rel = nn.Parameter(torch.tensor(float(init_alpha_rel)))
        self.alpha_e5 = nn.Parameter(torch.tensor(0.20))

        self.gate_emb = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU())
        self.gate_net = nn.Sequential(
            nn.Linear(16 + 192, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
        self.gate_scale = nn.Parameter(torch.tensor(2.0))

        for lin in (self.exp_head, self.exp_direct, self.rep_head, self.rep_direct, self.gate_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, cls_h, native_rel, feats, bp, true_counts=None, sample_weights=None):
        is_old = (feats[:, 0] > 0.5)  # NOT feats[:,1] -- that is the TRAP ground-truth signal (same-category, not-yet-bought), not an old item (fixed 2026-12-23, System RSI)
        is_new = ~is_old

        if sample_weights is not None:
            w_norm = sample_weights / sample_weights.sum().clamp(min=1e-6)
            rel_mean = (native_rel * w_norm).sum()
            bp_mean = (bp * w_norm).sum()
        else:
            rel_mean = native_rel.mean()
            bp_mean = bp.mean()

        rel_c = native_rel - rel_mean
        rel_vs_max = native_rel - native_rel.max().detach()
        rel_vs_old = (native_rel - native_rel[is_old].max().detach()) if is_old.any() else torch.zeros_like(native_rel)

        bp_c = bp - bp_mean
        bp_vs_old = (bp - bp[is_old].max().detach()) if is_old.any() else torch.zeros_like(bp)
        e5_q = feats[:, E5_COL]
        e5_vs_old = (e5_q - e5_q[is_old].max().detach()) if is_old.any() else torch.zeros_like(e5_q)

        f_aug = torch.cat([
            feats,
            rel_c.unsqueeze(-1), rel_vs_max.unsqueeze(-1), rel_vs_old.unsqueeze(-1),
            bp_c.unsqueeze(-1), bp_vs_old.unsqueeze(-1), e5_vs_old.unsqueeze(-1),
        ], dim=-1)

        rel_emb = self.rel_proj(cls_h)
        h_pt = self.pt_trunk(torch.cat([rel_emb, f_aug], dim=-1))
        h_ctx = h_pt + self.ctx_scale * self.listwise_tf(h_pt.unsqueeze(0)).squeeze(0)

        exp_delta = self.exp_head(h_ctx).squeeze(-1) + self.exp_direct(f_aug).squeeze(-1)
        zero_touch = 0.0 * sum(p.sum() for p in self.parameters())
        anchor = self.alpha_base * bp + self.alpha_rel * rel_c + self.alpha_e5 * feats[:, E5_COL] + zero_touch
        exp_l = anchor + exp_delta
        rep_delta = self.rep_head(h_ctx).squeeze(-1) + self.rep_direct(f_aug).squeeze(-1)
        rep_l = exp_l + rep_delta

        if (not self.force_single_list) and is_old.any() and is_new.any():
            fo, fn = feats[is_old], feats[is_new]
            if true_counts is not None:
                n_old, n_new = int(true_counts[0]), int(true_counts[1])
            else:
                n_old, n_new = int(is_old.sum().item()), int(is_new.sum().item())
            max_old_e = exp_l[is_old].max()
            max_new_e = exp_l[is_new].max()
            gsc = torch.stack([
                fo[:, 0].max(), fo[:, 1].max(), fo[:, 2].max(), fo[:, 3].max(), fo[:, 4].min(),
                exp_l.new_tensor(math.log1p(n_old) / 3.0),
                exp_l.new_tensor(math.log1p(n_new) / 4.0),
                max_old_e, max_new_e, max_new_e - max_old_e,
                rel_c[is_new].max() - rel_c[is_old].max(),
                fn[:, E5_COL].max() - fo[:, E5_COL].max(),
                fn[:, HIST_SIM_COL].max(),
                fn[:, 11].max(),
                fn[:, QI_RATE_COL].max() - fo[:, QI_RATE_COL].max(),
                feats[0, PURCHASE_FREQ_COL],
            ])
            b_new = torch.where(is_new)[0][exp_l[is_new].argmax()]
            b_old = torch.where(is_old)[0][rep_l[is_old].argmax()]
            hn = self.gate_emb(h_ctx[b_new])
            ho = self.gate_emb(h_ctx[b_old])
            gl = self.gate_net(torch.cat([gsc, hn, ho, hn - ho], dim=-1)).squeeze(-1)
            bonus = self.gate_scale * (torch.sigmoid(gl) - 0.5)
            logits = torch.where(is_old, rep_l + bonus, exp_l - bonus)
            return logits, gl, exp_delta
        return exp_l, None, exp_delta


class EBSeparateSimplexMoEHead(nn.Module):
    """
    Negative-control ablation ("Separate-Simplex MoE"): deliberately reproduces the known
    log(|New|/|Old|) partition-size concentration bias that the Logit-Space MoE design exists to
    fix. Shares the same trunk/listwise-TF as EBLogitSpaceMoEHead, but instead of combining old/new
    in one global logit space, it runs TWO SEPARATE softmaxes (one over the old partition, one over
    the new partition) and picks which partition's distribution to use via a learned gate -- so the
    final per-candidate probability mass is biased by partition size (e.g. a candidate in a 3-item
    old partition gets a much higher share of mass than an equally-relevant candidate in a 40-item
    new partition, for the same raw score), which is exactly the bug Logit-Space MoE corrects.
    Do not "fix" this class -- it is the ablation target, not a bug to patch.
    """
    def __init__(self, enc_dim, feat_dim=18, d_model=256, init_alpha_rel=0.35):
        super().__init__()
        self.in_f = feat_dim + 6
        self.rel_proj = nn.Sequential(nn.LayerNorm(enc_dim), nn.Linear(enc_dim, d_model), nn.GELU())
        self.pt_trunk = nn.Sequential(
            nn.Linear(d_model + self.in_f, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, d_model), nn.LayerNorm(d_model), nn.GELU(),
        )
        el = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=512, dropout=0.1,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.listwise_tf = nn.TransformerEncoder(el, num_layers=2)
        self.ctx_scale = nn.Parameter(torch.tensor(0.25))
        self.score_head = nn.Linear(d_model, 1)
        self.score_direct = nn.Linear(self.in_f, 1)
        self.alpha_base = nn.Parameter(torch.tensor(1.0))
        self.alpha_rel = nn.Parameter(torch.tensor(float(init_alpha_rel)))
        self.gate_net = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, 1))
        for lin in (self.score_head, self.score_direct, self.gate_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, cls_h, native_rel, feats, bp, true_counts=None, sample_weights=None):
        is_old = (feats[:, 0] > 0.5)  # NOT feats[:,1] -- that is the TRAP ground-truth signal (same-category, not-yet-bought), not an old item (fixed 2026-12-23, System RSI)
        is_new = ~is_old
        rel_mean = native_rel.mean()
        rel_c = native_rel - rel_mean
        f_aug = torch.cat([feats, rel_c.unsqueeze(-1), (native_rel - native_rel.max().detach()).unsqueeze(-1),
                            torch.zeros_like(rel_c).unsqueeze(-1) if not is_old.any() else
                            (native_rel - native_rel[is_old].max().detach()).unsqueeze(-1),
                            (bp - bp.mean()).unsqueeze(-1), torch.zeros_like(bp).unsqueeze(-1),
                            torch.zeros_like(rel_c).unsqueeze(-1)], dim=-1)
        rel_emb = self.rel_proj(cls_h)
        h_pt = self.pt_trunk(torch.cat([rel_emb, f_aug], dim=-1))
        h_ctx = h_pt + self.ctx_scale * self.listwise_tf(h_pt.unsqueeze(0)).squeeze(0)
        score = self.alpha_base * bp + self.alpha_rel * rel_c + self.score_head(h_ctx).squeeze(-1) + self.score_direct(f_aug).squeeze(-1)

        if is_old.any() and is_new.any():
            # Separate per-partition softmaxes -- this is the deliberate bias: each partition's log-sum-exp
            # normalizer only sees its own members, so partition SIZE (not just relevance) determines how
            # much probability mass any one member can command.
            logp_old = F.log_softmax(score[is_old], dim=0)
            logp_new = F.log_softmax(score[is_new], dim=0)
            h_old_mean = h_ctx[is_old].mean(dim=0)
            h_new_mean = h_ctx[is_new].mean(dim=0)
            gl = self.gate_net(torch.cat([h_old_mean, h_new_mean])).squeeze(-1)
            pick_old_prob = torch.sigmoid(gl)
            combined_logp = torch.empty_like(score)
            combined_logp[is_old] = logp_old + torch.log(pick_old_prob.clamp(min=1e-6))
            combined_logp[is_new] = logp_new + torch.log((1 - pick_old_prob).clamp(min=1e-6))
            return combined_logp, gl, score.new_zeros(())
        return F.log_softmax(score, dim=0), None, score.new_zeros(())


def compute_rerank_loss(logits, gl, exp_delta, gold_idx, is_trap, sample_weights=None, logits_are_logprobs=False):
    """logits_are_logprobs=True for EBSeparateSimplexMoEHead, whose forward() already returns a
    normalized log-prob vector (combined_logp) rather than raw logits -- cross_entropy would
    double-normalize it, so NLL is used directly instead."""
    n = logits.shape[0]
    if logits_are_logprobs:
        ce = -logits[gold_idx]
    else:
        ce_logits = (logits + torch.log(sample_weights.clamp(min=1e-6))) if sample_weights is not None else logits
        ce = F.cross_entropy(ce_logits.unsqueeze(0), torch.tensor([gold_idx], dtype=torch.long, device=logits.device))
    if n > 1 and not logits_are_logprobs:
        negs = torch.cat([logits[:gold_idx], logits[gold_idx + 1:]])
        hn = F.softplus(0.4 - (logits[gold_idx] - torch.topk(negs, k=min(3, negs.numel())).values)).mean()
    else:
        hn = ce.new_zeros(())
    if gl is not None:
        gl_loss = F.binary_cross_entropy_with_logits(gl, logits.new_tensor(0.0 if is_trap else 1.0))
    else:
        gl_loss = ce.new_zeros(())
    loss = ce + 0.25 * hn + 0.50 * gl_loss + 1e-4 * exp_delta.square().mean()
    return loss, float(ce.item()), (float(gl_loss.item()) if gl is not None else None)
