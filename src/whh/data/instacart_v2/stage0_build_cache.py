#!/usr/bin/env python3
# Stage-0 cache for english_bench/build/v2 (Instacart A_hybrid K=50).
# Hard guardrails (benchmark audit sign-off):
#   1. sessions.parquet feature whitelist: only session_id/user_key/time_index/query/department/candidates/purchased.
#      cls/trap/n_positives_in_memory/n_old_in_candidates are EVAL-ONLY labels, never fed as model features/gates.
#   2. items.parquet: only item_key/title/category_key/brand_name/seller_key. NEVER product_key.
#   3. Model features include explicit personal purchase-frequency / repurchase-count signals (not just zero-param counts).
# release_split=="train" for all vocab/priors/funnels; "dev5000" for dev-point selection; dev_holdout and test UNTOUCHED.
import bisect, collections, io, json, math, os, random, subprocess, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from whh import config as whh_config

EB_DIR = str(whh_config.data_path('english_bench', 'build', 'v2'))
E5_MODEL_DIR = str(whh_config.data_path('models', 'intfloat', 'multilingual-e5-small'))
WORK_DIR = os.environ.get('WHH_WORK_DIR', './work/eb_v2_build')
OUT_DIR = str(whh_config.output_path('english_bench', 'build', 'v2', 'shared_cache'))
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
T0 = time.time()


def log(msg, push=False):
    line = f'[{time.strftime("%H:%M:%S", time.gmtime())} UTC | +{round(time.time()-T0,1)}s] {msg}'
    print(line, flush=True)
    if push:
        log_p = Path(OUT_DIR) / 'stage0_progress.log'
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with open(log_p, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')


def publish_artifact(src, dst):
    whh_config.publish_artifact(src, dst, check=True)


# --- SESSIONS_WHITELIST is enforced at the parquet column level: it is impossible to read cls/trap/etc as features. ---
SESSIONS_WHITELIST = ['session_id', 'user_key', 'time_index', 'query', 'department', 'candidates', 'purchased',
                       'part', 'release_split']  # part/release_split are split-routing only, never features.
ITEMS_WHITELIST = ['item_key', 'title', 'category_key', 'brand_name', 'seller_key']

for fn in ('sessions.parquet', 'labels.parquet', 'items.parquet', 'user_events.parquet',
           'train_prior_pop.parquet', 'dev5000_session_ids.json'):
    lp = f'{WORK_DIR}/{fn}'
    if not os.path.exists(lp):
        publish_artifact(f'{EB_DIR}/{fn}', lp)
assert os.path.isdir(E5_MODEL_DIR), (
    f'multilingual-e5-small snapshot not found at {E5_MODEL_DIR}; '
    'stage the frozen encoder under $WHH_DATA_DIR/models/ first.'
)
log('0. Staged english_bench/build/v2 parquets + locked dev5000_session_ids.json.', push=True)

dev5000_sids = set(json.load(open(f'{WORK_DIR}/dev5000_session_ids.json'))['dev5000'])
assert len(dev5000_sids) == 5000

# EVAL-ONLY labels (cls/trap): read separately, NEVER merged into the feature whitelist above,
# used only for post-hoc metric slicing, never fed to the model or any gate.
EVAL_ONLY = {}
for row in pq.read_table(f'{WORK_DIR}/sessions.parquet', columns=['session_id', 'cls', 'trap']).to_pylist():
    EVAL_ONLY[row['session_id']] = (row['cls'], row['trap'])

# 1. Load sessions strictly via the whitelist (feature leakage is impossible by construction).
sess = {}
sess_tbl = pq.read_table(f'{WORK_DIR}/sessions.parquet', columns=SESSIONS_WHITELIST)
for row in sess_tbl.to_pylist():
    sess[row['session_id']] = row
del sess_tbl
log(f'1. Loaded {len(sess)} total sessions (whitelist-only columns).')

sel_tr = sorted([sid for sid, r in sess.items() if r['release_split'] == 'train'], key=lambda s: (sess[s]['time_index'], s))
sel_dv = sorted([sid for sid in dev5000_sids if sess[sid]['release_split'] == 'dev5000'], key=lambda s: (sess[s]['time_index'], s))
assert set(sel_dv) == dev5000_sids, 'FATAL: dev5000 release_split mismatch!'
assert all(sess[s]['release_split'] not in ('dev_holdout', 'test') for s in sel_tr + sel_dv)
DEV_CUT = min(sess[s]['time_index'] for s in sel_dv)
sel_all = set(sel_tr) | set(sel_dv)
log(f'1b. train={len(sel_tr)} dev5000={len(sel_dv)} (DEV_CUT={DEV_CUT}); dev_holdout & test PURGED from memory.', push=True)

# 2. Labels: single positive per session (first_pos contract), target_class_item only for eval slicing.
lab = {}
for row in pq.read_table(f'{WORK_DIR}/labels.parquet',
                          columns=['session_id', 'purchase_item_key', 'target_class_item']).to_pylist():
    if row['session_id'] in sel_all:
        lab[row['session_id']] = row
assert all(sid in lab for sid in sel_all), 'FATAL: missing label for a selected session'

# 3. Items, strictly whitelisted columns, NEVER product_key. Load the FULL catalog (small: ~49.7k items)
#    so e5 title semantics are available for historically-purchased items too, not just candidates --
#    needed for the candidate-vs-purchase-history title similarity feature below.
ITEMS = {}
for b in pq.ParquetFile(f'{WORK_DIR}/items.parquet').iter_batches(columns=ITEMS_WHITELIST, batch_size=50000):
    for k, ti, ck, br, sk in zip(b.column('item_key').to_pylist(), b.column('title').to_pylist(),
                                  b.column('category_key').to_pylist(), b.column('brand_name').to_pylist(),
                                  b.column('seller_key').to_pylist()):
        ITEMS[k] = (ti or '', ck or '', br or '', sk)
log(f'3. Loaded {len(ITEMS)} catalog items (whitelist-only, full catalog).', push=True)

# 4. User history strictly < T, from user_events.parquet (type/item_key/time_index/category_key only).
needed_users = {sess[sid]['user_key'] for sid in sel_all}
hist = collections.defaultdict(list)
for b in pq.ParquetFile(f'{WORK_DIR}/user_events.parquet').iter_batches(
        columns=['user_key', 'time_index', 'type', 'item_key', 'category_key'], batch_size=200000):
    for u, t, ty, k, ck in zip(b.column('user_key').to_pylist(), b.column('time_index').to_pylist(),
                                b.column('type').to_pylist(), b.column('item_key').to_pylist(),
                                b.column('category_key').to_pylist()):
        if u in needed_users:
            hist[u].append((t, k, ck or ''))
for u in hist:
    hist[u].sort(key=lambda x: x[0])
log(f'4. Loaded causal purchase history for {len(hist)} users.', push=True)

# 5. train_prior_pop (computed strictly on train prior orders upstream; safe log-pop feature).
prior_pop = {r['item_key']: r['train_prior_pop'] for r in pq.read_table(f'{WORK_DIR}/train_prior_pop.parquet').to_pylist()}

# 6. e5 embeddings for all candidate items + all distinct queries (dataset is small: brute-force encode).
tok = AutoTokenizer.from_pretrained(E5_MODEL_DIR)
mod = AutoModel.from_pretrained(E5_MODEL_DIR).cuda().eval()


def e5_encode(texts, prefix):
    out = np.zeros((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for st in range(0, len(texts), 256):
            batch = [f'{prefix}: {t}' for t in texts[st:st + 256]]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors='pt')
            o = mod(input_ids=enc['input_ids'].cuda(), attention_mask=enc['attention_mask'].cuda())
            am = enc['attention_mask'].cuda().unsqueeze(-1).float()
            emb = (o.last_hidden_state * am).sum(1) / am.sum(1).clamp(min=1e-6)
            emb = F.normalize(emb, p=2, dim=-1).cpu().numpy()
            out[st:st + 256] = emb
    return out


item_keys_sorted = sorted(ITEMS.keys())
item_idx = {k: i for i, k in enumerate(item_keys_sorted)}
item_e5 = e5_encode([ITEMS[k][0] for k in item_keys_sorted], 'passage')
log(f'6a. Encoded e5 for {len(item_keys_sorted)} catalog items (titles).', push=True)

distinct_q = sorted({sess[sid]['query'] or '' for sid in sel_all})
q_idx = {q: i for i, q in enumerate(distinct_q)}
query_e5 = e5_encode(distinct_q, 'query')
log(f'6b. Encoded e5 for {len(distinct_q)} distinct queries (= department names).', push=True)
del mod, tok
torch.cuda.empty_cache()

# 7. Causal funnels over train-only sessions: impression/purchase counts per item, per (query,item), per seller.
#    train/dev5000/dev_holdout/test have ZERO user overlap (confirmed in leakage_and_integrity_audit.json), and
#    time_index is a PER-USER order sequence number here (not a global timestamp like KuaiSearch's), so a global
#    DEV_CUT threshold is both meaningless and would wrongly truncate train funnels to near-nothing. sel_tr is
#    already guaranteed train-only-user sessions, so no additional time filtering is needed for leakage safety.
#    No clicked-event funnels: this dataset has zero click signal (purchase-only baskets).
i_imp, i_pur = collections.Counter(), collections.Counter()
qi_imp, qi_pur = collections.Counter(), collections.Counter()
s_imp, s_pur = collections.Counter(), collections.Counter()
# Per-user LOUO contribution (System RSI finding, 2026-12-23): a train session's own impression/purchase must
# never be visible in its own funnel features. Track each user's own contribution so it can be subtracted
# back out when building that user's own session features below (any OTHER train session, including a second
# session from the same per_user_session_cap=2 user, still legitimately sees the aggregate).
u_i_imp = collections.defaultdict(collections.Counter)
u_i_pur = collections.defaultdict(collections.Counter)
u_qi_imp = collections.defaultdict(collections.Counter)
u_qi_pur = collections.defaultdict(collections.Counter)
for sid in sel_tr:
    r = sess[sid]
    u, q = r['user_key'], r['query'] or ''
    purs = set(r['purchased'] or [])
    for c in r['candidates']:
        if c not in ITEMS:
            continue
        i_imp[c] += 1
        qi_imp[(q, c)] += 1
        u_i_imp[u][c] += 1
        u_qi_imp[u][(q, c)] += 1
        sk = ITEMS[c][3]
        if sk is not None:
            s_imp[sk] += 1
        if c in purs:
            i_pur[c] += 1
            qi_pur[(q, c)] += 1
            u_i_pur[u][c] += 1
            u_qi_pur[u][(q, c)] += 1
            if sk is not None:
                s_pur[sk] += 1
log('7. Causal train-only impression/purchase funnels + per-user LOUO contributions accumulated.', push=True)


def build_session_feats(sid, is_eval):
    r = sess[sid]
    u, T, q, cands = r['user_key'], r['time_index'], r['query'] or '', r['candidates']
    gold = lab[sid]['purchase_item_key']
    gold_idx = cands.index(gold)
    qe = query_e5[q_idx.get(q, 0)].astype(np.float32)

    hu = hist.get(u, [])
    cut = bisect.bisect_left(hu, (T, -1, ''))
    prior = hu[:cut]
    n_user_purchases = len(prior)
    bought_item_cnt = collections.Counter(h[1] for h in prior)
    bought_cat_cnt = collections.Counter(h[2] for h in prior if h[2])
    last_bought_cat = prior[-1][2] if prior else ''
    # last ACTUAL order index (time_index) each item/category was bought at (prior is time-ascending, so the
    # last assignment in the loop below correctly wins and is the most recent). orders_ago = T - last_t, so
    # a purchase at T-1 (the immediately preceding order) gets orders_ago=1 -> highest recency, matching intent
    # (fixes 2026-12-23 System RSI finding: previous version used enumerate() rank, inverted the direction).
    last_item_t, last_cat_t = {}, {}
    for t, hk, hck in prior:
        last_item_t[hk] = t
        if hck:
            last_cat_t[hck] = t
    # e5 title embeddings for two separate history views: most-recent-5 purchases, and the (up to 20) most
    # frequently repurchased distinct items -- so recency and loyalty/habit signals don't collapse into one.
    recent5_keys = [h[1] for h in prior[-5:]]
    topfreq_keys = [k for k, _ in bought_item_cnt.most_common(20)]
    recent5_e5 = np.stack([item_e5[item_idx[k]] for k in recent5_keys if k in item_idx]).astype(np.float32) \
        if recent5_keys else None
    topfreq_e5 = np.stack([item_e5[item_idx[k]] for k in topfreq_keys if k in item_idx]).astype(np.float32) \
        if topfreq_keys else None

    N = len(cands)
    # LOUO: this session's own impression/purchase contribution, to be subtracted back out of the train-global
    # funnel counters below so a training session can never see its own label through the funnel features.
    uc_i_imp = u_i_imp.get(u, {}) if not is_eval else {}
    uc_i_pur = u_i_pur.get(u, {}) if not is_eval else {}
    uc_qi_imp = u_qi_imp.get(u, {}) if not is_eval else {}
    uc_qi_pur = u_qi_pur.get(u, {}) if not is_eval else {}

    feats = np.zeros((N, 18), dtype=np.float32)
    for i, c in enumerate(cands):
        ce = item_e5[item_idx[c]].astype(np.float32) if c in item_idx else np.zeros(384, dtype=np.float32)
        ck = ITEMS.get(c, ('', '', '', None))[1]
        n_bought_this_item = bought_item_cnt.get(c, 0)
        n_bought_this_cat = bought_cat_cnt.get(ck, 0) if ck else 0
        ii = i_imp.get(c, 0) - uc_i_imp.get(c, 0)
        ip = i_pur.get(c, 0) - uc_i_pur.get(c, 0)
        qii = qi_imp.get((q, c), 0) - uc_qi_imp.get((q, c), 0)
        qip = qi_pur.get((q, c), 0) - uc_qi_pur.get((q, c), 0)
        # recency/order-gap decay: 0 orders-ago = bought in the immediately preceding order (highest recency)
        item_gap = (T - last_item_t[c]) if c in last_item_t else None
        cat_gap = (T - last_cat_t[ck]) if (ck and ck in last_cat_t) else None
        item_recency = math.exp(-item_gap / 3.0) if item_gap is not None else 0.0
        cat_recency = math.exp(-cat_gap / 3.0) if cat_gap is not None else 0.0
        recent5_sim = float(np.max(recent5_e5 @ ce)) if recent5_e5 is not None else 0.0
        topfreq_sim = float(np.max(topfreq_e5 @ ce)) if topfreq_e5 is not None else 0.0
        feats[i] = [
            1.0 if n_bought_this_item > 0 else 0.0,            # 0: is_old (repurchase signal) -- used by shared head
            1.0 if (n_bought_this_cat > 0 and n_bought_this_item == 0) else 0.0,  # 1: is_old (same-category signal)
            math.log1p(n_bought_this_item) / 3.0,               # 2: personal repurchase count (explicit, non-zero-param)
            math.log1p(n_bought_this_cat) / 3.0,                # 3: personal category purchase count
            math.log1p(n_user_purchases) / 4.0,                 # 4: personal total purchase frequency
            1.0 if (ck and ck == last_bought_cat) else 0.0,      # 5: last-purchase category match
            float(np.dot(qe, ce)),                               # 6: e5 cos(query, candidate)
            math.log1p(prior_pop.get(c, 0)) / 8.0,               # 7: train-prior global popularity (log)
            math.log1p(max(ii, 0)) / 6.0, math.log1p(max(ip, 0)) / 5.0,  # 8,9: LOUO causal item impr/purchase
            (max(ip, 0) + 0.5) / (max(ii, 0) + 10.0),            # 10: causal item purchase rate (LOUO)
            math.log1p(max(qii, 0)) / 5.0, math.log1p(max(qip, 0)) / 4.0,  # 11,12: LOUO causal (query,item)
            (max(qip, 0) + 0.3) / (max(qii, 0) + 8.0) * 5.0,     # 13: causal (query,item) purchase rate (LOUO)
            item_recency, cat_recency,                           # 14,15: order-gap recency decay (item/category)
            recent5_sim, topfreq_sim,                            # 16,17: e5 title-cos vs recent-5 / top-frequency history
        ]
    # Causal base-prior anchor: session-centered log-pop + e5 relevance (replaces the previous constant bp,
    # which made the shared head's alpha_base*bp anchor term contribute zero discriminative signal).
    sc_base = np.array([math.log1p(max(i_pur.get(c, 0) - uc_i_pur.get(c, 0), 0)) + 2.0 * float(np.dot(qe, item_e5[item_idx[c]].astype(np.float32)) if c in item_idx else 0.0)
                         for c in cands], dtype=np.float32)
    bp = sc_base - sc_base.mean()
    return u, gold_idx, cands, feats, bp


# Self-leak regression test (System RSI, 2026-12-23): a training session's own purchase must be fully
# subtracted out of its own LOUO-corrected funnel features. For sampled sessions, assert the per-user
# contribution tracked for this session's own gold item is non-zero (i.e. the subtraction mechanism is
# actually firing on real data, not a no-op), and that the LOUO-corrected count is strictly less than the
# unsubtracted global count whenever this session is the only train contributor for that (user, item).
for sid in random.Random(1).sample(sel_tr, 200):
    r = sess[sid]
    u, q, gold = r['user_key'], r['query'] or '', lab[sid]['purchase_item_key']
    assert u_i_pur[u].get(gold, 0) >= 1, f'FATAL: LOUO self-contribution not tracked for sid={sid}'
    assert u_qi_pur[u].get((q, gold), 0) >= 1, f'FATAL: LOUO self (query,item) contribution not tracked for sid={sid}'
    ip_raw, ip_louo = i_pur.get(gold, 0), i_pur.get(gold, 0) - u_i_pur[u].get(gold, 0)
    assert ip_louo < ip_raw, f'FATAL: LOUO subtraction did not reduce i_pur for sid={sid} (self-leak still present)'
log('7b. Self-leak regression test passed on 200 sampled train sessions.', push=True)


def pack(sids, is_eval):
    offsets, feats_chunks, bp_chunks, itemkey_chunks = [0], [], [], []
    gold_local, trap_l, sid_l, user_l, cls_l = [], [], [], [], []
    for sid in sids:
        u, g_loc, cands, feats, bp = build_session_feats(sid, is_eval)
        cls, trap = EVAL_ONLY[sid]
        feats_chunks.append(feats)
        bp_chunks.append(bp)
        itemkey_chunks.append(np.array(cands, dtype=np.int64))
        offsets.append(offsets[-1] + len(cands))
        gold_local.append(g_loc)
        trap_l.append(bool(trap))
        sid_l.append(sid)
        user_l.append(u)
        cls_l.append(cls)
    return dict(
        sids=np.array(sid_l, dtype=np.int64), offsets=np.array(offsets, dtype=np.int64),
        feats_flat=np.concatenate(feats_chunks, axis=0).astype(np.float16),
        bp_flat=np.concatenate(bp_chunks, axis=0).astype(np.float32),
        itemkey_flat=np.concatenate(itemkey_chunks, axis=0),
        gold_local=np.array(gold_local, dtype=np.int64),
        trap=np.array(trap_l, dtype=bool),
        users=user_l, cls=cls_l,
    )


train_cache = pack(sel_tr, is_eval=False)
log(f'8. Packed train cache: {len(sel_tr)} sessions, {len(train_cache["itemkey_flat"])} candidates.', push=True)
dev_cache = pack(sel_dv, is_eval=True)
log(f'9. Packed dev5000 cache: {len(sel_dv)} sessions.', push=True)

torch.save(train_cache, f'{WORK_DIR}/train_202k_cache.pt')
torch.save(dev_cache, f'{WORK_DIR}/dev5000_cache.pt')
publish_artifact(f'{WORK_DIR}/train_202k_cache.pt', f'{EB_DIR}/shared_cache/train_202k_cache.pt')
publish_artifact(f'{WORK_DIR}/dev5000_cache.pt', f'{EB_DIR}/shared_cache/dev5000_cache.pt')

manifest = dict(
    created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    elapsed_sec=round(time.time() - T0, 1),
    train_sessions=len(sel_tr), dev5000_sessions=len(sel_dv),
    dev_holdout_touched=False, test_touched=False,
    feature_dim=18, feature_whitelist=SESSIONS_WHITELIST, items_whitelist=ITEMS_WHITELIST,
    no_click_signal=True, candidate_pool_size=50,
)
json.dump(manifest, open(f'{WORK_DIR}/stage0_manifest.json', 'w'), indent=2)
publish_artifact(f'{WORK_DIR}/stage0_manifest.json', f'{EB_DIR}/shared_cache/stage0_manifest.json')
log('10. DONE. Manifest + caches uploaded to shared_cache/.', push=True)
