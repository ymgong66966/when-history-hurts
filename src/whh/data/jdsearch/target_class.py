"""target_class classification for purchased candidates, KuaiSearch-aligned.

For each wid purchased under a test query (candidate_label == 3.0), classify
it against that user's history using only ORD (purchase) and CLICK events:

- no_history: the user has no ORD or CLICK events at all
- repurchase: the wid itself was previously ORD'd
- reclick: the wid itself was previously CLICKed (and never ORD'd)
- unknown_category: the purchased wid has no product metadata, so its
  category cannot be resolved and bought/clicked-category membership
  cannot be checked
- new_in_bought_category: same category (cate_id_3, falling back to
  cate_id_2 when cate_id_3 is empty/0) as a previously ORD'd item
- new_in_clicked_category: same category as a previously CLICKed item
  (and not in a previously bought category)
- new_category: none of the above

CART and FLW history events never affect target_class; whether the
purchased wid was previously carted or followed is tracked in separate
boolean columns so it never gets mixed into the click/purchase categories.
"""
from __future__ import annotations

ItemCategory = dict[int, tuple[int, int]]  # wid -> (cate_id_3, cate_id_2)


def resolve_category(items: ItemCategory, wid: int) -> int | None:
    """cate_id_3, falling back to cate_id_2 when cate_id_3 is empty/0.

    Returns None when the wid has no product metadata at all.
    """
    meta = items.get(wid)
    if meta is None:
        return None
    cate_id_3, cate_id_2 = meta
    return cate_id_3 if cate_id_3 else cate_id_2


def classify_purchase(
    wid: int,
    ord_wids: set[int],
    click_wids: set[int],
    ord_cats: set[int],
    click_cats: set[int],
    target_cat: int | None,
) -> str:
    if not ord_wids and not click_wids:
        return "no_history"
    if wid in ord_wids:
        return "repurchase"
    if wid in click_wids:
        return "reclick"
    if target_cat is None:
        return "unknown_category"
    if target_cat in ord_cats:
        return "new_in_bought_category"
    if target_cat in click_cats:
        return "new_in_clicked_category"
    return "new_category"


def classify_session(
    purchased_wids: list[int],
    history_types: list[str],
    history_wids: list[int],
    items: ItemCategory,
) -> tuple[list[str], list[bool], list[bool]]:
    """Returns (target_class, history_cart_same_wid, history_follow_same_wid),
    one entry per purchased wid, aligned to purchased_wids."""
    ord_wids = {w for w, t in zip(history_wids, history_types) if t == "purchase"}
    click_wids = {w for w, t in zip(history_wids, history_types) if t == "click"}
    cart_wids = {w for w, t in zip(history_wids, history_types) if t == "cart"}
    follow_wids = {w for w, t in zip(history_wids, history_types) if t == "follow"}

    ord_cats = {c for w in ord_wids if (c := resolve_category(items, w)) is not None}
    click_cats = {
        c for w in click_wids if (c := resolve_category(items, w)) is not None
    }

    target_classes = []
    cart_flags = []
    follow_flags = []
    for wid in purchased_wids:
        target_cat = resolve_category(items, wid)
        target_classes.append(
            classify_purchase(wid, ord_wids, click_wids, ord_cats, click_cats, target_cat)
        )
        cart_flags.append(wid in cart_wids)
        follow_flags.append(wid in follow_wids)
    return target_classes, cart_flags, follow_flags
