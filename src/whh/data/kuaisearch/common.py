"""Shared constants and helpers for the KuaiSearch v1.1 benchmark build.

Every path is environment-driven (see :mod:`whh.config`). Raw KuaiSearch source files are
staged under ``$WHH_DATA_DIR/kuaisearch/raw/<sha256>/`` and verified against the SHA-256 table
below (``build/p0_download_and_verify.py``); the build runs entirely in a local scratch
directory and writes the release to ``$WHH_DATA_DIR/kuaisearch/build/<version>/``. Set
``KS_RAW_DIR`` / ``KS_OUT_DIR`` / ``KS_SCRATCH_DIR`` / ``KS_EARLY_DIR`` to override the
working directories without touching the release roots.
"""
import hashlib
import os
import re

from whh import config as whh_config

SEED = 20261221

BUILD_VERSION = os.environ.get("KS_BUILD_VERSION", "v1.1")
ARTIFACT_RAW_PREFIX = str(whh_config.data_path("kuaisearch", "raw"))
ARTIFACT_BUILD_PREFIX = str(whh_config.data_path("kuaisearch", "build", BUILD_VERSION))
ARTIFACT_V1_BUILD_PREFIX = str(whh_config.data_path("kuaisearch", "build", "v1.1"))

# Local working directories (never the release roots above).
RAW_DIR = os.environ.get("KS_RAW_DIR", "./work/ks-build/raw")
OUT_DIR = os.environ.get("KS_OUT_DIR", "./work/ks-build/outstage")  # staged locally, published at the end
SCRATCH_DIR = os.environ.get("KS_SCRATCH_DIR", "./work/ks-build/scratch")
EARLY_DIR = os.environ.get("KS_EARLY_DIR", "./work/ks-build/early_stage")  # staged locally, published by p5b

SHA256 = {
    "recall_train.jsonl": "90935bde721321f8ece70a84065f15e81167725f678b9275c9edf1d4297e5830",
    "items_train.jsonl": "312d9d404327990dad9d852dc900d31cb7103e86c2d1398c832778d7c3979e00",
    "users_train.jsonl": "cea7c7048ac9bb756c74a891ca07b21e68a3d8ac67ecde6161df8cdf42136ffc",
}


def artifact_raw_dir(filename: str) -> str:
    return f"{ARTIFACT_RAW_PREFIX}/{SHA256[filename]}/{filename}"


def artifact_build_dir() -> str:
    return f"{ARTIFACT_BUILD_PREFIX}/"


def artifact_build_early_dir() -> str:
    return f"{ARTIFACT_BUILD_PREFIX}/early/"


def artifact_v1_build_dir() -> str:
    return f"{ARTIFACT_V1_BUILD_PREFIX}/"


def src_path(filename: str) -> str:
    """Local path a raw source file is staged to, keyed by SHA-256 to mirror the release layout."""
    return os.path.join(RAW_DIR, SHA256[filename], filename)


RECALL_PATH = src_path("recall_train.jsonl")
ITEMS_PATH = src_path("items_train.jsonl")
USERS_PATH = src_path("users_train.jsonl")

TRAIN_MAX = 1_546_477   # exclusive upper bound for train
DEV_MAX = 1_738_470     # exclusive upper bound for dev; test >= this

NON_PRODUCT_TITLE_TERMS = [
    "先用后付", "0元下单", "收款码", "补差价", "补运费", "运费补拍", "邮费补拍",
    "补拍", "专拍链接", "定金", "差价", "拍下不发货", "虚拟",
]
NON_PRODUCT_L1 = {"虚拟卡/会员/游戏", "运营商业务", "个性定制/设计服务", "教育培训/影音"}
NON_PRODUCT_L23_SUBSTR = "收款二维码"

# v1.1 non-product rule (Benchmark decision, after audit review): narrower
# than v1 — v1's 先用后付(alone)/补运费/定金/虚拟/专拍链接/补拍/差价/收款码 title
# terms and its 个性定制/设计服务, 教育培训/影音 L1 buckets and L2/L3 收款二维码
# substring mostly matched real products on review (Casio watches, Sony
# cameras, diapers, fans, acrylic payment plaques) and are dropped.
NON_PRODUCT_L1_V1_1 = {"虚拟卡/会员/游戏", "运营商业务"}
NON_PRODUCT_L2_EXACT_V1_1 = "运费补差"
NON_PRODUCT_TITLE_TERMS_V1_1 = [
    "补差价", "运费补差", "邮费专用", "邮费补拍", "运费补拍", "拍下不发货", "非实物",
]


def is_non_product_v1_1(title: str, l1: str, l2: str, l3: str):
    """Returns (is_non_product, reason) where reason identifies which v1.1
    branch matched, for reporting."""
    if l1 in NON_PRODUCT_L1_V1_1:
        return True, "l1"
    if l2 == NON_PRODUCT_L2_EXACT_V1_1:
        return True, "l2_exact"
    for t in NON_PRODUCT_TITLE_TERMS_V1_1:
        if t in title:
            return True, f"title_term:{t}"
    if "0元下单" in title and ("先用后付" in title or "专区" in title):
        return True, "combo_0yuan"
    return False, None


BRACKET_RE = re.compile(r"【[^】]*】|\[[^\]]*\]|\([^)]*\)|（[^）]*）")
PUNCT_WS_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")
NON_KEEP_RE = re.compile(r"[^\u4e00-\u9fff0-9]+")

# v1.1 cluster model guard: two items may only be linked if their sets of
# "digit-bearing alphanumeric tokens" are identical. Applied on the
# lowercased, bracket-stripped title (letters kept, unlike normalize_title)
# so e.g. "vivo y52s" -> token {"y52s"} and "oppo r17" -> {"r17"} differ and
# can never merge; items with no such token (empty set on both sides) are
# unaffected by the guard.
DIGIT_TOKEN_RE = re.compile(r"[a-z]*\d+[a-z0-9]*")


def digit_alnum_tokens(title: str) -> frozenset:
    t = BRACKET_RE.sub("", title).lower()
    return frozenset(DIGIT_TOKEN_RE.findall(t))


def category_key(l2: str, l3: str) -> str:
    """Unified category key used everywhere a 'category' is needed for
    query_category / query_category_text / query_category_in_history /
    target_class in v1.1: L3 when it's present and not the literal
    'UNKNOWN', else L2. The literal value 'UNKNOWN' must never surface as a
    category anywhere downstream."""
    if l3 and l3 != "UNKNOWN":
        return l3
    return l2


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def user_key(user_id) -> str:
    return hashlib.sha256(f"ks-v1:{user_id}".encode()).hexdigest()[:16]


def normalize_title(title: str) -> str:
    """Strip bracketed segments, then all non CJK/digit/alpha chars, lower-case,
    keep only digits and CJK characters (per spec: keep digits and Chinese
    characters)."""
    t = BRACKET_RE.sub("", title)
    t = t.lower()
    t = NON_KEEP_RE.sub("", t)
    return t


def char_ngrams(s: str, n: int = 3) -> set:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def char_bigrams(s: str) -> set:
    return char_ngrams(s, 2)


def is_non_product(title: str, l1: str, l2: str, l3: str) -> bool:
    if any(term in title for term in NON_PRODUCT_TITLE_TERMS):
        return True
    if l1 in NON_PRODUCT_L1:
        return True
    if NON_PRODUCT_L23_SUBSTR in (l2 or "") or NON_PRODUCT_L23_SUBSTR in (l3 or ""):
        return True
    return False


def brand_is_null_label(brand_name: str) -> str:
    if brand_name in ("无品牌", "UNKNOWN", "其他/other", "other"):
        return brand_name
    if brand_name is None or brand_name == "":
        return "empty"
    return ""
