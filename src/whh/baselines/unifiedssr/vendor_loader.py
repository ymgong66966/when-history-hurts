"""Imports the vendored UnifiedSSR / UnifiedSSR+ source trees exactly
the way their own authors run them: `cd` into the repo root and import
its flat, top-level modules (`model`, `modules`, `metrics`, `batch`,
`pretrain`, `utils.*`) -- see `vendor/unifiedssr/VENDOR.md` and
`vendor/unifiedssr_plus/VENDOR.md` for which files are kept and why.

Both vendored trees use the *same* bare module names (`model.py`,
`metrics.py`, ...), so only one can be live in `sys.modules` at a time.
`load_vendor(repo)` evicts the other repo's modules first, then puts
exactly one vendor directory on `sys.path[0]` and imports fresh. This
means a single process must not try to use both repos' vendored code
interchangeably without calling `load_vendor` again in between --
`harness.py`'s CLI only ever runs one `--model` per process, matching
how both upstream repos are themselves invoked (one script, one repo
checkout, per run).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

_VENDOR_ROOT = Path(__file__).resolve().parent.parent / "vendor"
_REPO_DIRS = {
    "ussr": _VENDOR_ROOT / "unifiedssr",
    "ussr_plus": _VENDOR_ROOT / "unifiedssr_plus",
}
_VENDORED_MODULE_NAMES = ("model", "modules", "metrics", "batch", "data", "pretrain", "utils")


def _evict_vendored_modules() -> None:
    for name in list(sys.modules):
        if name in _VENDORED_MODULE_NAMES or name.startswith("utils."):
            del sys.modules[name]


def _evict_vendor_paths() -> None:
    for repo_dir in _REPO_DIRS.values():
        path_str = str(repo_dir)
        while path_str in sys.path:
            sys.path.remove(path_str)


@dataclass
class VendorModules:
    repo: str
    repo_dir: Path
    model: ModuleType
    modules: ModuleType
    metrics: ModuleType
    batch: ModuleType
    pretrain: ModuleType
    optimizer: ModuleType


def load_vendor(repo: str) -> VendorModules:
    if repo not in _REPO_DIRS:
        raise ValueError(f"unknown vendor repo {repo!r}, expected one of {sorted(_REPO_DIRS)}")
    repo_dir = _REPO_DIRS[repo]
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"vendor directory {repo_dir} not found")

    _evict_vendored_modules()
    _evict_vendor_paths()
    sys.path.insert(0, str(repo_dir))

    import batch  # noqa: E402  (must come after sys.path mutation above)
    import metrics  # noqa: E402
    import model  # noqa: E402
    import modules  # noqa: E402
    import pretrain  # noqa: E402
    from utils import optimizer  # noqa: E402

    return VendorModules(
        repo=repo,
        repo_dir=repo_dir,
        model=model,
        modules=modules,
        metrics=metrics,
        batch=batch,
        pretrain=pretrain,
        optimizer=optimizer,
    )
