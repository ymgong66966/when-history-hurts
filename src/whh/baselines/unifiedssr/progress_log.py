"""Turns the vendored `pretrain.run_epoch`'s existing `logging.info`
calls (every `args.print_every` steps -- see `vendor/*/pretrain.py`)
into a single it/s + loss + ETA line per interval, without touching
any vendored file. Vendor always emits two messages back to back per
interval (epoch/iter/time/lr, then the loss breakdown); this handler
pairs them up by install-time order.
"""
from __future__ import annotations

import logging
import re
import sys
import time

_MSG1 = re.compile(
    r"Training: Epoch (\d+) Iter (\d+) / (\d+) \| Current Task \S+ \| Time ([\d.]+)s"
)
_MSG2 = re.compile(r"Training: Iter Loss ([\d.]+) \|")


class _ProgressHandler(logging.Handler):
    def __init__(self, num_epoch: int, print_every: int):
        super().__init__(level=logging.INFO)
        self.num_epoch = num_epoch
        self.print_every = print_every
        self._pending = None
        self._start = time.time()

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m1 = _MSG1.match(msg)
        if m1:
            epoch_idx, batch_idx, batch_num, interval_s = (
                int(m1.group(1)), int(m1.group(2)), int(m1.group(3)), float(m1.group(4))
            )
            self._pending = (epoch_idx, batch_idx, batch_num, interval_s)
            return
        m2 = _MSG2.match(msg)
        if m2 and self._pending is not None:
            loss = float(m2.group(1))
            epoch_idx, batch_idx, batch_num, interval_s = self._pending
            self._pending = None
            n = max(self.print_every, 1)
            its = n / interval_s if interval_s > 0 else float("inf")
            steps_left = (batch_num - batch_idx) + (self.num_epoch - epoch_idx) * batch_num
            eta_s = steps_left * (interval_s / n) if interval_s > 0 else 0.0
            elapsed = time.time() - self._start
            print(
                f"[progress] epoch={epoch_idx}/{self.num_epoch} "
                f"iter={batch_idx}/{batch_num} it/s={its:.2f} loss={loss:.4f} "
                f"elapsed={elapsed:.0f}s eta={eta_s:.0f}s",
                file=sys.stdout, flush=True,
            )


def install_progress_logging(num_epoch: int, print_every: int) -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True)
    root = logging.getLogger()
    root.addHandler(_ProgressHandler(num_epoch, print_every))
