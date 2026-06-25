"""Process / stdio helpers for long-running training over SSH."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, TextIO

_STDIO_SINK: Optional[TextIO] = None


def detach_stdio(sink: Optional[Path] = None) -> None:
    """Redirect stdout/stderr away from the terminal.

    Prevents ``OSError: [Errno 5] Input/output error`` when PyTorch
    ``DataLoader`` workers flush std streams after an SSH session disconnects.
    When *sink* is given, both streams append to that file; otherwise /dev/null.
    """
    global _STDIO_SINK
    if sink is not None:
        sink = Path(sink)
        sink.parent.mkdir(parents=True, exist_ok=True)
        _STDIO_SINK = open(sink, "a", encoding="utf-8", buffering=1)
    else:
        _STDIO_SINK = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = _STDIO_SINK  # type: ignore[assignment]
    sys.stderr = _STDIO_SINK  # type: ignore[assignment]


def close_stdio_sink() -> None:
    global _STDIO_SINK
    if _STDIO_SINK is not None and not _STDIO_SINK.closed:
        try:
            _STDIO_SINK.flush()
            _STDIO_SINK.close()
        except OSError:
            pass
    _STDIO_SINK = None


def is_training_log_complete(log_path: Path) -> bool:
    """True when train.log shows a finished training loop (not a crash)."""
    if not log_path.is_file():
        return False
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    if "Training crashed with an exception" in text:
        return False
    return (
        "Training loop completed" in text
        or "Training done. Best val IoU:" in text
    )
