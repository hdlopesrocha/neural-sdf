"""Minimal logging + timing helpers (deterministic, stderr only)."""

from __future__ import annotations

import contextlib
import logging
import sys
import time

_LOGGER_NAME = "terrain_learning"
_configured = False


def get_logger(name: str | None = None) -> logging.Logger:
    global _configured
    if not _configured:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[tsl][%(levelname)s] %(message)s"))
        root = logging.getLogger(_LOGGER_NAME)
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
        _configured = True
    if name:
        return logging.getLogger(f"{_LOGGER_NAME}.{name}")
    return logging.getLogger(_LOGGER_NAME)


def set_log_level(level: str | int) -> None:
    get_logger().setLevel(level)


@contextlib.contextmanager
def timed(label: str, logger: logging.Logger | None = None):
    log = logger or get_logger()
    t0 = time.perf_counter()
    record: dict = {"label": label}
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - t0
        log.info("%s: %.3f s", label, record["seconds"])
