# SPDX-License-Identifier: Apache-2.0
"""Logging for the runtime: one stderr handler on the "mbse_runtime" logger tree.

The level comes from MBSE_LOG_LEVEL, else the setting `log.level`, else WARNING. The user-facing lines (`[approval]`,
`[webhook]` ...) are printed, not logged, because the IDE's tests compare them byte for byte; logging is for diagnostics,
and at WARNING it shows only real problems. The "mbse_runtime.audit" logger carries the approval audit trail at INFO.
Secrets (approval tokens, API keys) are never logged. Logging is process-wide by nature: `cli.main` sets it up once.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mbse_runtime.settings import Settings

ROOT = "mbse_runtime"
_FORMAT = "%(levelname)s %(name)s: %(message)s"
_MARK = "_mbse_runtime_handler"
_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.FATAL,
    "ERROR": logging.ERROR,
    "WARN": logging.WARNING,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


def setup(settings: Settings | None = None, level: str | int | None = None) -> logging.Logger:
    """Installs the handler once (later calls only update the level) and returns the "mbse_runtime" logger.
    `level` overrides MBSE_LOG_LEVEL / log.level (read through `settings`). An unknown level name falls back to WARNING."""
    logger = logging.getLogger(ROOT)
    chosen: Any = level
    if chosen is None:
        chosen = settings.setting("log.level", env="MBSE_LOG_LEVEL", model="WARNING") if settings is not None else "WARNING"
    if isinstance(chosen, str):
        chosen = _LEVELS.get(chosen.strip().upper(), logging.WARNING)
    logger.setLevel(chosen)
    if not any(getattr(handler, _MARK, False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        setattr(handler, _MARK, True)
        logger.addHandler(handler)
        logger.propagate = False  # no second copy from a root handler
    return logger
