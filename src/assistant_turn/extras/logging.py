# Copyright 2026 Assistant-Turn-Inference contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rank-aware logging.

Under `torchrun` every rank runs the same code, so an unguarded ``logger.info``
prints once per GPU. ``*_rank0`` methods only emit on ``LOCAL_RANK in {0, None}``.
"""

import logging
import os
import sys
from functools import cache


_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
_DATE_FORMAT = "%m/%d/%Y %H:%M:%S"


def _get_rank() -> int:
    return int(os.getenv("LOCAL_RANK", "0"))


class _RankAwareLogger(logging.Logger):
    def info_rank0(self, msg: str, *args, **kwargs) -> None:
        if _get_rank() == 0:
            self.info(msg, *args, **kwargs)

    def warning_rank0(self, msg: str, *args, **kwargs) -> None:
        if _get_rank() == 0:
            self.warning(msg, *args, **kwargs)

    @cache  # noqa: B019
    def warning_rank0_once(self, msg: str, *args, **kwargs) -> None:
        self.warning_rank0(msg, *args, **kwargs)


def get_logger(name: str) -> _RankAwareLogger:
    """Return a rank-aware logger writing to stdout."""
    original_class = logging.getLoggerClass()
    logging.setLoggerClass(_RankAwareLogger)
    logger: _RankAwareLogger = logging.getLogger(name)  # type: ignore[assignment]
    logging.setLoggerClass(original_class)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
        logger.propagate = False

    return logger
