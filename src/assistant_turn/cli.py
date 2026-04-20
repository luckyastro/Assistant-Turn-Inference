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

"""Command line entry point.

    assistant-turn ask configs/infer_qwen3.yaml "..."   one question, one answer
"""

import sys

from .extras import get_logger


logger = get_logger(__name__)

USAGE = """Usage:
  assistant-turn ask  <config.yaml> <message>  One question, print the answer, exit
  assistant-turn help                          Show this message
"""


def _load(config_path: str):
    from .args import get_infer_args
    from .engine import ChatEngine

    model_args, generating_args = get_infer_args([config_path])
    logger.info_rank0("Loading weights — this takes a moment on first run.")
    return ChatEngine.from_args(model_args, generating_args)


def _ask(config_path: str, message: str) -> int:
    engine = _load(config_path)
    for chunk in engine.stream_chat([{"role": "user", "content": message}]):
        print(chunk, end="", flush=True)

    print()
    return 0


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("help", "-h", "--help"):
        print(USAGE)
        return 0

    command, rest = args[0], args[1:]
    if command == "ask" and len(rest) >= 2:
        return _ask(rest[0], " ".join(rest[1:]))

    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main())
