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

    assistant-turn chat    configs/infer_qwen3.yaml         interactive REPL
    assistant-turn ask     configs/infer_qwen3.yaml "..."   one question, one answer
    assistant-turn prompt  configs/infer_qwen3.yaml "..."   print the rendered prompt only

`prompt` loads no weights. It is the fastest way to check that a config's template
matches what the model was fine-tuned with — which is the usual explanation for a
fine-tuned model that behaves as though it were never trained.
"""

import sys

from .extras import get_logger


logger = get_logger(__name__)

USAGE = """Usage:
  assistant-turn chat   <config.yaml>            Interactive chat (Ctrl-D or /exit to quit)
  assistant-turn ask    <config.yaml> <message>  One question, print the answer, exit
  assistant-turn prompt <config.yaml> <message>  Render the prompt without loading weights
  assistant-turn help                            Show this message

In the REPL:
  /reset   forget the conversation so far
  /system  <text>   set a system message and reset
  /exit    quit
"""


def _load(config_path: str):
    from .args import get_infer_args
    from .engine import ChatEngine

    model_args, generating_args = get_infer_args([config_path])
    logger.info_rank0("Loading weights — this takes a moment on first run.")
    return ChatEngine.from_args(model_args, generating_args)


def _render_only(config_path: str, message: str) -> int:
    """Show the exact prompt the model would receive. No weights loaded."""
    from transformers import AutoTokenizer

    from .args import (
        GeneratingArguments,  # noqa: F401  (kept for the dataclass default)
        get_infer_args,
    )
    from .engine import ChatEngine
    from .extras import TEMPLATES

    model_args, generating_args = get_infer_args([config_path])
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",
        trust_remote_code=model_args.trust_remote_code,
    )
    template = TEMPLATES[model_args.template]
    template.fix_special_tokens(tokenizer)
    engine = ChatEngine(
        model=None,
        tokenizer=tokenizer,
        template=template,
        generating_args=generating_args,
    )

    prompt_ids = engine.build_prompt([{"role": "user", "content": message}])
    print(f"template:   {model_args.template}")
    print(f"tokens:     {len(prompt_ids)}")
    print("rendered prompt (repr, so the boundaries are visible):")
    print(f"  {tokenizer.decode(prompt_ids)!r}")
    print("\nThe model generates starting immediately after that final newline.")
    return 0


def _ask(config_path: str, message: str) -> int:
    engine = _load(config_path)
    for chunk in engine.stream_chat([{"role": "user", "content": message}]):
        print(chunk, end="", flush=True)

    print()
    return 0


def _chat(config_path: str) -> int:
    engine = _load(config_path)
    messages: list[dict[str, str]] = []
    system: str | None = None
    print("Ready. /reset to clear history, /system <text> to set one, /exit to quit.\n")

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not user_input:
            continue

        if user_input in ("/exit", "/quit"):
            return 0

        if user_input == "/reset":
            messages = []
            print("(history cleared)\n")
            continue

        if user_input.startswith("/system"):
            system = user_input[len("/system") :].strip() or None
            messages = []
            print(f"(system set to {system!r}, history cleared)\n")
            continue

        messages.append({"role": "user", "content": user_input})
        reply = ""
        for chunk in engine.stream_chat(messages, system):
            print(chunk, end="", flush=True)
            reply += chunk

        print("\n")
        # Appending the reply is what makes the next turn multi-turn: the whole
        # conversation is re-rendered and re-tokenized on every message.
        messages.append({"role": "assistant", "content": reply})


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("help", "-h", "--help"):
        print(USAGE)
        return 0

    command, rest = args[0], args[1:]
    if command == "chat" and len(rest) == 1:
        return _chat(rest[0])

    if command == "ask" and len(rest) >= 2:
        return _ask(rest[0], " ".join(rest[1:]))

    if command == "prompt" and len(rest) >= 2:
        return _render_only(rest[0], " ".join(rest[1:]))

    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main())
