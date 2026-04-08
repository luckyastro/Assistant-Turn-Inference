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

"""The `qwen3_nothink` chat template, shared by every Qwen3 recipe here.

Qwen3's ChatML surface, with thinking left off::

    <|im_start|>system\\n{system}<|im_end|>\\n
    <|im_start|>user\\n{query}<|im_end|>\\n<|im_start|>assistant\\n
    {response}<|im_end|>\\n

The `_nothink` variant is the plain template: the reasoning variant (`qwen3`) injects
`<think></think>` into assistant turns. Preference pairs in `dpo_en_demo` carry no
chain of thought, so the chosen and rejected responses would otherwise differ by an
empty thought block rather than by content.

`encode_oneturn` collapses everything before the final message into one prompt and
returns the last message separately. Training used that split to decide what to mask;
inference uses it to decide where to stop. Same call, opposite halves kept.
"""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .formatter import (
    EmptyFormatter,
    Formatter,
    FunctionCall,
    FunctionFormatter,
    StringFormatter,
    ToolFormatter,
)
from .logging import get_logger
from .types import SLOTS, Role


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


logger = get_logger(__name__)


@dataclass
class Template:
    """Renders conversations into token ids."""

    format_user: "Formatter"
    format_assistant: "Formatter"
    format_system: "Formatter"
    format_function: "Formatter"
    format_observation: "Formatter"
    format_tools: "Formatter"
    format_prefix: "Formatter"
    default_system: str
    stop_words: list[str]
    thought_words: tuple[str, str]
    tool_call_words: tuple[str, str]
    efficient_eos: bool
    replace_eos: bool

    def encode_oneturn(
        self,
        tokenizer: "PreTrainedTokenizer",
        messages: list[dict[str, str]],
        system: str | None = None,
        tools: str | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return a single (prompt_ids, response_ids) pair.

        Everything before the final message becomes the prompt, so a multi-turn
        preference prefix collapses into one shared prompt.
        """
        encoded_messages = self._encode(tokenizer, messages, system, tools)
        prompt_ids = []
        for encoded_ids in encoded_messages[:-1]:
            prompt_ids += encoded_ids

        return prompt_ids, encoded_messages[-1]

    def encode_multiturn(
        self,
        tokenizer: "PreTrainedTokenizer",
        messages: list[dict[str, str]],
        system: str | None = None,
        tools: str | None = None,
    ) -> list[tuple[list[int], list[int]]]:
        """Return one (prompt_ids, response_ids) pair per turn."""
        encoded_messages = self._encode(tokenizer, messages, system, tools)
        return [(encoded_messages[i], encoded_messages[i + 1]) for i in range(0, len(encoded_messages), 2)]

    def extract_tool(self, content: str) -> str | list["FunctionCall"]:
        """Parse tool calls out of a generated assistant message."""
        return self.format_tools.extract(content)

    def get_stop_token_ids(self, tokenizer: "PreTrainedTokenizer") -> list[int]:
        stop_token_ids = {tokenizer.eos_token_id}
        for token in self.stop_words:
            stop_token_ids.add(tokenizer.convert_tokens_to_ids(token))

        return list(stop_token_ids)

    def remove_thought(self, content: str) -> str:
        pattern = re.compile(
            f"{re.escape(self.thought_words[0])}(.*?){re.escape(self.thought_words[1])}",
            re.DOTALL,
        )
        return re.sub(pattern, "", content).lstrip("\n")

    def _convert_elements_to_ids(self, tokenizer: "PreTrainedTokenizer", elements: "SLOTS") -> list[int]:
        """Tokenize a slot list, resolving special-token slots by name."""
        token_ids: list[int] = []
        for elem in elements:
            if isinstance(elem, str):
                if len(elem) != 0:
                    token_ids += tokenizer.encode(elem, add_special_tokens=False)
            elif isinstance(elem, dict):
                token_ids += [tokenizer.convert_tokens_to_ids(elem.get("token"))]
            elif isinstance(elem, set):
                if "bos_token" in elem and tokenizer.bos_token_id is not None:
                    token_ids += [tokenizer.bos_token_id]
                elif "eos_token" in elem and tokenizer.eos_token_id is not None:
                    token_ids += [tokenizer.eos_token_id]
            else:
                raise ValueError(f"Input must be string, set[str] or dict[str, str], got {type(elem)}")

        return token_ids

    def _encode(
        self,
        tokenizer: "PreTrainedTokenizer",
        messages: list[dict[str, str]],
        system: str | None,
        tools: str | None,
    ) -> list[list[int]]:
        """Encode each message separately.

        Turn 0 carries the prefix and system block; later turns carry only the query
        or response.
        """
        system = system or self.default_system
        encoded_messages = []
        for i, message in enumerate(messages):
            elements: SLOTS = []

            if i == 0:
                elements += self.format_prefix.apply()
                if system or tools:
                    tool_text = self.format_tools.apply(content=tools)[0] if tools else ""
                    elements += self.format_system.apply(content=(system + tool_text))

            if message["role"] == Role.USER:
                elements += self.format_user.apply(content=message["content"], idx=str(i // 2))
            elif message["role"] == Role.ASSISTANT:
                elements += self.format_assistant.apply(content=message["content"])
            elif message["role"] == Role.OBSERVATION:
                elements += self.format_observation.apply(content=message["content"])
            elif message["role"] == Role.FUNCTION:
                elements += self.format_function.apply(
                    content=message["content"],
                    thought_words=self.thought_words,
                    tool_call_words=self.tool_call_words,
                )
            else:
                raise NotImplementedError("Unexpected role: {}".format(message["role"]))

            encoded_messages.append(self._convert_elements_to_ids(tokenizer, elements))

        return encoded_messages

    @staticmethod
    def _add_or_replace_eos_token(tokenizer: "PreTrainedTokenizer", eos_token: str) -> None:
        if tokenizer.eos_token == eos_token:
            return

        is_added = tokenizer.eos_token_id is None
        num_added_tokens = tokenizer.add_special_tokens({"eos_token": eos_token})
        if is_added:
            logger.info_rank0(f"Add eos token: {tokenizer.eos_token}.")
        else:
            logger.info_rank0(f"Replace eos token: {tokenizer.eos_token}.")

        if num_added_tokens > 0:
            logger.warning_rank0("New tokens have been added to the tokenizer.")

    def fix_special_tokens(self, tokenizer: "PreTrainedTokenizer") -> None:
        """Point EOS at `<|im_end|>` and make sure a pad token exists."""
        stop_words = self.stop_words
        if self.replace_eos:
            if not stop_words:
                raise ValueError("Stop words are required to replace the EOS token.")

            self._add_or_replace_eos_token(tokenizer, eos_token=stop_words[0])
            stop_words = stop_words[1:]

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info_rank0(f"Add pad token: {tokenizer.pad_token}")

        if stop_words:
            tokenizer.add_special_tokens(
                dict(additional_special_tokens=stop_words),
                replace_additional_special_tokens=False,
            )
            logger.info_rank0("Add {} to stop words.".format(",".join(stop_words)))


def _build_qwen3_nothink_template() -> "Template":
    """Construct the `qwen3_nothink` template (ChatML surface, Qwen tool format)."""
    return Template(
        format_user=StringFormatter(slots=["<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n"]),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]),
        format_function=FunctionFormatter(slots=["{{content}}<|im_end|>\n"], tool_format="qwen"),
        format_observation=StringFormatter(
            slots=[
                "<|im_start|>user\n<tool_response>\n{{content}}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
            ]
        ),
        format_tools=ToolFormatter(tool_format="qwen"),
        format_prefix=EmptyFormatter(),
        default_system="",
        stop_words=["<|im_end|>"],
        thought_words=("<think>", "</think>"),
        tool_call_words=("<tool_call>", "</tool_call>"),
        efficient_eos=False,
        replace_eos=True,
    )


QWEN3_NOTHINK_TEMPLATE = "qwen3_nothink"

TEMPLATES: dict[str, "Template"] = {QWEN3_NOTHINK_TEMPLATE: _build_qwen3_nothink_template()}
