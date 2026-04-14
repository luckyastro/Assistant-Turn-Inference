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

"""Load the weights, render a prompt, generate a reply.

The whole of inference, in three steps. Read `build_prompt` first — it is where the
symmetry with training lives.
"""

from dataclasses import dataclass
from threading import Thread
from typing import TYPE_CHECKING, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .extras import TEMPLATES, get_logger


if TYPE_CHECKING:
    from collections.abc import Iterator

    from transformers import PreTrainedModel, PreTrainedTokenizer

    from .args import GeneratingArguments, ModelArguments


logger = get_logger(__name__)


def load_tokenizer(model_args: "ModelArguments") -> "PreTrainedTokenizer":
    """Load the tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="right",
        trust_remote_code=model_args.trust_remote_code,
        cache_dir=model_args.cache_dir,
        token=model_args.hf_hub_token,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info_rank0("No pad token; using EOS for padding.")

    return tokenizer
