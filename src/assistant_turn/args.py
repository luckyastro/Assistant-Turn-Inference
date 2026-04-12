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

"""Typed arguments for an inference run.

Two dataclasses instead of the four a training run needs — there is no dataset and no
optimizer, so `DataArguments` and `TrainingArguments` have nothing to hold.

What replaces them is `GeneratingArguments`: the decode-time knobs. None of them change
the weights, all of them change the output, and they are the reason two people running
"the same model" can get very different answers.
"""

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

import yaml

from .extras import get_logger


logger = get_logger(__name__)

#: Backends the upstream config offers. Only the first is implemented here.
KNOWN_BACKENDS = ("huggingface", "vllm", "sglang", "ktransformers")


@dataclass
class ModelArguments:
    """Where the weights come from, and how to load them."""

    model_name_or_path: str = field(
        metadata={"help": "A Hub id, or a local directory holding a checkpoint."},
    )
    adapter_name_or_path: str | None = field(
        default=None,
        metadata={"help": "LoRA adapter directory. Omit for base or merged weights."},
    )
    template: str = field(
        default="qwen3_nothink",
        metadata={"help": "Chat template. Must match what the model was trained with."},
    )
    infer_backend: Literal["huggingface", "vllm", "sglang", "ktransformers"] = field(
        default="huggingface",
        metadata={"help": "Only `huggingface` is implemented in this rebuild."},
    )
    trust_remote_code: bool = field(default=False)
    cache_dir: str | None = field(default=None)
    hf_hub_token: str | None = field(default=None)
    device_map: str = field(
        default="auto",
        metadata={"help": "Passed to `from_pretrained`. `auto` shards across visible GPUs."},
    )


@dataclass
class GeneratingArguments:
    """Decode-time settings. These change the answer without changing the model."""

    do_sample: bool = field(
        default=True,
        metadata={"help": "False makes decoding greedy and deterministic."},
    )
    temperature: float = field(default=0.7)
    top_p: float = field(default=0.9)
    top_k: int = field(default=50)
    max_new_tokens: int = field(default=512)
    repetition_penalty: float = field(default=1.0)

    def to_kwargs(self) -> dict[str, Any]:
        """Render as `model.generate` keyword arguments."""
        return asdict(self)


def read_args(args: list[str] | None = None) -> dict[str, Any]:
    """Read a YAML or JSON config file into a plain dict."""
    import sys

    args = args if args is not None else sys.argv[1:]
    if len(args) != 1 or not args[0].endswith((".yaml", ".yml", ".json")):
        raise ValueError(f"Expected exactly one YAML/JSON config path, got {args}.")

    path = os.path.abspath(args[0])
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) if path.endswith((".yaml", ".yml")) else json.load(f)

    if not isinstance(config, dict):
        raise ValueError(f"{path} does not contain a mapping.")

    return config
