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
        """Render as `model.generate` keyword arguments.

        Greedy decoding ignores temperature/top_p/top_k, and transformers warns loudly
        when they are set anyway, so they are dropped rather than passed and ignored.
        """
        kwargs = asdict(self)
        if not self.do_sample:
            for key in ("temperature", "top_p", "top_k"):
                kwargs.pop(key)

        return kwargs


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


def _split_by_dataclass(config: dict[str, Any]) -> tuple[dict, dict, set[str]]:
    model_keys = {f.name for f in fields(ModelArguments)}
    gen_keys = {f.name for f in fields(GeneratingArguments)}
    model_config = {k: v for k, v in config.items() if k in model_keys}
    gen_config = {k: v for k, v in config.items() if k in gen_keys}
    unknown = set(config) - model_keys - gen_keys
    return model_config, gen_config, unknown


def _validate(model_args: ModelArguments) -> None:
    if model_args.infer_backend not in KNOWN_BACKENDS:
        raise ValueError(f"Unknown `infer_backend: {model_args.infer_backend}`. Choose from {KNOWN_BACKENDS}.")

    if model_args.infer_backend != "huggingface":
        raise ValueError(
            f"`infer_backend: {model_args.infer_backend}` is not rebuilt here. "
            "vLLM, SGLang and KTransformers each replace the whole generation path with "
            "their own scheduler and KV cache; wrapping them would be a different project. "
            "Use `infer_backend: huggingface`."
        )

    if model_args.adapter_name_or_path is not None and not os.path.isdir(model_args.adapter_name_or_path):
        raise ValueError(
            f"Adapter directory not found: {model_args.adapter_name_or_path}. "
            "Train one first, or drop `adapter_name_or_path` to chat with the base model."
        )


def get_infer_args(args: list[str] | None = None) -> tuple[ModelArguments, GeneratingArguments]:
    """Parse a config into the two argument dataclasses and validate them."""
    config = read_args(args)
    model_config, gen_config, unknown = _split_by_dataclass(config)
    if unknown:
        raise ValueError(
            f"Unknown config keys: {sorted(unknown)}. "
            "This project reads only model and generation settings — a training key here "
            "usually means the wrong config file was passed."
        )

    model_args = ModelArguments(**model_config)
    generating_args = GeneratingArguments(**gen_config)
    _validate(model_args)

    source = "adapter" if model_args.adapter_name_or_path else "weights"
    logger.info_rank0(f"Model: {model_args.model_name_or_path} ({source}), template: {model_args.template}")
    return model_args, generating_args
