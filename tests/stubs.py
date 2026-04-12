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

"""Lightweight stand-ins for the tokenizer and processor.

These let the template, plugin and processor logic be tested on CPU without
downloading an 11B checkpoint. They are deliberately dumb: the tokenizer splits on
special-token boundaries and whitespace, and ids are assigned on first sight.
"""

import re


SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|time_start|>",
    "<|time_end|>",
    "<|endoftext|>",
]

_SPECIAL_RE = re.compile("(" + "|".join(re.escape(token) for token in SPECIAL_TOKENS) + ")")


class StubTokenizer:
    """A reversible whitespace/special-token tokenizer with a growing vocabulary."""

    padding_side = "right"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inverse: dict[int, str] = {}
        for token in SPECIAL_TOKENS:
            self._add(token)

        self.eos_token = "<|endoftext|>"
        self.pad_token = "<|endoftext|>"
        self.additional_special_tokens: list[str] = []

    def _add(self, token: str) -> int:
        if token not in self._vocab:
            index = len(self._vocab)
            self._vocab[token] = index
            self._inverse[index] = token

        return self._vocab[token]

    @property
    def eos_token_id(self) -> int:
        return self._vocab[self.eos_token]

    @property
    def pad_token_id(self) -> int:
        return self._vocab[self.pad_token]

    @property
    def bos_token_id(self) -> int | None:
        return None

    def _pieces(self, text: str) -> list[str]:
        pieces = []
        for chunk in _SPECIAL_RE.split(text):
            if not chunk:
                continue

            if chunk in SPECIAL_TOKENS:
                pieces.append(chunk)
            else:
                pieces.extend(part for part in re.split(r"(\s+)", chunk) if part)

        return pieces

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._add(piece) for piece in self._pieces(text)]

    def __call__(
        self,
        text,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs,
    ) -> dict:
        """Batch-encode like `PreTrainedTokenizerBase.__call__`, without padding."""
        texts = [text] if isinstance(text, str) else list(text)
        input_ids = [self.encode(item, add_special_tokens=add_special_tokens) for item in texts]
        if truncation and max_length is not None:
            input_ids = [ids[:max_length] for ids in input_ids]

        return {
            "input_ids": input_ids,
            "attention_mask": [[1] * len(ids) for ids in input_ids],
        }

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        pieces = []
        for token_id in token_ids:
            token = self._inverse.get(int(token_id), "")
            if skip_special_tokens and token in SPECIAL_TOKENS:
                continue

            pieces.append(token)

        return "".join(pieces)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._add(tokens)

        return [self._add(token) for token in tokens]

    def pad(
        self,
        features: list[dict],
        padding: bool = True,
        max_length: int | None = None,
        pad_to_multiple_of: int | None = None,
        return_tensors: str = "pt",
    ) -> dict:
        """Right-pad `input_ids`/`attention_mask` the way `PreTrainedTokenizerBase.pad` does."""
        import torch

        target = max(len(feature["input_ids"]) for feature in features)
        if pad_to_multiple_of is not None:
            target = ((target + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        batch: dict[str, list] = {"input_ids": [], "attention_mask": []}
        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature.get("attention_mask", [1] * len(input_ids)))
            pad_len = target - len(input_ids)
            batch["input_ids"].append(input_ids + [self.pad_token_id] * pad_len)
            batch["attention_mask"].append(attention_mask + [0] * pad_len)

        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    def save_pretrained(self, save_directory: str, **kwargs) -> tuple:
        """No-op: the Trainer saves the processing class alongside checkpoints."""
        return ()

    def add_special_tokens(self, special_tokens_dict: dict, replace_additional_special_tokens: bool = True) -> int:
        added = 0
        for key, value in special_tokens_dict.items():
            if key == "additional_special_tokens":
                for token in value:
                    if token not in self._vocab:
                        added += 1

                    self._add(token)
                    if token not in self.additional_special_tokens:
                        self.additional_special_tokens.append(token)
            else:
                if value not in self._vocab:
                    added += 1

                self._add(value)
                setattr(self, key, value)

        return added


class StubImageProcessor:
    """Emits MOSS-VL-shaped visual features without loading the real vision tower.

    Each image becomes a `[1, 2, 2]` patch grid, i.e. 4 patches of `3 * 1 * 14 * 14`.
    """

    patch_size = 14
    temporal_patch_size = 1
    merge_size = 2

    @property
    def feature_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size

    def __call__(self, images=None, videos=None, return_tensors: str = "pt", **kwargs) -> dict:
        import torch

        items = images if images is not None else videos
        grid = torch.tensor([[1, 2, 2]] * len(items))
        pixel_values = torch.randn(int(grid.prod(dim=1).sum()), self.feature_dim)
        key = "pixel_values" if images is not None else "pixel_values_videos"
        grid_key = "image_grid_thw" if images is not None else "video_grid_thw"
        return {key: pixel_values, grid_key: grid}


class StubProcessor:
    """Exposes only the token ids and tokenizer the MOSS-VL plugin reads."""

    def __init__(self, tokenizer: "StubTokenizer") -> None:
        self.tokenizer = tokenizer
        self.image_processor = StubImageProcessor()
        self.video_processor = StubImageProcessor()
        self.image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.video_token_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        self.vision_start_token_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_token_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
