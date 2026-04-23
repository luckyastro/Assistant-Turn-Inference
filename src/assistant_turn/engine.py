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
    """Load the tokenizer, padded on the **left**.

    This is the one tokenizer setting that flips between training and inference, and
    getting it wrong is quiet rather than loud.

    Training pads right: sequences are complete, and the loss ignores padding via the
    label mask, so trailing pad tokens are harmless.

    Generation continues from the *last* position of the sequence. Pad on the right and
    that last position is a pad token — the model dutifully continues from padding, and
    every sequence in a batch except the longest produces nonsense. Padding left keeps
    every real sequence ending at the final index.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",
        trust_remote_code=model_args.trust_remote_code,
        cache_dir=model_args.cache_dir,
        token=model_args.hf_hub_token,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info_rank0("No pad token; using EOS for padding.")

    return tokenizer


def load_model(model_args: "ModelArguments", tokenizer: "PreTrainedTokenizer") -> "PreTrainedModel":
    """Load the base weights and, if configured, layer a LoRA adapter on top.

    The three shipped configs all land here:

    - no adapter, Hub id      -> the released model
    - no adapter, local path  -> a fully fine-tuned checkpoint
    - adapter set             -> base weights + `PeftModel.from_pretrained`

    The adapter is *not* merged. Keeping it separate costs a little latency and buys
    the ability to switch it off, which is what makes an A/B against the base model a
    one-line change rather than a second model load.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype="auto",
        device_map=model_args.device_map,
        trust_remote_code=model_args.trust_remote_code,
        cache_dir=model_args.cache_dir,
        token=model_args.hf_hub_token,
    )

    if model_args.adapter_name_or_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_args.adapter_name_or_path)
        logger.info_rank0(f"Loaded adapter: {model_args.adapter_name_or_path}")

    model.eval()
    model.requires_grad_(False)
    return model


@dataclass
class ChatEngine:
    """Holds the loaded model and turns messages into replies."""

    model: "PreTrainedModel"
    tokenizer: "PreTrainedTokenizer"
    template: Any
    generating_args: "GeneratingArguments"

    @classmethod
    def from_args(cls, model_args: "ModelArguments", generating_args: "GeneratingArguments") -> "ChatEngine":
        if model_args.template not in TEMPLATES:
            raise ValueError(f"Unknown template `{model_args.template}`. Available: {sorted(TEMPLATES)}.")

        tokenizer = load_tokenizer(model_args)
        template = TEMPLATES[model_args.template]
        # Registers the template's stop words and overrides EOS, exactly as training
        # does. Skip it and generation runs past <|im_end|> into the next fake turn.
        template.fix_special_tokens(tokenizer)
        model = load_model(model_args, tokenizer)
        return cls(
            model=model,
            tokenizer=tokenizer,
            template=template,
            generating_args=generating_args,
        )

    # ------------------------------------------------------------------- prompt

    def build_prompt(self, messages: list[dict[str, str]], system: str | None = None) -> list[int]:
        """Render the conversation up to the point the assistant should speak.

        This is the mirror of what the training processors do. Training renders the
        whole exchange and masks the prompt out of the loss::

            <|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\nhello<|im_end|>\\n
            |------------- masked to -100 -------------||------ supervised ------|

        Inference renders the identical left half and stops::

            <|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\n
                                                                    ^ generate from here

        Same template, same tokens, same boundary. The model completes what training
        taught it to complete, which only works because the two halves agree exactly —
        a template mismatch here is the single most common cause of a fine-tuned model
        that "forgot" its training.
        """
        # `encode_oneturn` splits at the last message, so an empty assistant turn is
        # appended purely to make the split land after the assistant prefix.
        with_open_turn = list(messages) + [{"role": "assistant", "content": ""}]
        prompt_ids, _ = self.template.encode_oneturn(self.tokenizer, with_open_turn, system, None)
        return prompt_ids

    # --------------------------------------------------------------- generation

    def _generation_kwargs(self, prompt_ids: list[int]) -> dict[str, Any]:
        input_ids = torch.tensor([prompt_ids], device=self.model.device)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            **self.generating_args.to_kwargs(),
        }

    def chat(self, messages: list[dict[str, str]], system: str | None = None) -> str:
        """Generate one complete reply."""
        prompt_ids = self.build_prompt(messages, system)
        with torch.inference_mode():
            output = self.model.generate(**self._generation_kwargs(prompt_ids))

        # `generate` returns the prompt followed by the completion; keep only the new part.
        new_tokens = output[0][len(prompt_ids) :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def stream_chat(self, messages: list[dict[str, str]], system: str | None = None) -> "Iterator[str]":
        """Generate a reply token by token.

        `generate` is blocking, so it runs on a worker thread and the streamer hands
        decoded text back through a queue. This is the whole of what a "streaming API"
        does underneath.
        """
        prompt_ids = self.build_prompt(messages, system)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = self._generation_kwargs(prompt_ids)
        kwargs["streamer"] = streamer

        thread = Thread(target=self._generate_in_thread, kwargs=kwargs, daemon=True)
        thread.start()
        yield from streamer
        thread.join()

    def _generate_in_thread(self, **kwargs: Any) -> None:
        with torch.inference_mode():
            self.model.generate(**kwargs)
