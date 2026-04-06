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

"""Chat inference for Qwen3 — base weights, LoRA adapter, or merged checkpoint.

Fine-tuning answers "how do the weights change?". This answers the question that comes
after: **given weights, how do you actually talk to the model?**

Three of the shipped inference configs are the same code path with different weights::

    qwen3.yaml           model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
    qwen3_lora_sft.yaml  ... plus adapter_name_or_path: saves/.../lora/sft
    qwen3_full_sft.yaml  model_name_or_path: saves/qwen3-4b/full/sft

Base, base-plus-adapter, and a fully fine-tuned checkpoint. Loading is the only thing
that differs, which is why they are three configs over one project rather than three
projects.

The name is the idea. Training renders a *complete* conversation — prompt and response
— and masks the prompt out of the loss. Inference renders only the prompt, ending at the
point where the assistant turn opens, and asks the model to produce the rest::

    training:   <|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\nhello<|im_end|>\\n
                                                                        ^^^^^ supervised

    inference:  <|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\n
                                                                        ^ generate from here

The same `Template` object produces both. See `engine.py::build_prompt`.

Layered small on purpose::

    cli > engine > args > extras (template, formatters, logging)
"""

__version__ = "0.1.0"
