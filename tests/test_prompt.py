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

"""What the model actually receives.

The property under test is the one the project is named for: a rendered prompt ends at
the open assistant turn, and nowhere else. Training masked everything up to that point;
inference generates from it. If the two disagree the weights are fine and the answers
are not.

No weights are loaded here. A stub tokenizer with a real ChatML round-trip is enough.
"""

import pytest
from stubs import StubTokenizer

from assistant_turn.args import GeneratingArguments
from assistant_turn.engine import ChatEngine
from assistant_turn.extras import TEMPLATES


@pytest.fixture
def engine():
    tokenizer = StubTokenizer()
    template = TEMPLATES["qwen3_nothink"]
    template.fix_special_tokens(tokenizer)
    return ChatEngine(model=None, tokenizer=tokenizer, template=template, generating_args=GeneratingArguments())


def test_prompt_ends_at_the_assistant_boundary(engine):
    """The single most important property in this project.

    Training renders prompt + response and masks the prompt. Inference renders the
    identical prompt and stops. If these two ever disagree, a fine-tuned model behaves
    as though it were never fine-tuned.
    """
    ids = engine.build_prompt([{"role": "user", "content": "hi"}])
    text = engine.tokenizer.decode(ids)
    assert text.endswith("<|im_start|>assistant\n")
    assert "hi" in text


def test_multi_turn_prompt_replays_the_whole_conversation(engine):
    ids = engine.build_prompt(
        [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]
    )
    text = engine.tokenizer.decode(ids)
    assert text.count("<|im_start|>assistant") == 2, "the earlier reply plus the open turn"
    assert text.endswith("<|im_start|>assistant\n")
    assert "two" in text, "history is re-sent on every turn; nothing is cached between calls"


def test_the_open_assistant_turn_contributes_no_content(engine):
    """The empty assistant message exists only to move the split point."""
    ids = engine.build_prompt([{"role": "user", "content": "hi"}])
    text = engine.tokenizer.decode(ids)
    assert not text.endswith("<|im_end|>\n"), "the final turn must stay open"
