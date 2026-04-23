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

"""Config parsing and prompt rendering for the two inference projects.

No weights are loaded anywhere in here. The thing worth testing is the prompt boundary:
inference must render exactly the left half of what training rendered, and stop.
"""

import json
import os

import pytest

from assistant_turn.args import GeneratingArguments, get_infer_args


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(PROJECT_ROOT, "configs")


def _as_json(tmp_path, **config):
    path = tmp_path / "infer.json"
    path.write_text(json.dumps(config))
    return str(path)


# --------------------------------------------------------------------- configs


@pytest.mark.parametrize("name", ["infer_qwen3", "infer_qwen3_full_sft"])
def test_text_configs_parse(name):
    model_args, generating_args = get_infer_args([os.path.join(CONFIGS, f"{name}.yaml")])
    assert model_args.template == "qwen3_nothink"
    assert model_args.infer_backend == "huggingface"
    assert generating_args.max_new_tokens == 512


def test_lora_config_names_an_adapter_and_a_base_model():
    """The adapter config is the base config plus one line — that is the whole point."""
    with open(os.path.join(CONFIGS, "infer_qwen3_lora_sft.yaml")) as f:
        import yaml

        lora = yaml.safe_load(f)

    with open(os.path.join(CONFIGS, "infer_qwen3.yaml")) as f:
        base = yaml.safe_load(f)

    assert set(lora) - set(base) == {"adapter_name_or_path"}
    assert lora["model_name_or_path"] == base["model_name_or_path"]


def test_missing_adapter_directory_is_rejected(tmp_path):
    """A path that does not exist is caught before the model download starts."""
    config = _as_json(
        tmp_path,
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        adapter_name_or_path=str(tmp_path / "nope"),
    )
    with pytest.raises(ValueError, match="Adapter directory not found"):
        get_infer_args([config])


@pytest.mark.parametrize("backend", ["vllm", "sglang", "ktransformers"])
def test_other_backends_are_rejected_with_a_reason(tmp_path, backend):
    config = _as_json(
        tmp_path,
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        infer_backend=backend,
    )
    with pytest.raises(ValueError, match="not rebuilt here"):
        get_infer_args([config])


def test_a_training_key_is_rejected(tmp_path):
    """Passing a training config by mistake should fail loudly, not half-work."""
    config = _as_json(tmp_path, model_name_or_path="x", stage="sft", finetuning_type="lora")
    with pytest.raises(ValueError, match="Unknown config keys"):
        get_infer_args([config])


def test_greedy_decoding_drops_the_sampling_knobs():
    """transformers warns when temperature is set under do_sample=False; do not set it."""
    kwargs = GeneratingArguments(do_sample=False).to_kwargs()
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert GeneratingArguments(do_sample=True).to_kwargs()["temperature"] == 0.7
