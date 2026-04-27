# Assistant-Turn-Inference

Chat inference for Qwen3 — base weights, a LoRA adapter, or a merged checkpoint.

## The assistant turn

Training renders a **complete** conversation and masks the prompt out of the loss:

```
<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n
|------------- masked to -100 -------------||------ supervised ------|
```

Inference renders the **identical left half** and stops:

```
<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n
                                                      ^ generate from here
```

Same `Template` object, same tokens, same boundary. The model completes what training
taught it to complete — which only works because the two agree exactly.

Everything in this repository exists to get that boundary right and let you check it.

```bash
make prompt
```

```
template:   qwen3_nothink
tokens:     12
rendered prompt (repr, so the boundaries are visible):
  '<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n'

The model generates starting immediately after that final newline.
```

**No weights are loaded.** That command takes two seconds and it is the fastest way to
diagnose the most common failure in fine-tuning: a model that behaves as though it were
never trained. The weights are usually fine — they are simply never being asked the
question they were trained on. A template mismatch, a missing turn marker, a stray
system message, and generation starts from a boundary the model has never seen.

## Three weight sources, one code path

```bash
make chat        # released Qwen3-4B
make chat-lora   # base + a LoRA adapter you trained
make chat-full   # a fully fine-tuned checkpoint
```

| Config | Difference |
|---|---|
| `infer_qwen3.yaml` | — the baseline |
| `infer_qwen3_lora_sft.yaml` | `+ adapter_name_or_path` |
| `infer_qwen3_full_sft.yaml` | `model_name_or_path` is a local directory |

The third is worth a moment: loading a local fully-tuned checkpoint is **identical** to
loading from the Hub. A merged adapter loads exactly this way too. Only the second does
anything special, and PEFT does it in one line.

The adapter is deliberately **not** merged at load. That costs a little latency and buys
the ability to turn it off, which makes an A/B against the base model a config change
rather than a second model download. Run `make chat` and `make chat-lora` against the
same questions — the difference between the answers is what your training did.

## Three things inference does differently from training

**Padding flips to the left.** Training pads right: sequences are complete and the label
mask ignores the padding. Generation continues from the *last* position, so a
right-padded sequence continues from a pad token. `load_tokenizer` sets
`padding_side="left"`.

**Four argument dataclasses become two.** There is no dataset and no optimizer.
`GeneratingArguments` replaces them — `temperature`, `top_p`, `max_new_tokens`. None
touch the weights; all change the answer, which is why two people running "the same
model" can disagree about what it says.

**The template registers stop words.** `fix_special_tokens` overrides EOS to
`<|im_end|>`. Skip it and generation runs straight past the end of the reply into a
hallucinated next turn.

## Quick start

```bash
bash scripts/00_setup_env.sh    # or: make setup
make prompt                     # works on CPU, no download beyond the tokenizer
make chat                       # needs a GPU
```

```bash
make test       # 12 tests, CPU-only, no weights
```

`configs/infer_qwen3_lora_sft.yaml` points at `saves/qwen3-4b/lora/sft`, which will not
exist in a fresh clone. The config check says so by name rather than failing later.

## Layout

```
src/assistant_turn/
  args.py      ModelArguments + GeneratingArguments, parsing and validation
  engine.py    load_tokenizer, load_model, build_prompt, chat, stream_chat
  cli.py       chat / ask / prompt
  extras/
    template.py    the qwen3_nothink template — the one thing shared with training
    formatter.py   slot formatters the template is built from
    types.py       SLOTS and Role
    logging.py     rank-aware logging

configs/   three recipes: base, adapter, merged
scripts/   00 setup
tests/     12 tests; nothing loads a model
```

Deliberately small. A training project needs dataset merging, label masking, loss
plotting, parameter counting. None of it applies once the weights are fixed.

## Scope

| Not supported | Why |
|---|---|
| `infer_backend` other than `huggingface` | vLLM, SGLang and KTransformers each replace the whole generation path with their own scheduler and KV cache. That is a different project, not a flag. |
| batched inference | The engine takes one conversation. Batching is where left-padding stops being a footnote. |
| an HTTP server | `stream_chat` is the generator an API would wrap; the wrapping is not the interesting part. |
| vision models | The prompt boundary is the same, but images need a whole multimodal layer. |

## A note on what has been run

Config parsing and prompt rendering are verified against the real Qwen3 tokenizer, and
the test suite covers both. **Generation itself has not been exercised** — it was
developed without a GPU. The `generate` loop is read-but-not-run.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
