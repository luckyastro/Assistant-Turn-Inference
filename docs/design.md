# Design notes

Why the code looks the way it does. Read [README.md](../README.md) first.

## The whole project is one function

`engine.py::build_prompt` is nine lines and everything else is scaffolding around it:

```python
with_open_turn = list(messages) + [{"role": "assistant", "content": ""}]
prompt_ids, _ = self.template.encode_oneturn(self.tokenizer, with_open_turn, system, None)
return prompt_ids
```

The empty assistant message is the trick. `encode_oneturn` splits at the **last**
message and returns `(everything before, the last one)`. Appending an empty assistant
turn moves that split point so the prompt half ends *after* the assistant prefix and
before any content:

```
<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n
                                └── the empty turn contributed only this
```

Without it, `encode_oneturn` splits before the user's message and the prompt ends at
`<|im_end|>\n` — a closed turn. The model then does the only sensible thing with a
closed conversation: it opens a new one and writes the user's next message itself.

`test_the_open_assistant_turn_contributes_no_content` pins that the prompt does not end
on `<|im_end|>\n`.

## Padding side is not a preference

| | training | inference |
|---|---|---|
| `padding_side` | `"right"` | `"left"` |

Training pads right because sequences are complete and the label mask ignores padding —
trailing pad tokens cost compute and nothing else.

Generation continues from the last position of the sequence. Pad on the right and that
position holds a pad token, so the model continues from padding. With batch size one
you may never notice; the sequence has no padding to speak of. In a batch, every
sequence except the longest produces nonsense.

This is a one-word change with no error attached to getting it wrong, which is a
combination worth being suspicious of.

## The template is the contract

`fix_special_tokens` does two things that matter:

1. **Overrides EOS to `<|im_end|>`.** The tokenizer's default EOS is not what Qwen3 was
   trained to end a turn with. Without the override `generate` never sees its stop
   condition and runs to `max_new_tokens`, producing the reply followed by a fabricated
   next turn.
2. **Registers the stop words as special tokens**, so they survive tokenization as
   single ids rather than being split into pieces.

Both were done during training. Not doing them here is the same class of bug as using
the wrong template: the model is fine, the harness is asking it the wrong question.

## Generation settings are not decoration

`GeneratingArguments.to_kwargs` drops `temperature`, `top_p` and `top_k` when
`do_sample=False`. Greedy decoding ignores them, and transformers emits a warning for
each one that is set — three warnings on every call, which trains the reader to ignore
warnings.

More importantly: these are the settings that make an inference run irreproducible.
`do_sample=True` with `temperature=0.7` means the same prompt gives different answers.
When comparing a fine-tune against a base model, set `do_sample=False` first — otherwise
you are comparing two samples, not two models.

## What `extras/` does not contain

Everything a training project needs and this one does not:

- no dataset merging, splitting, or caching
- no label masking — there are no labels
- no loss plotting — there is no loss
- no parameter counting or dtype negotiation — nothing is being optimized

What survives is the template, the formatters it is built from, `SLOTS` and `Role`, and
logging. The thinness is informative: it is a measure of how much of a training codebase
exists to compute a gradient.

## Testing without a model

12 tests, ~3 seconds, no weights. `tests/stubs.py` provides a tokenizer with a real
ChatML round-trip, which is enough to assert what the rendered prompt looks like.

The prompt tests are the ones worth reading. Everything else — the config parsing, the
rejected backends, the missing-adapter check — is guardrails around a nine-line function.

Generation is not tested, because testing it would require a model. See the note at the
end of the README about what has and has not actually been run.
