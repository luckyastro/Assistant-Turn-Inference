# Assistant-Turn-Inference

Chat inference for Qwen3 — base weights, a LoRA adapter, or a merged checkpoint.

Training renders a complete conversation and masks the prompt out of the loss.
Inference renders the identical left half and stops at the open assistant turn. The
model completes what training taught it to complete.

Work in progress.
