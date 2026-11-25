#!/usr/bin/env python3
"""Make the committed GPT-2 reference (harness/include/nab/tests/gpt2.h) with Hugging Face transformers.

    scripts/gpt2_reference.py --python-env ~/.cache/nab/gpt2-ref   # a venv with torch (CPU) and transformers

Writes tests/reference/gpt2.json -- the prompt, its token ids, and the pinned model revision -- and,
for each prefill length the test runs, tests/reference/gpt2-<tokens>.f32: two rows of 50257 float32
logits, little endian. Row 0 is the logits for the last prompt token after prefilling `tokens` of
them, row 1 those for the next prompt token run as one decode step against the KV cache, exactly the
two the benchmark's frame produces. Both come from the model's own forward pass in fp32 on the CPU,
with no attention to how the benchmark computes them.

The weights are assets/data/gpt2/model.safetensors (assets/fetch.py gpt2), loaded from that file so
the reference uses the same bytes the benchmark does. Only the tokenizer is fetched from Hugging Face,
at the same pinned revision.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # openai-community/gpt2, as in assets/manifest.json
LENGTHS = [32, 64, 128]

# Public domain (Dickens, A Tale of Two Cities, 1859): plain prose the model predicts well, so the
# logits it is checked on are confident ones
PROMPT = (
	"It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of "
	"foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, "
	"it was the season of Darkness, it was the spring of hope, it was the winter of despair, we had "
	"everything before us, we had nothing before us, we were all going direct to Heaven, we were all going "
	"direct the other way--in short, the period was so far like the present period, that some of its "
	"noisiest authorities insisted on its being received, for good or for evil, in the superlative degree "
	"of comparison only. There were a king with a large jaw and a queen with a plain face, on the throne of "
	"England; there were a king with a large jaw and a queen with a fair face, on the throne of France. In "
	"both countries it was clearer than crystal to the lords of the State preserves of loaves and fishes, "
	"that things in general were settled for ever."
)


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--python-env", help="run inside this virtual environment (one with torch and transformers)")
	args = ap.parse_args()
	if args.python_env and Path(sys.prefix).resolve() != Path(args.python_env).resolve():
		python = Path(args.python_env) / "bin" / "python"
		return subprocess.call([str(python), __file__], env={**os.environ, "VIRTUAL_ENV": args.python_env})

	import numpy as np
	import torch
	from safetensors.torch import load_file
	from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

	weights = ROOT / "assets" / "data" / "gpt2" / "model.safetensors"
	if not weights.exists():
		sys.exit(f"{weights} is missing; run assets/fetch.py gpt2")
	torch.set_grad_enabled(False)
	torch.manual_seed(0)
	config = GPT2Config.from_pretrained("openai-community/gpt2", revision=REVISION)
	model = GPT2LMHeadModel(config).eval().float()
	state = load_file(str(weights))
	missing, unexpected = model.transformer.load_state_dict(state, strict=False)
	# attn.bias / masked_bias are causal-mask buffers, not weights
	if [m for m in missing if not m.endswith(("attn.bias", "attn.masked_bias"))] or [u for u in unexpected if not u.endswith(("attn.bias", "attn.masked_bias"))]:
		sys.exit(f"weights do not match the model: missing {missing}, unexpected {unexpected}")
	model.tie_weights()
	tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2", revision=REVISION)
	tokens = tokenizer(PROMPT)["input_ids"]
	if len(tokens) <= max(LENGTHS):
		sys.exit(f"the prompt is only {len(tokens)} tokens")

	out = ROOT / "tests" / "reference"
	out.mkdir(parents=True, exist_ok=True)
	(out / "gpt2.json").write_text(json.dumps({
		"model": f"openai-community/gpt2@{REVISION}",
		"source": "scripts/gpt2_reference.py",
		"prompt": PROMPT,
		"tokens": tokens,
	}, indent=1) + "\n")
	for n in LENGTHS:
		ids = torch.tensor([tokens[:n + 1]])
		prefill = model(ids[:, :n], use_cache=True)
		decode = model(ids[:, n:n + 1], past_key_values=prefill.past_key_values, use_cache=True)
		rows = np.stack([prefill.logits[0, -1].numpy(), decode.logits[0, -1].numpy()]).astype("<f4")
		# The cached decode step has to agree with a full forward pass, or the reference itself is off
		full = model(ids).logits[0, -1].numpy()
		assert np.abs(full - rows[1]).max() < 1e-3, np.abs(full - rows[1]).max()
		rows.tofile(out / f"gpt2-{n}.f32")
		top = [tokenizer.decode([int(i)]) for i in rows.argmax(axis=1)]
		print(f"gpt2-{n}.f32: next tokens {top!r}, logit range {rows.min():.2f}..{rows.max():.2f}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
