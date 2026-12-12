#!/usr/bin/env python3
"""Generates the committed GPT-2 reference (harness/include/nab/tests/gpt2.h) with Hugging Face transformers.

Writes tests/reference/gpt2.json containing the prompt, its token ids, and the pinned model revision.
For each prefill length the test runs, it writes tests/reference/gpt2-<tokens>.f32 as two rows of 50257 little-endian float32 logits.
Row 0 holds the logits for the last prompt token after prefilling `tokens` tokens, and row 1 holds those for the next prompt token run as one decode step against the KV cache.
Both rows come from the model's own fp32 CPU forward pass independently of how the benchmark computes them.

Weights are loaded from assets/data/gpt2/model.safetensors (assets/fetch.py gpt2) so the reference uses the exact bytes the benchmark loads.
Only the tokenizer is fetched from Hugging Face at the same pinned revision.

Usage: python3 scripts/gpt2_reference.py [--python-env VENV]
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # openai-community/gpt2, as in assets/manifest.json
LENGTHS = [32, 64, 128]

# Public domain prose (Dickens, A Tale of Two Cities, 1859) produces confident logits for verification.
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


def load_gpt2_model(weights_path: pathlib.Path):
	"""Loads the pinned GPT-2 weights in fp32 CPU evaluation mode."""
	import safetensors.torch
	import torch
	import transformers

	torch.set_grad_enabled(False)
	torch.manual_seed(0)
	config = transformers.GPT2Config.from_pretrained("openai-community/gpt2", revision=REVISION)
	model = transformers.GPT2LMHeadModel(config).eval().float()
	state = safetensors.torch.load_file(str(weights_path))
	missing, unexpected = model.transformer.load_state_dict(state, strict=False)
	# Causal-mask buffers (attn.bias and attn.masked_bias) are not stored as weights.
	mask_suffixes = ("attn.bias", "attn.masked_bias")
	missing_weights = [name for name in missing if not name.endswith(mask_suffixes)]
	unexpected_weights = [name for name in unexpected if not name.endswith(mask_suffixes)]
	if missing_weights or unexpected_weights:
		sys.exit(f"weights do not match the model: missing {missing}, unexpected {unexpected}")
	model.tie_weights()
	return model


def write_logits_references(model, tokenizer, tokens: list[int], output_dir: pathlib.Path) -> None:
	"""Runs prefill and cached decode passes for each configured length and writes binary logit files."""
	import numpy
	import torch

	for length in LENGTHS:
		token_ids = torch.tensor([tokens[:length + 1]])
		prefill = model(token_ids[:, :length], use_cache=True)
		decode = model(token_ids[:, length:length + 1], past_key_values=prefill.past_key_values, use_cache=True)
		rows = numpy.stack([prefill.logits[0, -1].numpy(), decode.logits[0, -1].numpy()]).astype("<f4")
		# Cached decode must agree with a full forward pass to validate the reference.
		full = model(token_ids).logits[0, -1].numpy()
		max_error = numpy.abs(full - rows[1]).max()
		assert max_error < 1e-3, max_error
		rows.tofile(output_dir / f"gpt2-{length}.f32")
		top_tokens = [tokenizer.decode([int(index)]) for index in rows.argmax(axis=1)]
		print(f"gpt2-{length}.f32: next tokens {top_tokens!r}, logit range {rows.min():.2f}..{rows.max():.2f}")


def main() -> int:
	"""CLI entry point for generating the committed GPT-2 reference files."""
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--python-env", help="run inside this virtual environment (one with torch and transformers)")
	arguments = parser.parse_args()
	if arguments.python_env and pathlib.Path(sys.prefix).resolve() != pathlib.Path(arguments.python_env).resolve():
		python_binary = pathlib.Path(arguments.python_env) / "bin" / "python"
		return subprocess.call([str(python_binary), __file__], env={**os.environ, "VIRTUAL_ENV": arguments.python_env})

	import transformers

	weights_path = ROOT / "assets" / "data" / "gpt2" / "model.safetensors"
	if not weights_path.exists():
		sys.exit(f"{weights_path} is missing; run assets/fetch.py gpt2")
	model = load_gpt2_model(weights_path)
	tokenizer = transformers.GPT2TokenizerFast.from_pretrained("openai-community/gpt2", revision=REVISION)
	tokens = tokenizer(PROMPT)["input_ids"]
	if len(tokens) <= max(LENGTHS):
		sys.exit(f"the prompt is only {len(tokens)} tokens")

	output_dir = ROOT / "tests" / "reference"
	output_dir.mkdir(parents=True, exist_ok=True)
	(output_dir / "gpt2.json").write_text(json.dumps({
		"model": f"openai-community/gpt2@{REVISION}",
		"source": "scripts/gpt2_reference.py",
		"prompt": PROMPT,
		"tokens": tokens,
	}, indent=1) + "\n")
	write_logits_references(model, tokenizer, tokens, output_dir)
	return 0


if __name__ == "__main__":
	sys.exit(main())
