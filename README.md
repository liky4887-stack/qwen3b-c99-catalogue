# qwen3b-c99-catalogue

A comparison harness for the Qwen2.5-3B-Instruct Q4_K_M C99 inference engine. It builds
the engine at a given ref and the pinned llama.cpp reference (7b923e60, every SIMD
extension off, ubuntu 22.04), runs a prompt set through both, and records every
disagreement: the first step whose chosen token differs, the first step whose logits
differ, how large that difference is, and a repro command.

It changes no engine source. The engine repositories are cloned read-only at the refs the
workflow is dispatched with, and every run prints both SHAs it built.

## What a case compares

Both sides are fed the same token ids, taken from the reference tokenizer. The prompt is
decoded as one batch and each generated token one at a time, which is the reference
configuration pinned in `docs/reference-config.md` of the engine repo. The comparison is
the whole logit vector at every generated step - `--dump-logits-each` on the engine,
`GGUF_C99_STEPLOG` on the reference - not the sampled token stream, so a near-tie cannot
hide a numeric difference.

A case is `PASS` only when every step is compared, both sides wrote the number of step
files the case asked for, the chosen token never differs, and the worst logit error is
inside the frozen bound. A short or missing dump is `INCOMPLETE`, never a pass: a dump
flag that silently writes nothing would otherwise look like a perfect match.

Frozen bounds are not touched by anything here: the pass condition is the frozen
criterion (greedy tokens identical) and the frozen Q4_K/Q6_K tolerance (2e-2 max abs
logit error).

## Presets

| preset | cases |
| --- | --- |
| `quick` | 1 prompt, 4 tokens - the cheap check that a new commit still behaves |
| `smoke` | 2 prompts (English, Arabic), 8 tokens |
| `catalogue` | 16 prompts, 64 tokens - English, five Arabic, code, emoji, logic, and a 180-token prompt |
| `lengths` | 4 cases: English and Arabic at 200 and 300 generated tokens |
| `retry` | named prompts via `retry_ids`, `retry_gen` |

`shards` / `shard` split a preset across several runners; shard `k` of `n` takes every
n-th case.

## Running it

```
gh workflow run catalogue.yml --repo <owner>/qwen3b-c99-catalogue \
  -f preset=catalogue -f shards=8 -f shard=0
```

Each run prints a markdown table in its log and uploads `catalogue.json` plus the per-step
logit dumps. Those dumps are large - about 150 MB per two-case shard, because one step of
a 151,936-wide logit vector is 608 KB - so delete artifacts you no longer need.

## Cost, measured

The engine is scalar C99 and runs at about 0.19 generated tokens per second on a 2-core
runner, with roughly 5 s per prompt token, and the reference is in the same range. A
64-token case therefore costs about 15 minutes of runner time for both sides. Plan shards
around that rather than around the number of prompts.
