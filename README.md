# qwen3b-c99-catalogue

FIND-side harness for the Qwen2.5-3B Q4_K_M C99 engine. It builds the engine at a given
ref and the pinned llama.cpp reference (7b923e6, every SIMD extension off, ubuntu:22.04),
runs a prompt set through both, and records every disagreement: first differing step,
first differing logit, the size of that difference, and a repro command.

It changes no engine source. The engine repositories are cloned read-only at the refs the
workflow is dispatched with.

Presets: `smoke` (2 prompts, 8 tokens), `catalogue` (16 prompts including Arabic, 64
tokens), `lengths` (3 prompts at 200 and 300 tokens).

Results land in the run log as a markdown table and in the `catalogue-*` artifact as
`catalogue.json` plus the per-step logit dumps.

Frozen bounds are unchanged: the pass column is the frozen criterion (greedy tokens
identical) and the frozen Q4_K/Q6_K tolerance (2e-2 max abs logit error).
