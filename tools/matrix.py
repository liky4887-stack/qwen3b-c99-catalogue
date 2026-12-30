#!/usr/bin/env python3
"""Catalogue every place the C99 engine and pinned llama.cpp disagree on Qwen2.5-3B.

Both sides are fed the same token ids. The prompt is decoded as one batch and each
generated token is decoded one at a time, which is the configuration pinned in
docs/reference-config.md. For every prompt the script records:

  * the first step whose chosen token differs,
  * the first step whose logits differ at all,
  * how large that logit difference is and what the top-1 values were on each side,
  * whether every step's logits are bit-identical,
  * a copy-pasteable repro command.

Nothing is judged here; the script only measures and records. The pass/fail column uses
the frozen criterion (greedy tokens identical) and the frozen Q4_K/Q6_K tolerance
(2e-2 max abs logit error) without changing either.
"""

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

MODEL = os.environ.get("MODEL", "/tmp/models/model.gguf")
TOK = os.environ.get("TOK", "/tmp/tok")
REF = os.environ.get("REF", "/tmp/dump")
MINE = os.environ.get("MINE", "/workspace/engine/qwen2c99")
MINE_ALT = os.environ.get("MINE_ALT", "")
OUT = os.environ.get("OUT", "/tmp/out")
PRESET = os.environ.get("PRESET", "catalogue")
SYSTEM = os.environ.get("SYSTEM", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
TOL_ABS = float(os.environ.get("TOL_ABS", "2e-2"))

LONG_TEXT = (
    "The harbour at dusk is a study in slow motion. Fishing boats come in one after "
    "another, their engines dropping to an idle that carries across the water. Men on "
    "the quay count crates and argue about prices in voices that sound relaxed and are "
    "not. A boy sells tea from a tin pot, and the older men pretend not to want it and "
    "then buy it anyway. Somewhere behind the market a generator runs badly, coughing "
    "and recovering, and nobody turns to look because everybody already knows the sound. "
    "The light goes from gold to grey in about ten minutes, and by the time the last boat "
    "is tied up the whole quay is lit by one lamp on a pole. In one sentence, what time "
    "of day is it in this passage?"
)

PROMPTS = [
    ("en_hello", "en", "Say hi in five words."),
    ("en_math", "en", "What is 2+2? Answer with one digit."),
    ("en_capital", "en", "Name the capital of France."),
    ("en_count", "en", "Count from one to five."),
    ("en_sea", "en", "Write one short sentence about the sea."),
    ("en_list", "en", "List three colours, one per line."),
    ("ar_hello", "ar", "اكتب لي جملة قصيرة عن البحر."),
    ("ar_math", "ar", "ما هو ناتج ٢+٢؟ اكتب الرقم فقط."),
    ("ar_capital", "ar", "اذكر عاصمة ليبيا في كلمة واحدة."),
    ("ar_list", "ar", "اذكر ثلاث مدن ليبية."),
    ("ar_mixed", "ar", "اشرح في جملة واحدة الفرق بين iMessage و WhatsApp."),
    ("code_py", "en", "Write a Python function that returns the square of a number."),
    ("code_c", "en", "Write a C function that adds two integers."),
    ("logic", "en", "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no."),
    ("emoji", "en", "What does this emoji mean: 🐪 ? One sentence."),
    ("long_context", "en", LONG_TEXT),
]

BY_ID = {p[0]: p for p in PROMPTS}

PRESETS = {
    "quick": [("en_hello", 4)],
    "smoke": [("en_hello", 8), ("ar_hello", 8)],
    "catalogue": [(p[0], 64) for p in PROMPTS],
    # retry a named set: RETRY_IDS="code_py,ar_list" RETRY_GEN=64
    "retry": [(pid.strip(), int(os.environ.get("RETRY_GEN", "64")))
              for pid in os.environ.get("RETRY_IDS", "").split(",") if pid.strip()],
    # 200 and 300 generated tokens, one English and one Arabic prompt. The long-context
    # prompt is dropped here: its prefill alone costs 25 minutes at the engine's measured
    # 5 s per prompt token, and it adds nothing the 200/300 English case does not show.
    "lengths": [(pid, n) for pid in ("en_hello", "ar_hello") for n in (200, 300)],
}


def chat_text(prompt):
    return (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\n" + prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def tokenize(text):
    p = subprocess.run([TOK, MODEL], input=text.encode("utf-8"), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("tokenizer failed: " + p.stderr.decode("utf-8", "replace")[:400])
    return p.stdout.decode().split()


def run_ref(ids, n, stepdir, lastpath):
    os.makedirs(stepdir, exist_ok=True)
    env = dict(os.environ, GGUF_C99_STEPLOG=stepdir)
    t0 = time.time()
    p = subprocess.run(
        [REF, MODEL, str(n), lastpath],
        input=(" ".join(ids) + "\n").encode(),
        capture_output=True,
        env=env,
    )
    dt = time.time() - t0
    out = p.stdout.decode("utf-8", "replace")
    if p.returncode != 0:
        raise RuntimeError("reference failed rc=%d: %s" % (p.returncode, p.stderr.decode("utf-8", "replace")[:400]))
    gen = []
    for line in out.splitlines():
        if line.startswith("gen"):
            gen = line.split()[1:]
    return {"gen": gen, "seconds": round(dt, 1), "stdout_tail": out.splitlines()[-3:]}


def run_mine(ids, n, ctx, stepdir, binary=None):
    os.makedirs(stepdir, exist_ok=True)
    binary = binary or MINE
    t0 = time.time()
    p = subprocess.run(
        [binary, "run", "--model", MODEL, "--ids", " ".join(ids), "--ctx", str(ctx),
         "--max-tokens", str(n), "--no-stop", "--dump-logits-each", stepdir],
        capture_output=True,
    )
    dt = time.time() - t0
    out = p.stdout.decode("utf-8", "replace")
    if p.returncode != 0:
        raise RuntimeError("engine failed rc=%d: %s" % (p.returncode, p.stderr.decode("utf-8", "replace")[:400]))
    gen = []
    stats = {}
    for line in out.splitlines():
        if line.startswith("generated_ids"):
            gen = line.split()[1:]
        elif " " in line.strip():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0] in (
                    "load_time_s", "ttft_s", "generated_tokens",
                    "decode_tokens_per_s", "peak_rss_kb"):
                stats[parts[0]] = parts[1]
    return {"gen": gen, "seconds": round(dt, 1), "stats": stats}


def step_file(d, i):
    return os.path.join(d, "step%03d.bin" % i)


def compare_steps(refdir, minedir, n):
    rows = []
    for i in range(n):
        fa, fb = step_file(refdir, i), step_file(minedir, i)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            rows.append(None)
            continue
        a = np.fromfile(fa, dtype=np.float32)
        b = np.fromfile(fb, dtype=np.float32)
        if a.size != b.size or a.size == 0:
            rows.append(None)
            continue
        ta, tb = int(a.argmax()), int(b.argmax())
        rows.append({
            "step": i,
            "max_abs": float(np.max(np.abs(a - b))),
            "ref_tok": ta,
            "mine_tok": tb,
            "ref_top": float(a[ta]),
            "mine_top": float(b[tb]),
            "bits_equal": bool(np.array_equal(a, b)),
        })
    return rows


def repro(pid, prompt, ids, n, ctx):
    body = chat_text(prompt)
    return (
        "cat > /tmp/p_%s.txt <<'PROMPT'\n%sPROMPT\n"
        "ids=$(/tmp/tok model.gguf < /tmp/p_%s.txt | tr -d '\\n')\n"
        "GGUF_C99_STEPLOG=/tmp/ref_%s /tmp/dump model.gguf %d /tmp/ref_%s.bin <<< \"$ids\"\n"
        "./qwen2c99 run --model model.gguf --ids \"$ids\" --ctx %d --max-tokens %d --no-stop "
        "--dump-logits-each /tmp/mine_%s\n"
        "# prompt tokens: %d, context: %d"
    ) % (pid, body, pid, pid, n, pid, ctx, n, pid, len(ids), ctx)


def run_case(pid, prompt, n, tag=""):
    ids = tokenize(chat_text(prompt))
    ctx = len(ids) + n + 16
    refdir = os.path.join(OUT, "dumps", pid + tag, "ref")
    minedir = os.path.join(OUT, "dumps", pid + tag, "mine")
    ref = run_ref(ids, n, refdir, os.path.join(OUT, "dumps", pid + tag, "ref_last.bin"))
    mine = run_mine(ids, n, ctx, minedir)
    rows = compare_steps(refdir, minedir, n)

    # A step comparison must prove it compared the steps it claims to. A dump flag that
    # silently writes nothing would otherwise look like a perfect match, so the number of
    # step files on each side is counted and a short count is INCOMPLETE, never a pass.
    ref_files = len(glob.glob(os.path.join(refdir, "step*.bin")))
    mine_files = len(glob.glob(os.path.join(minedir, "step*.bin")))
    have = [r for r in rows if r]
    complete = len(have) == n and ref_files >= n and mine_files >= n
    first_tok = next((r["step"] for r in have if r["ref_tok"] != r["mine_tok"]), None)
    first_logit = next((r["step"] for r in have if not r["bits_equal"]), None)
    at = next((r for r in have if r["step"] == (first_tok if first_tok is not None else first_logit)), None)
    worst = max((r["max_abs"] for r in have), default=0.0)
    all_identical = bool(have) and all(r["bits_equal"] for r in have) and len(have) == n

    return {
        "id": pid,
        "n_prompt_tokens": len(ids),
        "gen": n,
        "ctx": ctx,
        "steps_compared": len(have),
        "ref_step_files": ref_files,
        "mine_step_files": mine_files,
        "complete": complete,
        "first_token_diff_step": first_tok,
        "first_logit_diff_step": first_logit,
        "max_abs_at_first_diff": None if at is None else round(at["max_abs"], 6),
        "first_diff_detail": None if at is None else {
            "ref_tok": at["ref_tok"], "mine_tok": at["mine_tok"],
            "ref_top": round(at["ref_top"], 4), "mine_top": round(at["mine_top"], 4),
        },
        "max_abs_over_all_steps": round(worst, 6),
        "logits_bit_identical": all_identical,
        "tokens_identical": first_tok is None,
        "within_frozen_tolerance": worst <= TOL_ABS,
        "verdict": ("INCOMPLETE" if not complete else
                    "PASS" if (first_tok is None and worst <= TOL_ABS) else "FAIL"),
        "ref_seconds": ref["seconds"],
        "mine_seconds": mine["seconds"],
        "mine_stats": mine["stats"],
        "repro": repro(pid, prompt, ids, n, ctx),
    }


def parity_check():
    """The two engine repositories must produce the same numbers as each other."""
    if not MINE_ALT:
        return None
    pid, _, prompt = BY_ID["en_hello"]
    ids = tokenize(chat_text(prompt))
    n, ctx = 8, len(ids) + 8 + 16
    a = os.path.join(OUT, "parity", "a")
    b = os.path.join(OUT, "parity", "b")
    run_mine(ids, n, ctx, a)
    run_mine(ids, n, ctx, b, binary=MINE_ALT)
    rows = compare_steps(a, b, n)
    have = [r for r in rows if r]
    return {
        "mine": MINE,
        "mine_alt": MINE_ALT,
        "steps": len(have),
        "expected_steps": n,
        "identical": len(have) == n and all(r["bits_equal"] for r in have),
        "max_abs": max((r["max_abs"] for r in have), default=None),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = PRESETS[PRESET]
    # a shard is a slice of the case list, so the matrix can be spread over several
    # runners: shard k of n takes every n-th case.
    shards = int(os.environ.get("SHARDS", "1"))
    shard = int(os.environ.get("SHARD", "0"))
    if shards > 1:
        cases = [c for i, c in enumerate(cases) if i % shards == shard]
    results = []
    for pid, n in cases:
        _, lang, prompt = BY_ID[pid]
        sys.stderr.write("== %s (%s) %d tokens\n" % (pid, lang, n))
        sys.stderr.flush()
        try:
            r = run_case(pid, prompt, n)
        except Exception as e:  # a crash is a finding, not a stop
            r = {"id": pid, "gen": n, "verdict": "ERROR", "error": str(e)}
        r["lang"] = lang
        results.append(r)
        sys.stderr.write("   %s first_tok=%s first_logit=%s max_abs=%s\n" % (
            r.get("verdict"), r.get("first_token_diff_step"), r.get("first_logit_diff_step"),
            r.get("max_abs_over_all_steps")))
        sys.stderr.flush()

    summary = {
        "preset": PRESET,
        "shard": "%d/%d" % (int(os.environ.get("SHARD", "0")), int(os.environ.get("SHARDS", "1"))),
        "model": MODEL,
        "engine": MINE,
        "engine_alt": MINE_ALT,
        "tolerance_abs": TOL_ABS,
        "pass": sum(1 for r in results if r.get("verdict") == "PASS"),
        "fail": sum(1 for r in results if r.get("verdict") == "FAIL"),
        "error": sum(1 for r in results if r.get("verdict") == "ERROR"),
        "cases": len(results),
        "results": results,
        "parity": parity_check(),
    }
    with open(os.path.join(OUT, "catalogue.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    print("")
    print("| case | lang | prompt tok | gen | first token diff | first logit diff | max abs @diff | max abs all | verdict |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r.get("id"), r.get("lang"), r.get("n_prompt_tokens"), r.get("gen"),
            r.get("first_token_diff_step"), r.get("first_logit_diff_step"),
            r.get("max_abs_at_first_diff"), r.get("max_abs_over_all_steps"), r.get("verdict")))
    print("")
    print("pass %(pass)d / fail %(fail)d / error %(error)d of %(cases)d cases" % summary)
    if summary["parity"]:
        print("engine parity: %s" % json.dumps(summary["parity"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
