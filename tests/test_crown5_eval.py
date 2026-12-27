"""Local unit tests for Nagi Crown 5-Suite benchmark harness (zero GPU spend)."""

from __future__ import annotations

import base64
import json
import pickle
import random
import zlib
from pathlib import Path

import pytest

from nagi_quant.crown5_eval import (
    RULER_TASKS,
    _load_completed_keys,
    _run_lcb_single,
    build_lcb_prompt,
    build_ruler_item,
    decode_lcb_tests,
    detect_repetition_loop,
    exact_mcnemar_p,
    extract_python_code,
    has_harmony_leak,
    merge_evalplus_prompt_context,
    paired_bootstrap_ci,
    parse_llama_perplexity_output,
    score_ruler_prediction,
)


def test_extract_python_code_and_harmony_leak():
    raw = (
        "Here is the solution:\n```python\nimport math\ndef add(a, b):\n    return a + b\n```\n"
        "Example test:\n```python\ndef test_add():\n    assert add(1, 2) == 3\n```\n"
        "Output:\n```\n3\n```\n"
    )
    assert extract_python_code(raw) == "import math\ndef add(a, b):\n    return a + b"
    assert not has_harmony_leak(raw)
    assert has_harmony_leak("<|channel|>analysis\nstep 1<|message|>hello")

    # Helper preservation for HumanEval/32-style prompts
    prompt = "import math\n\ndef poly(xs, x):\n    return sum(c * x**i for i, c in enumerate(xs))\n\ndef find_zero(xs):\n    pass\n"
    sol = "def find_zero(xs):\n    return poly(xs, 0.0)\n"
    merged = merge_evalplus_prompt_context(prompt, sol, "find_zero", "humaneval")
    assert "def poly(xs, x):" in merged and "def find_zero(xs):" in merged


def test_loop_detector():
    normal = " ".join(f"word{i}" for i in range(120))
    assert not detect_repetition_loop(normal)[0]
    looped = ("the quick brown fox jumps over the lazy dog again and again every single day now " * 8)
    assert detect_repetition_loop(looped)[0]


def test_ruler_all_13_tasks_and_scorer():
    rng = random.Random(1234)
    essay = [f"Paragraph {i}: Modern systems engineering requires rigorous verification and clean modular design across layers." for i in range(60)]
    squad = [(f"What city is tower {i} in?", f"Tower {i} stands in City{i} built in 19{i:02d}.", [f"City{i}"]) for i in range(40)]
    hotpot = [(f"Who founded Lab{i}?", [f"Lab{i}\nLab{i} was led by Alice{i}.", f"Alice{i}\nAlice{i} founded Lab{i} in 2020."], [f"Alice{i}"]) for i in range(40)]
    tok_fn = lambda s: len(s.split())

    for tname, fam, metric in RULER_TASKS:
        item = build_ruler_item(tname, 1024, 0, tok_fn, essay, squad, hotpot, rng)
        assert item["prompt_tokens"] <= 1024 - 256
        assert item["prompt_tokens"] >= int(0.70 * (1024 - 320))
        assert len(item["references"]) >= 1
        # Perfect prediction scores 1.0; empty scores 0.0
        perfect = ", ".join(item["references"])
        assert score_ruler_prediction(perfect, item["references"], metric) == pytest.approx(1.0)
        assert score_ruler_prediction("", item["references"], metric) == 0.0
        # Partial match for multi-reference "all" tasks
        if metric == "all" and len(item["references"]) >= 2:
            half = item["references"][0]
            sc = score_ruler_prediction(half, item["references"], metric)
            assert 0.0 < sc < 1.0


def test_lcb_decode_and_execution():
    tests = [
        {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
        {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
    ]
    encoded = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("ascii")
    dec = decode_lcb_tests(encoded)
    assert dec == tests

    ok_code = "from __future__ import annotations\na, b = map(int, input().split())\nprint(a + b)\n"
    assert _run_lcb_single((ok_code, dec, "", 3.0))[0] is True

    bad_code = "a, b = map(int, input().split())\nprint(a - b)\n"
    assert _run_lcb_single((bad_code, dec, "", 3.0))[0] is False

    inf_code = "while True: pass\n"
    ok, why = _run_lcb_single((inf_code, dec, "", 0.5))
    assert not ok and "timeout" in why

    # Functional test case
    func_tests = [{"input": "[1, 2, 3]\n4\n", "output": "10", "testtype": "functional"}]
    func_code = "class Solution:\n    def solve(self, arr, k):\n        return sum(arr) + k\n"
    assert _run_lcb_single((func_code, func_tests, "solve", 3.0))[0] is True

    p_str = build_lcb_prompt({"question_content": "Add two numbers", "starter_code": ""})
    assert "stdin" in p_str.lower()


def test_llama_perplexity_parser():
    # Exact upstream llama.cpp/tools/perplexity/perplexity.cpp stdout format
    sample = """
    Final estimate: PPL = 5.4321 +/- 0.0312
    Mean    KLD:   0.089412 ±   0.001234
    Maximum KLD:   6.123456
    99.0%   KLD:   0.742100
    Same top p: 89.420 ±  0.180 %
    RMS Δp    :  4.120 ±  0.045 %
    """
    parsed = parse_llama_perplexity_output(sample)
    assert parsed["ppl"] == pytest.approx(5.4321)
    assert parsed["mean_kld"] == pytest.approx(0.089412)
    assert parsed["max_kld"] == pytest.approx(6.123456)
    assert parsed["p99_kld"] == pytest.approx(0.7421)
    assert parsed["same_top1_pct"] == pytest.approx(89.42)
    assert parsed["rms_dp_pct"] == pytest.approx(4.12)


def test_paired_stats_and_checkpoint_resume(tmp_path: Path):
    assert exact_mcnemar_p(10, 0) < 0.005
    assert exact_mcnemar_p(5, 5) == pytest.approx(1.0)
    ci = paired_bootstrap_ci([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 0, 0], n_boot=2000)
    assert ci["delta"] == pytest.approx(0.6)
    assert ci["ci95"][0] > 0.0

    jl = tmp_path / "evalplus_gens.jsonl"
    jl.write_text(
        json.dumps({"task_id": "HE/0", "sample_idx": 0, "error": None}) + "\n"
        + json.dumps({"task_id": "HE/1", "sample_idx": 0, "error": "timeout"}) + "\n",
        encoding="utf-8",
    )
    done = _load_completed_keys([jl])
    assert ("HE/0", 0) in done
    assert ("HE/1", 0) not in done
