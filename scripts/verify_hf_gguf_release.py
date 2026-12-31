#!/usr/bin/env python3
"""
Automated Hugging Face GGUF Release & Discoverability Verification Gate.

Usage:
    python3 scripts/verify_hf_gguf_release.py nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF
    python3 scripts/verify_hf_gguf_release.py nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF --tags IQ2_XXS
    python3 scripts/verify_hf_gguf_release.py --all-flagships

Checks (stdlib-only, zero local disk usage):
  1. YAML metadata parity vs upstream base_model (pipeline_tag, library_name=gguf, license, base_model_relation).
  2. High-recall discovery tags & README 1-command Quick Start (-hf, LM Studio, collection link).
  3. Companion packaging (LICENSE, SHA256SUMS 100% LFS-OID parity, mmproj on multimodal models, dflash notice).
  4. Live HF OCI v2 manifest probe under both `llama-cpp` and `Ollama` user-agents.
  5. Live HF task-filtered search visibility (`filter=<pipeline_tag>`).
  6. Membership in the flagship NAGI-QUANT Hugging Face Collection.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

FLAGSHIP_COLLECTION_SLUG = (
    "nagisanzeninz/nagi-quant-flagship-stock-gguf-releases-6b35f795faf1e40e5735d8b0"
)
DEFAULT_FLAGSHIPS = [
    ("nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF", ["IQ2_XXS", "Q2_K_XL", "IQ4_XS"]),
    ("nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF", ["IQ2_XXS"]),
]


def http_get(url: str, ua: str = "nagi-release-verifier/1.0") -> Tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def fetch_json(url: str, ua: str = "nagi-release-verifier/1.0") -> Dict[str, Any]:
    st, body = http_get(url, ua=ua)
    if st != 200:
        raise RuntimeError(f"GET {url} returned HTTP {st}: {body[:200]}")
    return json.loads(body)


def verify_repo(repo_id: str, expected_tags: Optional[List[str]] = None) -> int:
    fails: List[str] = []
    warns: List[str] = []
    passes: List[str] = []

    def ok(msg: str) -> None:
        passes.append(msg)

    def warn(msg: str) -> None:
        warns.append(msg)

    def fail(msg: str) -> None:
        fails.append(msg)

    print("=" * 72)
    print(f"VERIFYING HF GGUF RELEASE: {repo_id}")
    print("=" * 72)

    meta = fetch_json(f"https://huggingface.co/api/models/{repo_id}")
    card = meta.get("cardData") or {}
    tags = set(meta.get("tags") or [])

    # 1. Base model lineage & parity
    base_models = card.get("base_model")
    if isinstance(base_models, str):
        base_models = [base_models]
    if not base_models:
        fail("Missing `base_model` in YAML frontmatter")
        base_meta: Dict[str, Any] = {}
    else:
        base_id = base_models[0]
        ok(f"base_model linked: {base_id}")
        base_meta = fetch_json(f"https://huggingface.co/api/models/{base_id}")

    if card.get("base_model_relation") == "quantized":
        ok("base_model_relation == 'quantized'")
    else:
        fail(f"Expected base_model_relation='quantized', got {card.get('base_model_relation')!r}")

    pipe = meta.get("pipeline_tag")
    base_pipe = base_meta.get("pipeline_tag")
    if not pipe:
        fail(f"pipeline_tag is null (upstream base_model has {base_pipe!r}) — invisible in task filters!")
    elif base_pipe and pipe != base_pipe:
        warn(f"pipeline_tag={pipe!r} differs from base_model={base_pipe!r}")
    else:
        ok(f"pipeline_tag == {pipe!r} (matches base_model)")

    lib = meta.get("library_name")
    if lib == "gguf":
        ok("library_name == 'gguf'")
    else:
        fail(f"Expected library_name='gguf', got {lib!r}")

    lic = card.get("license")
    base_lic = (base_meta.get("cardData") or {}).get("license")
    if base_lic and lic != base_lic:
        fail(f"license={lic!r} mismatches upstream base_model license={base_lic!r}")
    elif not lic:
        fail("Missing license in YAML frontmatter")
    else:
        ok(f"license == {lic!r} (matches base_model)")

    # 2. Tree, LICENSE, mmproj, SHA256SUMS parity
    tree = fetch_json(f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true")
    by_path = {item["path"]: item for item in tree}
    gguf_files = sorted(p for p in by_path if p.endswith(".gguf"))

    if "LICENSE" in by_path:
        ok("LICENSE file present")
    else:
        fail("Missing LICENSE file at repo root")

    is_multimodal = pipe == "image-text-to-text"
    mmprojs = [p for p in gguf_files if "mmproj" in p.lower()]
    if is_multimodal:
        if mmprojs:
            ok(f"Multimodal mmproj bundled: {mmprojs}")
        else:
            fail("Multimodal model (image-text-to-text) is missing mmproj-*.gguf at repo root")

    dflash_files = [p for p in gguf_files if "dflash" in p.lower()]
    if dflash_files:
        non_root_dflash = [p for p in dflash_files if "/" in p]
        if non_root_dflash:
            fail(f"DFlash drafter not at repo root ({non_root_dflash}) — llama.cpp find_best_sibling() will skip it!")
        else:
            ok(f"DFlash speculative drafter bundled at repo root: {dflash_files}")
    else:
        warn("No dflash speculative drafter bundled (optional)")

    if "SHA256SUMS" not in by_path:
        fail("Missing SHA256SUMS at repo root")
    else:
        st, sha_txt = http_get(f"https://huggingface.co/{repo_id}/raw/main/SHA256SUMS")
        if st != 200:
            fail(f"Could not read SHA256SUMS (HTTP {st})")
        else:
            parsed: Dict[str, str] = {}
            for line in sha_txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2:
                    parsed[parts[1].lstrip("*")] = parts[0].lower()
            mismatches = []
            missing = []
            for p in gguf_files:
                oid = ((by_path[p].get("lfs") or {}).get("oid") or "").lower()
                if p not in parsed:
                    missing.append(p)
                elif parsed[p] != oid:
                    mismatches.append((p, parsed[p][:12], oid[:12]))
            if missing or mismatches:
                fail(f"SHA256SUMS drift: missing={missing}, mismatches={mismatches}")
            else:
                ok(f"SHA256SUMS matches 100% ({len(gguf_files)}/{len(gguf_files)} GGUF files)")

    # 3. README conversion hygiene
    st, readme = http_get(f"https://huggingface.co/{repo_id}/raw/main/README.md")
    if st != 200:
        fail(f"Could not fetch README.md (HTTP {st})")
    else:
        rl = readme.lower()
        for kw, label in [
            ("-hf ", "1-command `llama-server -hf` Quick Start"),
            ("lms get", "LM Studio `lms get` Quick Start"),
            ("huggingface.co/collections/nagisanzeninz/", "NAGI-QUANT Collection cross-link"),
        ]:
            if kw in rl:
                ok(f"README includes {label}")
            else:
                warn(f"README missing {label}")

    # 4. OCI v2 Manifest probes (llama-cpp & Ollama)
    probe_tags = ["latest"] + list(expected_tags or [])
    for tag in probe_tags:
        st, body = http_get(
            f"https://huggingface.co/v2/{repo_id}/manifests/{tag}", ua="llama-cpp"
        )
        if st == 200:
            j = json.loads(body)
            gf = (j.get("ggufFile") or {}).get("rfilename")
            mf = (j.get("mmprojFile") or {}).get("rfilename")
            if is_multimodal and not mf:
                fail(f"OCI llama-cpp :{tag} resolved gguf={gf} but mmprojFile is None!")
            else:
                ok(f"OCI llama-cpp :{tag} -> gguf={gf}, mmproj={mf}")
        else:
            fail(f"OCI llama-cpp :{tag} failed HTTP {st}: {body[:160]}")

    st_ol, body_ol = http_get(
        f"https://huggingface.co/v2/{repo_id}/manifests/latest", ua="Ollama/0.6.0"
    )
    if st_ol == 200:
        ok("OCI Ollama :latest -> HTTP 200 (direct `ollama run hf.co/...` supported)")
    else:
        warn(f"OCI Ollama :latest -> HTTP {st_ol} (expected if sharded GGUF): {body_ol[:140]}")

    # 5. Live task-filtered HF search visibility
    if pipe:
        short_name = repo_id.split("/", 1)[1]
        q = urllib.parse.urlencode({"search": short_name, "filter": pipe, "limit": 10})
        res = fetch_json(f"https://huggingface.co/api/models?{q}")
        found_ids = [x.get("id") for x in res]
        if repo_id in found_ids:
            ok(f"HF task-filtered search (filter={pipe}) returned {repo_id}")
        else:
            fail(f"HF task-filtered search (filter={pipe}, q={short_name}) did NOT return {repo_id}")

    # 6. Flagship Collection membership
    try:
        col = fetch_json(f"https://huggingface.co/api/collections/{FLAGSHIP_COLLECTION_SLUG}")
        col_ids = [it.get("id") for it in col.get("items", [])]
        if repo_id in col_ids:
            ok(f"Listed in flagship collection ({len(col_ids)} items)")
        else:
            warn(f"Not listed in flagship collection {FLAGSHIP_COLLECTION_SLUG}")
    except Exception as e:
        warn(f"Could not verify collection membership: {e}")

    print("\n--- RESULTS ---")
    for m in passes:
        print(f"  [PASS] {m}")
    for m in warns:
        print(f"  [WARN] {m}")
    for m in fails:
        print(f"  [FAIL] {m}")
    print(f"SUMMARY for {repo_id}: {len(passes)} PASS, {len(warns)} WARN, {len(fails)} FAIL\n")
    return len(fails)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Hugging Face GGUF release discoverability invariants.")
    ap.add_argument("repo_id", nargs="?", help="Hugging Face model repo id (e.g. nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF)")
    ap.add_argument("--tags", nargs="*", default=[], help="Quant tags to probe on HF OCI v2 manifest (e.g. IQ2_XXS Q2_K_XL)")
    ap.add_argument("--all-flagships", action="store_true", help="Verify all flagship NAGI-QUANT HF GGUF releases")
    args = ap.parse_args()

    total_fails = 0
    if args.all_flagships:
        for rid, qtags in DEFAULT_FLAGSHIPS:
            total_fails += verify_repo(rid, qtags)
    elif args.repo_id:
        total_fails += verify_repo(args.repo_id, args.tags)
    else:
        ap.error("Provide a repo_id or --all-flagships")
    return 1 if total_fails > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
