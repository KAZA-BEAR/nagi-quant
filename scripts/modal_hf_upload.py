"""Zero-disk, low-cost Modal CPU-only (2c-4G, <$0.02) uploader from Modal Volume straight to Hugging Face.

Reads HF_TOKEN strictly via `modal.Secret.from_local_environ(["HF_TOKEN"])` — never passes tokens in args/logs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import modal

APP_NAME = "nagi-hf-upload"
VOLUME_NAME = "unilut3-results"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

upload_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.27.0", "hf_transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "0"})
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=4096,
    volumes={"/results": vol},
    secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])],
    timeout=900,
    startup_timeout=60,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
)
def upload_gguf_and_card(
    job: str,
    gguf_vol_path: str,
    repo_id: str,
    path_in_repo: str,
    readme_text: str,
    figure_bytes: bytes = b"",
    figure_path_in_repo: str = "assets/benchmark_iq2_xxs.png",
    assets_map: dict[str, bytes] | None = None,
    extra_ggufs: list[tuple[str, str]] | None = None,
    commit_message: str = "",
) -> dict:
    t0 = time.time()
    out = Path("/results") / job
    if out.exists():
        return {"status": "refused", "why": f"/results/{job} exists"}
    out.mkdir(parents=True)

    from huggingface_hub import CommitOperationAdd, HfApi

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    gguf_pairs: list[tuple[str, str]] = []
    if gguf_vol_path and path_in_repo:
        gguf_pairs.append((gguf_vol_path, path_in_repo))
    if extra_ggufs:
        gguf_pairs.extend(extra_ggufs)

    uploaded_ggufs: list[dict] = []
    ops: list[CommitOperationAdd] = []
    for vol_path, repo_path in gguf_pairs:
        src = Path(vol_path)
        assert src.exists(), f"Missing {src}"
        digest = _sha256_file(src)
        readme_text = readme_text.replace(f"{{{{SHA256:{repo_path}}}}}", digest)
        ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(src)))
        uploaded_ggufs.append({
            "vol_path": vol_path,
            "path_in_repo": repo_path,
            "bytes": src.stat().st_size,
            "gib": round(src.stat().st_size / (1024**3), 4),
            "sha256": digest,
        })

    if figure_path_in_repo and figure_bytes:
        for local_fig in (
            "(figures/e20_nagi_iq2_xxs_benchmark.png)",
            "(figures/e22_nagi_v2_sota_benchmark.png)",
        ):
            readme_text = readme_text.replace(local_fig, f"({figure_path_in_repo})")
        ops.append(CommitOperationAdd(path_in_repo=figure_path_in_repo, path_or_fileobj=figure_bytes))

    uploaded_assets: list[str] = []
    if assets_map:
        for rel_path, blob in sorted(assets_map.items()):
            ops.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=blob))
            uploaded_assets.append(rel_path)

    # Guard against dangling asset links or unresolved SHA256 placeholders in README
    unresolved = re.findall(r"\{\{SHA256:[^}]+\}\}", readme_text)
    assert not unresolved, f"Unresolved SHA256 placeholders: {unresolved}"
    if assets_map:
        referenced = set(re.findall(r"\]\((assets/[^)]+\.png)\)", readme_text))
        missing_assets = sorted(referenced - set(uploaded_assets))
        assert not missing_assets, f"README references assets not uploaded: {missing_assets}"

    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")))
    msg = commit_message.strip() or f"Release {path_in_repo or 'model card'} + updated Model Card & assets"
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=msg,
    )
    res = {
        "status": "ok",
        "repo_id": repo_id,
        "commit_url": getattr(commit_info, "commit_url", ""),
        "commit_oid": getattr(commit_info, "oid", ""),
        "commit_message": msg,
        "uploaded_ggufs": uploaded_ggufs,
        "uploaded_assets": uploaded_assets,
        "uploaded_figure": bool(figure_bytes),
        "wall_s": round(time.time() - t0, 2),
    }
    (out / "status.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    job: str,
    repo_id: str,
    readme_file: str,
    gguf_vol_path: str = "",
    path_in_repo: str = "",
    extra_ggufs: str = "",
    figure_file: str = "",
    figure_path_in_repo: str = "assets/benchmark_iq2_xxs.png",
    assets_dir: str = "",
    commit_message: str = "",
) -> None:
    readme_text = Path(readme_file).read_text(encoding="utf-8")
    figure_bytes = Path(figure_file).read_bytes() if figure_file else b""
    assets_map: dict[str, bytes] = {}
    if assets_dir:
        adir = Path(assets_dir)
        assert adir.is_dir(), f"Missing assets_dir {adir}"
        for p in sorted(adir.glob("*.png")):
            assets_map[f"assets/{p.name}"] = p.read_bytes()
    extra_pairs: list[tuple[str, str]] = []
    if extra_ggufs:
        for item in extra_ggufs.split(","):
            item = item.strip()
            if not item:
                continue
            vp, rp = item.split("=", 1)
            extra_pairs.append((vp.strip(), rp.strip()))
    res = upload_gguf_and_card.remote(
        job=job,
        gguf_vol_path=gguf_vol_path,
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        readme_text=readme_text,
        figure_bytes=figure_bytes,
        figure_path_in_repo=figure_path_in_repo,
        assets_map=assets_map or None,
        extra_ggufs=extra_pairs or None,
        commit_message=commit_message,
    )
    print(json.dumps(res, indent=2), flush=True)
