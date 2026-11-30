"""Download pinned official encoder snapshots; no study texts are uploaded."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache/style-probe/huggingface"
OUT = ROOT / "project/results/style_probe_v0"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import HfApi, snapshot_download

MODELS = {
    "cisr": "AnnaWegmann/Style-Embedding",
    "styledistance": "StyleDistance/styledistance",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    api = HfApi(token=False)
    for name, repo in MODELS.items():
        info = api.model_info(repo)
        names = [s.rfilename for s in info.siblings]
        safe = [n for n in names if n.endswith(".safetensors") and "/" not in n]
        weights = safe or [n for n in names if n == "pytorch_model.bin"]
        if not weights:
            raise RuntimeError(f"No supported root model weights in {repo}")
        metadata_names = {
            "config.json", "modules.json", "sentence_bert_config.json",
            "config_sentence_transformers.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
            "vocab.json", "merges.txt", "README.md",
        }
        files = sorted(set(weights + [n for n in names if
            n in metadata_names or n.endswith("_Pooling/config.json")]))
        print(f"Downloading {repo}@{info.sha}: {files}", flush=True)
        snapshot = Path(snapshot_download(
            repo_id=repo, revision=info.sha, cache_dir=CACHE,
            allow_patterns=files, token=False, max_workers=4,
        ))
        modules = json.loads((snapshot / "modules.json").read_text())
        pooling_module = next(m for m in modules if m["type"].endswith("Pooling"))
        pooling = json.loads((snapshot / pooling_module["path"] / "config.json").read_text())
        hashes = {}
        for filename in files:
            path = snapshot / filename
            if path.exists():
                hashes[filename] = {
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
                }
        manifest[name] = {
            "repo_id": repo, "revision": info.sha,
            "snapshot": str(snapshot.relative_to(ROOT)),
            "modules": modules, "pooling": pooling, "files": hashes,
            "variant_note": (
                "Released standard hybrid: synthetic style data plus real authorship data."
                if name == "styledistance" else "Released conversation-controlled CAV model."
            ),
        }
        (OUT / "model_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"Ready: {name}; pooling={pooling}", flush=True)


if __name__ == "__main__":
    main()
