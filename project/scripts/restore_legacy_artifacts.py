"""从确定的 Git 提交恢复历史观测／结果到忽略目录，并兼容导入现行向量缓存。

不恢复旧代码到活跃目录，不改原始语料，不下载模型。默认参照认知模型整理前的提交。
    uv run python project/scripts/restore_legacy_artifacts.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from _shared import ROOT, message_ids, write_json
from beyond_the_dyad import embeddings
from beyond_the_dyad.diplomacy import Processor
from cognitive_model.config import ExperimentConfig

REFERENCE = "21b21e7"
PREFIXES = ("project/data/", "project/results/")


def git(*args) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def restore(reference: str = REFERENCE) -> tuple[Path, dict]:
    commit = git("rev-parse", "--verify", f"{reference}^{{commit}}").decode().strip()
    destination = ROOT / "project/outputs/legacy-artifacts" / commit[:12]
    entries = git("ls-tree", "-r", "-l", "-z", commit).split(b"\0")
    restored = {}
    for entry in filter(None, entries):
        header, raw_path = entry.split(b"\t", 1)
        _, kind, oid, size = header.decode().split()
        relative = raw_path.decode("utf-8")
        if kind != "blob" or not relative.startswith(PREFIXES):
            continue
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        size = int(size)
        expected_blob = oid
        if not path.exists():
            temporary = path.with_name(path.name + ".restoring")
            with temporary.open("wb") as stream:
                subprocess.run(["git", "cat-file", "blob", oid], cwd=ROOT, stdout=stream, check=True)
            temporary.replace(path)
        # 同时验证 Git blob（含头）和保存可跨工具核查的 SHA256。
        blob = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                blob.update(chunk)
        if path.stat().st_size != size or blob.hexdigest() != expected_blob:
            raise ValueError(f"已有历史文件不匹配，不覆盖：{path}")
        restored[relative] = {"git_blob": oid, "bytes": size, "sha256": sha256(path)}
    if not restored:
        raise ValueError("该提交不包含历史观测或结果")
    report = {"source_commit": commit, "restored_files": restored,
              "policy": "Historical artifacts only, under ignored outputs; active code is not restored"}
    write_json(destination / "restoration.json", report)
    return destination, report


def import_vectors(destination: Path, report: dict) -> dict:
    observations = destination / "project/data/style-observations/v1"
    release = json.loads((observations / "release_manifest.json").read_text(encoding="utf-8"))
    for name, digest in release["artifact_sha256"].items():
        if sha256(observations / name) != digest:
            raise ValueError(f"历史发布内容损坏：{name}")
    records = [json.loads(line) for line in (observations / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    messages = Processor().load()
    if len(records) != len(messages):
        raise ValueError("原始语料消息数已改变，不能按旧行号导入")
    ids = message_ids(messages)
    for row, (_, message) in zip(records, messages.iterrows(), strict=True):
        expected = (row["game_id"], row["amindex"], row["sender"], row["recipient"], row["text"], row["year"], row["season"])
        actual = tuple(message[k] for k in ("game_id", "absolute_message_index", "speakers", "receivers", "messages", "years", "seasons"))
        if expected != actual:
            raise ValueError(f"原始消息与历史记录不一致：{row['record_id']}")
    index = [json.loads(line) for line in (observations / "embedding_index.jsonl").read_text(encoding="utf-8").splitlines()]
    imported = {}
    for name, encoder in embeddings.ENCODERS.items():
        asset = release["cached_assets"][name]
        path = observations / "assets" / Path(asset["path"]).name
        if asset["revision"] != encoder.revision or sha256(path) != asset["sha256"]:
            raise ValueError(f"历史编码器版本／向量哈希不匹配：{name}")
        with np.load(path, allow_pickle=False) as archive:
            if archive["ids"].tolist() != ids:
                raise ValueError("向量ID与当前消息表不匹配")
            vectors = archive["vectors"]
        status = sorted((r for r in index if r["model"] == name), key=lambda r: r["row_index"])
        if [r["record_id"] for r in status] != ids:
            raise ValueError("向量状态ID与当前消息表不匹配")
        lengths = np.array([r["tokens_before_truncation"] for r in status])
        limits = {r["max_sequence_length"] for r in status}
        if len(limits) != 1:
            raise ValueError("历史编码长度限制不统一")
        limit = limits.pop()
        truncated = lengths > limit
        valid = np.isfinite(vectors).all(1) & ~truncated
        if not np.array_equal(valid, [r["valid"] and not r["truncated"] for r in status]):
            raise ValueError("历史有效性状态不匹配")
        target = embeddings.cache_path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            with np.load(target, allow_pickle=False) as existing:
                if "vectors" not in existing or not np.array_equal(existing["vectors"], vectors):
                    raise ValueError(f"现有缓存与历史向量不同，不覆盖：{target}")
        np.savez_compressed(target, vectors=vectors, schema_version=embeddings.CACHE_VERSION,
                            encoder_revision=encoder.revision, text_sha256=embeddings.message_digest(messages),
                            game_id=messages["game_id"].to_numpy(),
                            absolute_message_index=messages["absolute_message_index"].to_numpy(),
                            token_lengths=lengths, max_sequence_length=limit, truncated=truncated)
        metadata = embeddings.cached_metadata(messages, name)
        imported[name] = {"source_commit": report["source_commit"], "source_sha256": asset["sha256"],
                          "cache": str(target.relative_to(ROOT)), "shape": list(vectors.shape),
                          **metadata["provenance"]}
    write_json(destination / "cache-import.json", imported)
    return imported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default=REFERENCE)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    path, report = restore(args.reference)
    print(f"恢复 {len(report['restored_files'])} 个历史文件到 {path}")
    if not args.archive_only:
        imported = import_vectors(path, report)
        print("完整向量已按原文／身份／版本／哈希核查并导入：", {k: v["shape"] for k, v in imported.items()})
    configs = sorted(path.glob("project/results/cognitive_model/*/config.json"))
    if configs:
        settings = json.loads(configs[0].read_text(encoding="utf-8"))
        removed = {k: settings.pop(k) for k in ("verify_data_hashes",) if k in settings}
        current = ExperimentConfig.from_dict(settings)
        write_json(path / "config-for-current-layout.json", current.to_dict())
        write_json(path / "config-migration.json", {"source": configs[0].relative_to(path).as_posix(),
                   "source_sha256": sha256(configs[0]), "removed_settings": removed,
                   "reason": "现行缓存强制核查原文、身份、版本和状态，不再提供旧哈希开关；其余设置保留"})


if __name__ == "__main__":
    main()
