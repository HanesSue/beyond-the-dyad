"""Package/restore the three necessary observation assets, without model weights."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from common import ROOT, DATA, sha, dump

ASSETS = DATA / "assets"
KEYS = {"cisr", "styledistance", "sqlite"}


def pack():
    release=json.loads((DATA/"release_manifest.json").read_text())
    ASSETS.mkdir(parents=True,exist_ok=True)
    entries={}
    for name,entry in release["cached_assets"].items():
        assert name in KEYS
        source=ROOT/entry["path"]
        assert sha(source)==entry["sha256"],source
        filename=source.name+(".gz" if name=="sqlite" else "")
        target=ASSETS/filename
        if name=="sqlite":
            # Deterministic header; byte-for-byte restoration of the frozen DB.
            with source.open("rb") as src,target.open("wb") as dst:
                with gzip.GzipFile(filename="",fileobj=dst,mode="wb",mtime=0,compresslevel=6) as gz:
                    shutil.copyfileobj(src,gz)
        else:
            shutil.copyfile(source,target)
        assert target.stat().st_size<100*1024**2,"Individual GitHub file limit"
        entries[name]={"published_file":"assets/"+filename,"compression":"gzip" if name=="sqlite" else "none",
            "published_sha256":sha(target),"published_bytes":target.stat().st_size,
            "cache_path":entry["path"],"restored_sha256":entry["sha256"],"restored_bytes":source.stat().st_size}
    assert set(entries)==KEYS
    manifest={"dataset_version":release["version"],"date":"2026-12-01","assets":entries,
        "purpose":"Complete reading assets for a fresh clone; encoder weights, environments and inference shards omitted",
        "restore_command":"python project/experiments/style_observations/transfer.py --restore"}
    dump(ASSETS/"manifest.json",manifest)
    print(json.dumps({"packaged_MB":round(sum(x["published_bytes"] for x in entries.values())/1e6,2),
                      "files":{k:round(v["published_bytes"]/1e6,2) for k,v in entries.items()}},indent=2))


def restore(destination_root=ROOT):
    release=json.loads((DATA/"release_manifest.json").read_text())
    manifest=json.loads((ASSETS/"manifest.json").read_text())
    assert manifest["dataset_version"]==release["version"]
    assert set(manifest["assets"])==KEYS
    for name,entry in manifest["assets"].items():
        expected=release["cached_assets"][name]
        assert entry["cache_path"]==expected["path"]
        assert entry["restored_sha256"]==expected["sha256"]
        source=DATA/entry["published_file"]
        assert source.resolve().is_relative_to(ASSETS.resolve())
        assert sha(source)==entry["published_sha256"],source
        target=Path(destination_root)/entry["cache_path"]
        assert target.resolve().is_relative_to(Path(destination_root).resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)==entry["restored_sha256"]:
            print(f"{name}: existing asset verified")
            continue
        # Atomic replacement only after validating the complete restored bytes.
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as temp:
            path=Path(temp.name)
            try:
                opener=gzip.open if entry["compression"]=="gzip" else open
                with opener(source,"rb") as src: shutil.copyfileobj(src,temp)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        if sha(path)!=entry["restored_sha256"]:
            path.unlink(missing_ok=True)
            raise ValueError(f"Restored hash mismatch for {name}")
        path.replace(target)
        print(f"{name}: restored and verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pack",action="store_true")
    group.add_argument("--restore",action="store_true")
    args=parser.parse_args()
    pack() if args.pack else restore()
