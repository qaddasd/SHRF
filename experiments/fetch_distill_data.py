"""Download the pinned SHRF training inputs on the remote training host."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

from .fable import atomic_write

DATASETS = {
    "openai/gsm8k": {"gsm-train.parquet": "main/train-00000-of-00001.parquet",
                    "gsm-test.parquet": "main/test-00000-of-00001.parquet"},
    "nvidia/OpenMathInstruct-2": {"openmath.parquet": "data/train_1M-00000-of-00003.parquet"},
    "tensorov/combined-reasoning-distill-cleaned": {"sft_core_train.parquet": "sft_core_train.parquet"},
    "OpenAssistant/oasst1": {"oasst-train.parquet": "data/train-00000-of-00001-b42a775f407cee45.parquet"},
    "google-research-datasets/mbpp": {"mbpp-train.parquet": "full/train-00000-of-00001.parquet",
                                     "mbpp-test.parquet": "full/test-00000-of-00001.parquet"},
    "HuggingFaceM4/ChartQA": {
        "chart-train-0.parquet": "data/train-00000-of-00003-49492f364babfa44.parquet",
        "chart-train-1.parquet": "data/train-00001-of-00003-7302bae5e425bbc7.parquet",
        "chart-train-2.parquet": "data/train-00002-of-00003-194c9400785577a2.parquet",
        "chart-val.parquet": "data/val-00000-of-00001-0f11003c77497969.parquet",
        "chart-test.parquet": "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(directory, *, vision):
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory/"distill-inputs.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for repository, files in DATASETS.items():
        if not vision and repository == "HuggingFaceM4/ChartQA":
            continue
        pinned = {row["revision"] for row in manifest.values() if row["dataset"] == repository}
        if pinned:
            revision, = pinned
        else:
            with urlopen(f"https://huggingface.co/api/datasets/{repository}", timeout=60) as response:
                revision = json.load(response)["sha"]
        for filename, source in files.items():
            path = directory/filename
            if path.exists():
                digest = sha256(path)
                if filename not in manifest:
                    raise ValueError(f"Existing {path} has no manifest entry. Use a fresh data directory to fetch.")
                if manifest[filename]["sha256"] != digest:
                    raise ValueError(f"Digest mismatch for {path}")
                continue
            url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{source}"
            print(f"Fetching {repository}/{source} at {revision}", flush=True)
            with atomic_write(path) as temporary:
                with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024*1024)
                digest = sha256(temporary)
                if filename in manifest and manifest[filename]["sha256"] != digest:
                    raise ValueError(f"Pinned source changed for {path}")
                manifest[filename] = {"dataset": repository, "revision": revision, "source": source,
                                      "bytes": temporary.stat().st_size, "sha256": digest}
                with atomic_write(manifest_path) as metadata:
                    metadata.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    fetch(args.data, vision=args.vision)


if __name__ == "__main__":
    main()
