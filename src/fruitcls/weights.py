import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

from fruitcls.config import PROJECT_ROOT
from fruitcls.data import build_dataset
from fruitcls.evaluate import normalization_values, training_stats_condition
from fruitcls.test_report import sources
from fruitcls.transforms import IMAGENET_MEAN, IMAGENET_STD

RELEASE_TAG = "weights-v1"
RELEASE_URL = f"https://github.com/berfdeniz/fruit-variety-classification/releases/download/{RELEASE_TAG}"
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
MANIFEST = PROJECT_ROOT / "results" / "checkpoints.csv"
MANIFEST_FIELDS = ["run", "bytes", "sha256"]
CHECKPOINT_FILE = "best.pt"
NORMALIZATION_FILE = "normalization.json"


def final_runs():
    return sorted({run for *_, run, _ in sources()})


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(runs_dir=RUNS_DIR, manifest=MANIFEST, runs=None):
    rows = []
    for run in runs or final_runs():
        path = Path(runs_dir) / run / CHECKPOINT_FILE
        rows.append(dict(run=run, bytes=path.stat().st_size, sha256=sha256(path)))
    with Path(manifest).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def read_manifest(manifest=MANIFEST):
    with Path(manifest).open(newline="", encoding="utf-8") as handle:
        return {row["run"]: dict(bytes=int(row["bytes"]), sha256=row["sha256"]) for row in csv.DictReader(handle)}


def checkpoint_status(path, expected):
    path = Path(path)
    if not path.is_file():
        return "missing"
    if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
        return "mismatch"
    return "ok"


def verify(runs_dir=RUNS_DIR, manifest=MANIFEST):
    return {run: checkpoint_status(Path(runs_dir) / run / CHECKPOINT_FILE, expected)
            for run, expected in read_manifest(manifest).items()}


def download(runs=None, runs_dir=RUNS_DIR, manifest=MANIFEST, base_url=RELEASE_URL, opener=urllib.request.urlopen):
    entries = read_manifest(manifest)
    runs = list(runs or entries)
    unknown = sorted(set(runs) - set(entries))
    if unknown:
        raise ValueError(f"No published checkpoint for: {unknown}; see {manifest}")
    results = {}
    for run in runs:
        run_dir = Path(runs_dir) / run
        target = run_dir / CHECKPOINT_FILE
        status = checkpoint_status(target, entries[run])
        if status == "ok":
            results[run] = "present"
            continue
        if status == "mismatch":
            raise FileExistsError(f"{target} exists but does not match the published checkpoint; move it away first")
        if not (run_dir / "config.yaml").is_file():
            raise FileNotFoundError(f"{run_dir / 'config.yaml'} is missing; run this from a full clone of the repository")
        with tempfile.NamedTemporaryFile(dir=run_dir, suffix=".part", delete=False) as part:
            with opener(f"{base_url}/{run}.pt") as response:
                shutil.copyfileobj(response, part)
        part_path = Path(part.name)
        if checkpoint_status(part_path, entries[run]) != "ok":
            part_path.unlink()
            raise ValueError(f"Downloaded checkpoint for {run} failed the size or SHA-256 check")
        part_path.replace(target)
        results[run] = "downloaded"
    return results


def normalization_record(run_dir):
    data = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())["data"]
    kind = data.get("normalization")
    if kind == "imagenet":
        return dict(kind=kind, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    if kind != "train_stats":
        raise ValueError(f"Unsupported normalization {kind!r} in {run_dir}")
    condition = training_stats_condition(data)
    mean, std = normalization_values(build_dataset("val", dict(data, stats_condition=condition)))
    return dict(kind=kind, split="train", stats_condition=condition, mean=mean, std=std)


def export(runs_dir=RUNS_DIR, manifest=MANIFEST, runs=None):
    runs = runs or final_runs()
    for run in runs:
        record = normalization_record(Path(runs_dir) / run)
        (Path(runs_dir) / run / NORMALIZATION_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return write_manifest(runs_dir, manifest, runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download, verify or export the published final checkpoints.")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="download published checkpoints into results/runs/<run>/best.pt")
    fetch.add_argument("--run", nargs="*", default=None, help="run names (default: all final runs)")
    commands.add_parser("verify", help="check local checkpoints against results/checkpoints.csv")
    commands.add_parser("export", help="maintainers: write normalization.json files and results/checkpoints.csv")
    args = parser.parse_args(argv)
    if args.command == "download":
        for run, status in download(args.run).items():
            print(f"{status:10s} {run}")
        return 0
    if args.command == "verify":
        statuses = verify()
        for run, status in statuses.items():
            print(f"{status:8s} {run}")
        return 0 if all(status == "ok" for status in statuses.values()) else 1
    rows = export()
    print(f"Wrote {len(rows)} normalization files and {MANIFEST.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
