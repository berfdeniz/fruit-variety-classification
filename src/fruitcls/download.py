"""Download only the selected 20 class folders of Fruits-360 (100x100) via git sparse checkout.

The original Training/ and Test/ folder layout and file contents are kept unchanged.
Usage:  python -m fruitcls.download
"""

import json
import subprocess
import sys
from datetime import datetime, timezone

from fruitcls.config import DatasetConfig, load_dataset_config

MANIFEST_NAME = "download_manifest.json"


def _git(*args: str, cwd=None) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def sparse_paths(cfg: DatasetConfig) -> list[str]:
    return [f"{split.name}/{name}" for split in (cfg.train_dir, cfg.test_dir) for name in cfg.class_names]


def fetch(cfg: DatasetConfig) -> str:
    """Clone (or update) the sparse checkout and return the dataset commit SHA."""
    repo = cfg.local_dir
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--depth", "1", "--branch", cfg.branch, "--filter=blob:none", "--sparse",
             cfg.repo_url, str(repo))
    _git("sparse-checkout", "set", *sparse_paths(cfg), cwd=repo)
    return _git("rev-parse", "HEAD", cwd=repo)


def count_images(cfg: DatasetConfig) -> dict[str, dict[str, int]]:
    counts = {}
    for c in cfg.classes:
        counts[c.name] = {
            split: len(list((root / c.name).glob("*.jpg"))) if (root / c.name).is_dir() else 0
            for split, root in (("train", cfg.train_dir), ("test", cfg.test_dir))
        }
    return counts


def verify(cfg: DatasetConfig, counts: dict[str, dict[str, int]]) -> list[str]:
    errors = []
    for c in cfg.classes:
        got = counts[c.name]
        if got["train"] != c.train or got["test"] != c.test:
            errors.append(f"{c.name}: expected train={c.train} test={c.test}, "
                          f"found train={got['train']} test={got['test']}")
    return errors


def main() -> int:
    cfg = load_dataset_config()
    print(f"Fetching {len(cfg.classes)} classes into {cfg.local_dir} ...")
    sha = fetch(cfg)
    counts = count_images(cfg)
    errors = verify(cfg, counts)

    manifest = {
        "dataset": cfg.name,
        "repo_url": cfg.repo_url,
        "commit": sha,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": counts,
        "total_train": sum(v["train"] for v in counts.values()),
        "total_test": sum(v["test"] for v in counts.values()),
        "verified": not errors,
    }
    (cfg.local_dir.parent / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))

    print(f"Dataset commit: {sha}")
    print(f"Images: train={manifest['total_train']} test={manifest['total_test']}")
    if errors:
        print("COUNT MISMATCH:", *errors, sep="\n  ", file=sys.stderr)
        return 1
    print("All class counts match configs/classes.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
