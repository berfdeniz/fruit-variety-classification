import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from fruitcls.config import PROJECT_ROOT
from fruitcls.predict import load_run
from fruitcls.weights import CHECKPOINT_FILE, RUNS_DIR

REFERENCE_RUNS = {
    "Baseline CNN": "e1sel_baseline_rgb_ce_s0",
    "Compact Residual CNN": "e1sel_residual_rgb_ce_s0",
    "MobileNetV2": "e2_mobilenet_v2_rgb_ce_s0",
    "EfficientNetB0": "e2_efficientnet_b0_rgb_ce_s0",
    "ResNet50": "e2_resnet50_rgb_ce_s0",
}
BATCH_SIZES = (1, 32)
WARMUP = 10
ITERATIONS = 50
OUT_DIR = PROJECT_ROOT / "reports" / "benchmark"
MB = 1_000_000


def default_devices():
    return ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_forward(model, input_size, batch_size, device, warmup=WARMUP, iterations=ITERATIONS, seed=0):
    inputs = torch.randn(batch_size, 3, input_size, input_size, generator=torch.Generator().manual_seed(seed))
    inputs = inputs.to(device)
    model = model.to(device).eval()
    timings = []
    with torch.inference_mode():
        for step in range(warmup + iterations):
            synchronize(device)
            start = time.perf_counter()
            model(inputs)
            synchronize(device)
            if step >= warmup:
                timings.append((time.perf_counter() - start) * 1000)
    return np.asarray(timings)


def model_size(run_dir, model):
    return dict(n_params=sum(p.numel() for p in model.parameters()),
                checkpoint_mb=(Path(run_dir) / CHECKPOINT_FILE).stat().st_size / MB,
                fp32_params_mb=sum(p.numel() * p.element_size() for p in model.parameters()) / MB)


def command_output(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment():
    chip = command_output("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    memory = command_output("sysctl", "-n", "hw.memsize")
    power = command_output("pmset", "-g", "batt").splitlines()
    return dict(measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), chip=chip,
                memory_gb=round(int(memory) / 2**30, 1) if memory.isdigit() else None,
                os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                torchvision=torchvision.__version__, cpu_threads=torch.get_num_threads(),
                mps_available=torch.backends.mps.is_available(),
                power_source=power[0].removeprefix("Now drawing from ").strip("'") if power else None)


def run_benchmark(runs=REFERENCE_RUNS, runs_dir=RUNS_DIR, devices=None, batch_sizes=BATCH_SIZES,
                  warmup=WARMUP, iterations=ITERATIONS):
    rows = []
    for label, run in runs.items():
        loaded = load_run(Path(runs_dir) / run)
        size = model_size(Path(runs_dir) / run, loaded.model)
        recorded = json.loads((Path(runs_dir) / run / "metrics.json").read_text())["n_params"]
        if size["n_params"] != recorded:
            raise ValueError(f"{run}: {size['n_params']} parameters, metrics.json records {recorded}")
        input_size = loaded.cfg["data"]["input_size"]
        for device_name in devices or default_devices():
            device = torch.device(device_name)
            for batch_size in batch_sizes:
                timings = time_forward(loaded.model, input_size, batch_size, device, warmup, iterations)
                median = float(np.median(timings))
                q1, q3 = np.percentile(timings, [25, 75])
                rows.append(dict(model=label, run=run, input_size=input_size, **size, device=device_name,
                                 batch_size=batch_size, median_ms_per_batch=median,
                                 iqr_ms_per_batch=float(q3 - q1), ms_per_image=median / batch_size,
                                 images_per_s=1000 * batch_size / median, warmup=warmup, iterations=iterations))
        loaded.model.to("cpu")
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure model size and forward-pass time of the five architectures.")
    parser.add_argument("--devices", nargs="*", default=None, help="default: cpu and mps if available")
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = environment()
    table = run_benchmark(devices=args.devices, warmup=args.warmup, iterations=args.iterations)
    table.to_csv(out / "inference.csv", index=False, float_format="%.6f")
    (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(table[["model", "device", "batch_size", "ms_per_image", "images_per_s", "checkpoint_mb"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
