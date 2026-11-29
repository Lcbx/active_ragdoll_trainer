"""Measure nominal standing throughput and select a P1a batch size on NVIDIA CUDA."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


BATCH_SIZES = (256, 1024, 4096, 8192)
UPDATES = 12
WARMUP_UPDATES = 3
STEPS = 24
THROUGHPUT_TAG = "Performance/steps_per_second"


def _query_gpu(gpu, field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def profile(output, *, gpu=0):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    output = Path(output)
    gpu_uuid = _query_gpu(gpu, "uuid")
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid}
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for size in BATCH_SIZES:
        run = output / str(size)
        log_path = run.with_suffix(".log")
        command = [sys.executable, "-u", "-m", "physical_actors.train.standing", str(run),
                   "--backend", "gpu", "--envs", str(size), "--iterations", str(UPDATES), "--steps", str(STEPS)]
        print(f"Profiling {size} environments. Log at {log_path}", flush=True)
        baseline = int(_query_gpu(gpu_uuid, "memory.used"))
        peak = baseline
        with log_path.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    peak = max(peak, int(_query_gpu(gpu_uuid, "memory.used")))
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        result = {"envs": size, "exit_code": child.returncode, "device_baseline_mib": baseline,
                  "device_sampled_peak_mib": peak}
        if child.returncode == 0:
            events = EventAccumulator(str(run)).Reload().Scalars(THROUGHPUT_TAG)
            samples = [event.value for event in events if event.step >= WARMUP_UPDATES]
            if len(samples) != UPDATES - WARMUP_UPDATES:
                raise RuntimeError(f"expected {UPDATES - WARMUP_UPDATES} throughput samples in {run}")
            result.update(steady_env_steps_per_second=median(samples), throughput_samples=samples)
        results.append(result)
        if child.returncode:
            print(f"Batch {size} exited with status {child.returncode}. See {log_path}", flush=True)

    measured = [row for row in results if row["exit_code"] == 0]
    if not measured:
        raise RuntimeError(f"all standing profile batches failed. See logs in {output}")
    peak_throughput = max(row["steady_env_steps_per_second"] for row in measured)
    selection = {
        "gpu_uuid": gpu_uuid, "selection_rule": "smallest batch within 90% of peak median throughput",
        "rollout_steps": STEPS, "warmup_updates": WARMUP_UPDATES, "measured_updates": UPDATES - WARMUP_UPDATES,
        "selected_num_envs": min(row["envs"] for row in measured
                                if row["steady_env_steps_per_second"] >= 0.9 * peak_throughput),
        "samples": results,
    }
    path = output / "selection.json"
    path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index reported by nvidia-smi")
    args = parser.parse_args()
    print(f"Saved {profile(args.output, gpu=args.gpu_index)}")


if __name__ == "__main__":
    main()
