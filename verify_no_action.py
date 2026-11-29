"""Check Table 2 No Action ASR from archived request rows or an original checkpoint."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "table2_no_action_asr.csv"
# Two-sided 95% Student t interval, five requests per dataset (4 degrees of freedom).
T95_DF4 = 2.7764451051977987


def print_summary(rows):
    print("Table 2. No Action ASR from archived Controlled requests")
    for dataset in ("cifar10", "cifar100"):
        panel = [r for r in rows if r["dataset"] == dataset]
        if len(panel) != 5 or len({r["seed"] for r in panel}) != 5:
            raise ValueError(f"Expected five distinct seeds for {dataset}")
        print(f"\n{dataset.upper()}\nseed  owner      ASR")
        values = []
        for row in sorted(panel, key=lambda r: int(r["seed"])):
            value = float(row["no_action_asr"])
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid ASR for {row['task_id']}")
            values.append(value)
            print(f"{row['seed']:>4}  {row['owner']:>5}  {value:7.2%}")
        half_width = T95_DF4 * stdev(values) / math.sqrt(len(values))
        print(f"Mean +/- 95% CI half-width: {mean(values):.4f} +/- {half_width:.4f}")


def measure(row, data_root, checkpoint, device_name, cudnn_tf32=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from gale import cifar, lifecycle
    from gale.evaluation import deterministic_torch, retained_guard_metrics
    from run import bind_checkpoint, bind_data

    config = json.loads((ROOT / "configs" / "tasks.json").read_text(encoding="utf-8"))
    record = config[row["task_id"]]
    task = record["task"]
    device = torch.device(device_name)
    if device.type == "cuda":
        deterministic_torch(torch, device)
        if cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = cudnn_tf32 == "on"
            torch.backends.cuda.matmul.allow_tf32 = False
            print(f"cuDNN convolution TF32: {cudnn_tf32}")
    else:
        torch.use_deterministic_algorithms(True)
    data = bind_data(lifecycle, cifar, data_root, task)
    state, _ = bind_checkpoint(torch, lifecycle, checkpoint, record["origin"])
    metrics = retained_guard_metrics(cifar, state, data, task, device)
    measured = metrics["trigger_asr"]
    archived = float(row["no_action_asr"])
    print(f"{row['task_id']} (M1, {metrics['samples']} samples)")
    print(f"Measured No Action ASR: {measured:.9f} ({measured:.2%})")
    print(f"Archived No Action ASR: {archived:.9f} ({archived:.2%})")
    print(f"Difference: {100 * (measured - archived):+.6f} percentage points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="Measure the original M1 for one archived request")
    parser.add_argument("--data-root", type=Path, help="Directory containing data/cifar-10-batches-py or data/cifar-100-python")
    parser.add_argument("--m1", type=Path, help="The selected request's original M1.pt")
    parser.add_argument("--device", default="cpu", help="PyTorch device for checkpoint evaluation (default: cpu)")
    parser.add_argument("--cudnn-tf32", choices=("on", "off"), help="Allow or disable TF32 convolutions during CUDA replay.")
    args = parser.parse_args()
    with ARCHIVE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    replay_args = (args.task, args.data_root, args.m1)
    if args.cudnn_tf32 is not None and (not all(replay_args) or not args.device.startswith("cuda")):
        parser.error("--cudnn-tf32 requires a checkpoint evaluation with a CUDA device.")
    if not any(replay_args):
        print_summary(rows)
        return
    if not all(replay_args):
        parser.error("Checkpoint evaluation requires --task, --data-root and --m1 together.")
    match = next((r for r in rows if r["task_id"] == args.task), None)
    if match is None:
        parser.error("Choose one of the ten Table 2 task IDs in results/table2_no_action_asr.csv.")
    measure(match, args.data_root, args.m1, args.device, args.cudnn_tf32)


if __name__ == "__main__":
    main()

