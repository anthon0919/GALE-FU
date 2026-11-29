"""Remeasure the No Action and FedAU rows of Tables 1 and 2 from saved models."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

from run import ROOT, bind_checkpoint, bind_data, evaluate, sha256

T95_DF4 = 2.7764451051977987


def load_fedau(torch, folder, entry):
    prepared = folder / "prepared.pt"
    endpoint = folder / "endpoint.pt"
    if sha256(prepared) != entry["prepared_sha256"] or sha256(endpoint) != entry["fedau_sha256"]:
        raise ValueError(f"FedAU checkpoint mismatch for {folder.name}")
    bundle = torch.load(prepared, map_location="cpu", weights_only=True)
    if bundle["id"] != folder.name or bundle["round"] != 100:
        raise ValueError(f"Expected the round-100 FedAU model for {folder.name}")
    fused = bundle["normal"].copy()
    for name in ("weight", "bias"):
        key = f"fc.{name}"
        fused[key] = 0.1 * fused[key] + 0.9 * bundle["auxiliary"][name]
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    if fused.keys() != saved.keys() or any(not torch.equal(v, saved[k]) for k, v in fused.items()):
        raise ValueError(f"FedAU fusion differs from the saved endpoint for {folder.name}")
    return bundle["normal"], fused


def check_tables(rows, published):
    matches = 0
    for group, expected in published.items():
        dataset, track, method = group.split("|")
        print(f"\n{dataset.upper()} {track}  {method}")
        for metric, target in expected.items():
            selected = [r for r in rows if (r["dataset"], r["track"], r["method"], r["metric"])
                        == (dataset, track, method, metric)]
            if len({r["task"] for r in selected}) != 5 or len(selected) != 5:
                raise ValueError(f"Expected five requests for {group}, {metric}")
            values = [r["measured"] for r in selected]
            half = T95_DF4 * stdev(values) / math.sqrt(len(values))
            pair = f"{mean(values):.4f} +/- {half:.4f}"
            same = pair == target.replace("±", "+/-")
            matches += same
            print(f"  {metric}: {pair}  " + ("OK" if same else "paper: " + target.replace("±", "+/-")))
    print(f"\nMatched table entries (mean and CI): {matches}/32")
    return matches == 32


def report_comparison(rows, prepared_accuracy, output):
    with (ROOT / "results/fedau_schedule_comparison.csv").open(encoding="utf-8", newline="") as stream:
        history = {r["task"]: r for r in csv.DictReader(stream)}
    measured = {(r["task"], r["method"], r["metric"]): r["measured"] for r in rows}
    comparison = []
    for tid, before in prepared_accuracy.items():
        old = history[tid]
        no_action = measured[tid, "No Action", "retained_accuracy_mean"]
        after = measured[tid, "FedAU", "retained_accuracy_mean"]
        comparison.append(dict(
            task=tid, no_action_accuracy=no_action,
            fedau200_before_archived=float(old["fedau200_before"]),
            fedau200_after_archived=float(old["fedau200_after"]),
            fedau100_before_measured=before, fedau100_after_measured=after,
            fusion_change_pp=100 * (after - before),
            fedau_minus_no_action_pp=100 * (after - no_action),
            no_action_asr=measured.get((tid, "No Action", "trigger_asr"), ""),
            retraining_asr_archived=old["reference_asr"],
        ))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    print("\nCIFAR-10 Controlled | No Action ASR by request")
    for r in comparison:
        if r["task"].startswith("gale_formal_controlled_cifar10_"):
            print(f"  {r['task']}  {r['no_action_asr']:.2%}")
    print("\nRetained accuracy (%) | No Action | 200 before/after (archive) | 100 before/after (measured)")
    for dataset in ("cifar10", "cifar100"):
        for track in ("clean", "controlled"):
            panel = [r for r in comparison if r["task"].startswith(f"gale_formal_{track}_{dataset}_")]
            columns = ("no_action_accuracy", "fedau200_before_archived", "fedau200_after_archived",
                       "fedau100_before_measured", "fedau100_after_measured")
            means = [100 * mean(r[c] for r in panel) for c in columns]
            print(f"  {dataset} {track}: " + "  ".join(f"{v:.2f}" for v in means))
    declines = sum(r["fusion_change_pp"] < 0 for r in comparison)
    print(f"Fusion lowered retained accuracy on {declines}/{len(comparison)} round-100 requests.")
    print("Schedule comparison:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/baselines"))
    parser.add_argument("--device", help="Default: CUDA when available, otherwise CPU")
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline-tables.csv"))
    parser.add_argument("--archive-only", action="store_true", help="Recompute Tables 1 and 2 from the archived request metrics.")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/tasks.json").read_text(encoding="utf-8"))
    archive = json.loads((ROOT / "results/baseline_tables.json").read_text(encoding="utf-8"))
    if args.archive_only:
        print("Archived per-request metrics")
        rows = []
        for tid, entry in archive["requests"].items():
            task = config[tid]["task"]
            for method in ("No Action", "FedAU"):
                for metric, value in entry[method].items():
                    rows.append(dict(task=tid, dataset=task["dataset"], track=task["track"],
                                     method=method, metric=metric, measured=value))
        if not check_tables(rows, archive["published"]):
            raise SystemExit(1)
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from gale import cifar, lifecycle, membership
    from gale.evaluation import deterministic_torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        deterministic_torch(torch, device)
    rows = []
    prepared_accuracy = {}
    for i, (tid, entry) in enumerate(archive["requests"].items(), 1):
        folder = args.weights / tid
        record = config[tid]
        task = record["task"]
        data = bind_data(lifecycle, cifar, args.data_root, task)
        reference, _ = bind_checkpoint(torch, lifecycle, folder / "M0.pt", record["reference"])
        origin, _ = bind_checkpoint(torch, lifecycle, folder / "M1.pt", record["origin"])
        normal, fused = load_fedau(torch, folder, entry)
        before = cifar.retained_metrics(normal, data, task["retained_owner_ids"], task["dataset"],
                                        normal["fc.weight"].shape[0], device)
        prepared_accuracy[tid] = before["accuracy_mean_client"]
        for method, model in (("No Action", origin), ("FedAU", fused)):
            values = evaluate(torch, cifar, membership, model, reference, data, task, device)
            for metric, archived in entry[method].items():
                rows.append(dict(task=tid, dataset=task["dataset"], track=task["track"],
                                 method=method, metric=metric, measured=values[metric], archived=archived))
        print(f"[{i}/20] {tid}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Per-request results:", args.output)
    report_comparison(rows, prepared_accuracy, args.output.with_name(args.output.stem + "-r25.csv"))
    if not check_tables(rows, archive["published"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

