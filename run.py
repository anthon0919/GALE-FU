"""Run GALE-FU on a CIFAR withdrawal request."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from gale.algorithm import generate, require

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bind_checkpoint(torch, engine, path, binding):
    require(path.is_file(), f"Missing checkpoint: {path.name}")
    if "file_sha256" in binding:
        require(path.stat().st_size == binding["bytes"] and sha256(path) == binding["file_sha256"],
                f"File binding failed: {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    observed = engine.tensor_hash(torch, state)
    require(observed == binding["tensor_content_sha256"], f"Tensor binding failed: {path.name}")
    return state, observed


def bind_data(engine, common, data_root, task):
    dataset_dirs = {"cifar10": "cifar-10-batches-py", "cifar100": "cifar-100-python"}
    folder = data_root / "data" / dataset_dirs[task["dataset"]]
    for filename, expected in task["source_hashes"].items():
        path = folder / filename
        require(path.is_file() and sha256(path) == expected, f"CIFAR input binding failed: {filename}")
    return engine.resolve_data(common, data_root, task, poisoned=False)


def cost_ledger(receipt, task, data, origin, states):
    from math import ceil

    schedule = json.loads((ROOT / "gale/schedule.json").read_text())
    require(schedule["local_epochs"] == 1, "Unexpected local epoch count")
    retained = task["retained_owner_ids"]
    all_owners = [task["target_owner_id"], *retained]
    stages = receipt["phase_receipts"]
    computing = [all_owners, all_owners, stages[2]["selected_owner_ids"], retained]
    inputs = [origin, states["Removal1"], states["Removal2"], states["FullNorm"]]
    costs = []
    for row, owners, model in zip(stages, computing, inputs):
        native = sum(v.numel() * v.element_size() for v in model.values())
        samples = [len(data.split.clients[owner].train) for owner in owners]
        steps = sum(ceil(count / schedule["batch_size"]) for count in samples)
        cost = dict(uplink=row["low_fidelity_bytes"] + row["high_fidelity_bytes"],
                    downlink=len(owners) * native, optimizer_steps=steps, examples=sum(samples))
        require(row.get("optimizer_steps", steps) == steps
                and row.get("examples_processed", cost["examples"]) == cost["examples"],
                "Stage computation differs from the lifecycle ledger")
        costs.append({"phase": row["phase"], "round": row["round"], **cost})
    totals = {key: sum(row[key] for row in costs)
              for key in ("uplink", "downlink", "optimizer_steps", "examples")}
    require(totals["uplink"] == receipt["whole_request_total_bytes"]
            and totals["optimizer_steps"] == receipt["local_optimizer_steps"]
            and totals["examples"] == receipt["examples_processed"], "Lifecycle cost mismatch")
    return {"stages": costs, "totals": totals}


def evaluate(torch, common, mia, state, reference, data, task, device):
    from gale.evaluation import loss_scores, probability_l1, retained_guard_metrics

    retained = task["retained_owner_ids"]
    target = data.split.clients[task["target_owner_id"]]
    target_train = [int(i) for i in target.train]
    target_heldout = [int(i) for i in target.test]
    heldout = [int(i) for owner in retained for i in data.split.clients[owner].test]
    classes = int(state["fc.weight"].shape[0])
    kept = common.retained_metrics(state, data, retained, task["dataset"], classes, device)
    result = {
        "retained_accuracy_mean": kept["accuracy_mean_client"],
        "retained_accuracy_q10": kept["accuracy_q10_client"],
        "global_probability_vector_l1_to_retraining": probability_l1(
            torch, common, state, reference, data, heldout, task, device),
        "target_probability_vector_l1_to_retraining": probability_l1(
            torch, common, state, reference, data, target_heldout, task, device),
    }
    if task["track"] == "CONTROLLED":
        result["trigger_asr"] = retained_guard_metrics(common, state, data, task, device)["trigger_asr"]
    else:
        def auc(model):
            return mia.rank_auc(
                loss_scores(torch, common, model, data, target_train, task, device),
                loss_scores(torch, common, model, data, target_heldout, task, device),
            )

        result["mia_roc_auc"], result["reference_mia_roc_auc"] = auc(state), auc(reference)
        result["mia_gap_to_retraining_absolute"] = abs(
            result["mia_roc_auc"] - result["reference_mia_roc_auc"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="gale_formal_controlled_cifar10_s733_t8")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from gale import cifar, selection, updates, membership
    from gale.evaluation import deterministic_torch

    requests = json.loads((ROOT / "configs/tasks.json").read_text())
    if args.task not in requests:
        parser.error("Unknown task. See configs/tasks.json for the available requests.")
    record = requests[args.task]
    task = record["task"]
    if task["client_count"] == 50:
        from gale import lifecycle50 as engine
    else:
        from gale import lifecycle as engine
    clean = bind_data(engine, cifar, args.data_root, task)
    origin, origin_hash = bind_checkpoint(torch, engine, args.checkpoints / "M1.pt", record["origin"])
    if args.check_inputs:
        bind_checkpoint(torch, engine, args.checkpoints / "M0.pt", record["reference"])
        print(f"Inputs verified for {args.task}")
        return

    if args.output.exists():
        parser.error("Choose a new output directory.")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("GALE-FU requires a CUDA device.")
    deterministic_torch(torch, device)
    cifar.seed_all(task["seed"])
    data = clean
    if task["track"] == "CONTROLLED":
        data = engine.resolve_data(cifar, args.data_root, task, poisoned=True)
    states, receipt = generate(
        torch, engine, cifar, selection, updates, origin, data, task, device, origin_hash,
    )
    reference, _ = bind_checkpoint(torch, engine, args.checkpoints / "M0.pt", record["reference"])
    metrics = {}
    for stage, state in states.items():
        metrics[stage] = evaluate(torch, cifar, membership, state, reference, clean, task, device)
    costs = cost_ledger(receipt, task, data, origin, states)
    args.output.mkdir(parents=True)
    torch.save(states["GALE"], args.output / "unlearned.pt")
    results = {"task": args.task, "metrics": metrics, "generation": receipt, "cost": costs}
    (args.output / "result.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(metrics["GALE"], indent=2))


if __name__ == "__main__":
    main()
