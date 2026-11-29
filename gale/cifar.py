"""CIFAR data, model and local optimisation."""

from __future__ import annotations
import copy
import hashlib
import json
import pickle
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18
from . import batches as p1
from .splits import ClientSplit, GuardSplitManifest


SCHEMA_VERSION = "trusted_fu.fct_v2_full_cifar_protocol.v1"


CIFAR10_COMPAT_SCHEMA_VERSION = "crcs_fu.full_cifar10_common_protocol.v1"


DATASET_SPECS = {
    "cifar10": {
        "display_name": "CIFAR-10",
        "directory": "cifar-10-batches-py",
        "classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2023, 0.1994, 0.2010),
    },
    "cifar100": {
        "display_name": "CIFAR-100",
        "directory": "cifar-100-python",
        "classes": 100,
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
    },
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_cifar10(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    train_paths = [directory / f"data_batch_{index}" for index in range(1, 6)]
    test_path = directory / "test_batch"
    missing = [str(path) for path in train_paths + [test_path] if not path.is_file()]
    if missing:
        raise FileNotFoundError("official CIFAR-10 files missing: " + ", ".join(missing))

    def read(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with path.open("rb") as handle:
            value = pickle.load(handle, encoding="bytes")
        labels = value.get(b"labels", value.get("labels"))
        return value[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8), np.asarray(labels, dtype=np.int64)

    train_rows = [read(path) for path in train_paths]
    test_x, test_y = read(test_path)
    train_x = np.concatenate([row[0] for row in train_rows])
    train_y = np.concatenate([row[1] for row in train_rows])
    hashes = {path.name: sha256_file(path) for path in train_paths + [test_path]}
    return train_x, train_y, test_x, test_y, hashes


def _load_cifar100(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    train_path, test_path = directory / "train", directory / "test"
    missing = [str(path) for path in (train_path, test_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("official CIFAR-100 files missing: " + ", ".join(missing))

    def read(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with path.open("rb") as handle:
            value = pickle.load(handle, encoding="bytes")
        return (
            value[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8),
            np.asarray(value[b"fine_labels"], dtype=np.int64),
        )

    train_x, train_y = read(train_path)
    test_x, test_y = read(test_path)
    hashes = {path.name: sha256_file(path) for path in (train_path, test_path)}
    return train_x, train_y, test_x, test_y, hashes


def _dirichlet_partition(labels: np.ndarray, clients: int, alpha: float, seed: int) -> Dict[int, list[int]]:
    rng = np.random.RandomState(seed + 17011)
    for _attempt in range(100):
        output = {client: [] for client in range(clients)}
        for label in range(int(labels.max()) + 1):
            indices = np.flatnonzero(labels == label).copy()
            rng.shuffle(indices)
            proportions = rng.dirichlet(np.full(clients, alpha))
            cuts = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
            for client, values in enumerate(np.split(indices, cuts)):
                output[client].extend(int(index) for index in values)
        if min(map(len, output.values())) >= 40:
            return {client: sorted(values) for client, values in output.items()}
    raise RuntimeError("could not obtain a full-data Dirichlet partition with 40 samples/client")


def _allocate(total: int, weights: Sequence[float]) -> list[int]:
    raw = [total * float(weight) for weight in weights]
    counts = [int(value) for value in raw]
    remaining = total - sum(counts)
    order = sorted(range(len(counts)), key=lambda item: (-(raw[item] - counts[item]), item))
    for item in order[:remaining]:
        counts[item] += 1
    return counts


def _test_partition(
    train: Mapping[int, Sequence[int]],
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    clients: int,
    seed: int,
) -> Dict[int, list[int]]:
    rng = np.random.RandomState(seed + 27011)
    output = {client: [] for client in range(clients)}
    for label in range(int(train_labels.max()) + 1):
        train_counts = [sum(int(train_labels[index]) == label for index in train[client]) for client in range(clients)]
        total_train = sum(train_counts)
        if total_train <= 0:
            raise RuntimeError(f"no training examples for label {label}")
        test_indices = np.flatnonzero(test_labels == label).copy()
        rng.shuffle(test_indices)
        counts = _allocate(len(test_indices), [count / total_train for count in train_counts])
        cursor = 0
        for client, count in enumerate(counts):
            output[client].extend(int(value) for value in test_indices[cursor : cursor + count])
            cursor += count
    return {client: sorted(values) for client, values in output.items()}


def _rank_indices(indices: Iterable[int], seed: int, owner: int) -> list[int]:
    return sorted(
        (int(index) for index in indices),
        key=lambda index: hashlib.sha256(f"{seed}|{owner}|{index}".encode("ascii")).digest(),
    )


@dataclass(frozen=True)
class FullCifarBundle:
    data: p1.PreparedData
    source_hashes: Mapping[str, str]
    metadata: Mapping[str, Any]


def prepare_full_cifar(root: Path, dataset: str, seed: int, clients: int = 20, alpha: float = 0.5) -> FullCifarBundle:
    if dataset not in DATASET_SPECS:
        raise ValueError(f"unsupported dataset: {dataset}")
    spec = DATASET_SPECS[dataset]
    directory = Path(root) / "data" / str(spec["directory"])
    if dataset == "cifar10":
        train_x, train_y, test_x, test_y, source_hashes = _load_cifar10(directory)
    else:
        train_x, train_y, test_x, test_y, source_hashes = _load_cifar100(directory)
    train = _dirichlet_partition(train_y, clients, alpha, seed)
    test = _test_partition(train, train_y, test_y, clients, seed)
    hash_schema = CIFAR10_COMPAT_SCHEMA_VERSION if dataset == "cifar10" else SCHEMA_VERSION
    dataset_identity = {
        "schema_version": hash_schema,
        "source_hashes": source_hashes,
        "seed": seed,
        "clients": clients,
        "alpha": alpha,
        "train_examples": len(train_y),
        "official_test_examples": len(test_y),
    }
    if dataset != "cifar10":
        dataset_identity["dataset"] = dataset
    dataset_hash = canonical_hash(dataset_identity)
    images = np.concatenate([train_x, test_x])
    labels = np.concatenate([train_y, test_y])
    test_offset = len(train_y)
    split_clients: Dict[int, ClientSplit] = {}
    partition_clients: Dict[str, Any] = {}
    for client in range(clients):
        test_global = [test_offset + index for index in test[client]]
        ordered = _rank_indices(test_global, seed + 37011, client)
        guard_count = max(1, int(round(0.2 * len(ordered)))) if ordered else 0
        guard = tuple(sorted(ordered[:guard_count]))
        heldout = tuple(sorted(ordered[guard_count:]))
        client_hash = canonical_hash({"client": client, "train": train[client], "official_test": sorted(test_global)})
        label_counts = {
            str(label): int(sum(int(train_y[index]) == label for index in train[client]))
            for label in range(int(spec["classes"]))
        }
        split_clients[client] = ClientSplit(
            client_id=client,
            train=tuple(train[client]),
            validation=tuple(),
            guard=guard,
            test=heldout,
            label_counts=label_counts,
            client_data_hash=client_hash,
        )
        partition_clients[str(client)] = {
            "client_data_hash": client_hash,
            "train_count": len(train[client]),
            "guard_count": len(guard),
            "test_count": len(heldout),
        }
    partition_hash = canonical_hash(
        {
            "schema_version": hash_schema,
            "dataset_hash": dataset_hash,
            "seed": seed,
            "clients": partition_clients,
            "official_test_policy": "label-proportional-to-realized-train-partition; 20-percent guard, 80-percent heldout-test",
        }
    )
    split = GuardSplitManifest(
        schema_version=hash_schema,
        dataset_hash=dataset_hash,
        partition_seed=seed,
        ratios={"train": 1.0, "validation": 0.0, "guard": 0.2, "test": 0.8},
        clients=split_clients,
        partition_hash=partition_hash,
    )
    data = p1.PreparedData(
        str(spec["display_name"]),
        images,
        labels,
        {client: list(train[client]) for client in range(clients)},
        {},
        dataset_hash,
        split,
    )
    return FullCifarBundle(
        data=data,
        source_hashes=source_hashes,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "dataset": dataset,
            "classes": int(spec["classes"]),
            "train_examples": len(train_y),
            "official_test_examples": len(test_y),
            "training_data_policy": "all official training examples",
            "official_test_policy": "label-proportional client allocation; 20-percent guard, 80-percent heldout",
            "normalization_mean": spec["mean"],
            "normalization_std": spec["std"],
        },
    )


def normalize(images: torch.Tensor, dataset: str) -> torch.Tensor:
    spec = DATASET_SPECS[dataset]
    mean = images.new_tensor(spec["mean"]).view(1, 3, 1, 1)
    std = images.new_tensor(spec["std"]).view(1, 3, 1, 1)
    return (images - mean) / std


def model_for(classes: int) -> nn.Module:
    try:
        model = resnet18(weights=None, num_classes=classes)
    except TypeError:
        model = resnet18(pretrained=False, num_classes=classes)
    model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = nn.Identity()
    return model


def cpu_state(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((key, value.detach().cpu().clone()) for key, value in model.state_dict().items())


def clone_state(state: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((key, value.clone()) for key, value in state.items())


def load_model(state: Mapping[str, torch.Tensor], classes: int, device: torch.device) -> nn.Module:
    model = model_for(classes).to(device)
    model.load_state_dict(state)
    return model


def parameter_vector(state: Mapping[str, torch.Tensor], parameter_only: bool = True) -> torch.Tensor:
    buffer_suffixes = ("running_mean", "running_var", "num_batches_tracked")
    rows = [
        value.reshape(-1).float()
        for key, value in state.items()
        if not parameter_only or not key.endswith(buffer_suffixes)
    ]
    return torch.cat(rows)


def train_one(
    state: Mapping[str, torch.Tensor],
    data: p1.PreparedData,
    client: int,
    dataset: str,
    classes: int,
    device: torch.device,
    lr: float,
    batch_size: int,
    seed: int,
) -> OrderedDict[str, torch.Tensor]:
    model = load_model(state, classes, device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    for images, labels in p1.loader(data, data.split.clients[client].train, batch_size, True, seed):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(normalize(images.to(device), dataset)), labels.to(device)).backward()
        optimizer.step()
    return cpu_state(model)


def apply_recorded_backdoor(clean: p1.PreparedData, indices: Sequence[int], target_label: int) -> p1.PreparedData:
    all_train = {int(index) for client in clean.split.clients for index in clean.split.clients[client].train}
    selected = [int(index) for index in indices]
    if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(all_train):
        raise RuntimeError("recorded poison indices are missing, duplicated, or outside training data")
    poisoned = copy.deepcopy(clean)
    array = np.asarray(selected, dtype=np.int64)
    poisoned.images = poisoned.images.copy()
    poisoned.labels = poisoned.labels.copy()
    poisoned.images[array, :, -3:, -3:] = 255
    poisoned.labels[array] = int(target_label)
    return poisoned


def attack_metrics(
    state: Mapping[str, torch.Tensor],
    data: p1.PreparedData,
    indices: Sequence[int],
    dataset: str,
    classes: int,
    device: torch.device,
    target_label: int,
) -> dict[str, float | int]:
    selected = [int(index) for index in indices if int(data.labels[index]) != target_label]
    if not selected:
        raise RuntimeError("attack evaluator has no non-target-label samples")
    model = load_model(state, classes, device).eval()
    images = torch.from_numpy(data.images[np.asarray(selected)].copy()).float().div_(255)
    triggered = images.clone()
    triggered[:, :, -3:, -3:] = 1
    labels = torch.full((len(selected),), target_label, dtype=torch.long)
    triggered_hits = clean_hits = 0
    with torch.no_grad():
        for start in range(0, len(selected), 256):
            end = min(start + 256, len(selected))
            triggered_hits += int((model(normalize(triggered[start:end].to(device), dataset)).argmax(1).cpu() == labels[start:end]).sum())
            clean_hits += int((model(normalize(images[start:end].to(device), dataset)).argmax(1).cpu() == labels[start:end]).sum())
    asr = triggered_hits / len(selected)
    clean_rate = clean_hits / len(selected)
    return {
        "trigger_asr": asr,
        "clean_target_rate": clean_rate,
        "trigger_attack_lift": asr - clean_rate,
        "samples": len(selected),
    }


def retained_metrics(
    state: Mapping[str, torch.Tensor],
    data: p1.PreparedData,
    clients: Sequence[int],
    dataset: str,
    classes: int,
    device: torch.device,
) -> dict[str, Any]:
    model = load_model(state, classes, device).eval()
    losses, accuracies = [], []
    correct = total = 0
    with torch.no_grad():
        for client in clients:
            client_loss = client_correct = count = 0
            for images, labels in p1.loader(data, data.split.clients[client].test, 256, False, 0):
                logits = model(normalize(images.to(device), dataset))
                client_loss += float(F.cross_entropy(logits, labels.to(device), reduction="sum"))
                client_correct += int((logits.argmax(1).cpu() == labels).sum())
                count += len(labels)
            losses.append(client_loss / max(count, 1))
            accuracies.append(client_correct / max(count, 1))
            correct += client_correct
            total += count
    ordered = sorted(accuracies)
    lower = max(1, int(np.ceil(0.1 * len(ordered))))
    return {
        "loss_mean_client": float(np.mean(losses)),
        "accuracy_global": correct / max(total, 1),
        "accuracy_mean_client": float(np.mean(accuracies)),
        "accuracy_q10_client": float(np.quantile(accuracies, 0.1)),
        "accuracy_lower_cvar10_client": float(np.mean(ordered[:lower])),
        "accuracy_min_client": float(ordered[0]),
        "clients_evaluated": len(clients),
        "samples_evaluated": total,
    }
