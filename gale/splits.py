"""Split containers used by the frozen GALE-FU CIFAR worker."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Tuple

@dataclass(frozen=True)
class ClientSplit:
    client_id: int
    train: Tuple[int, ...]
    validation: Tuple[int, ...]
    guard: Tuple[int, ...]
    test: Tuple[int, ...]
    label_counts: Mapping[str, int]
    client_data_hash: str

    @property
    def sample_count(self) -> int:
        return len(self.train) + len(self.validation) + len(self.guard) + len(self.test)


@dataclass(frozen=True)
class GuardSplitManifest:
    schema_version: str
    dataset_hash: str
    partition_seed: int
    ratios: Mapping[str, float]
    clients: Mapping[int, ClientSplit]
    partition_hash: str

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["clients"] = {str(key): asdict(value) for key, value in self.clients.items()}
        return payload

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
