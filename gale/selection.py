"""CountSketch, conditional selection and projection."""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import torch


@dataclass(frozen=True)
class FrozenConfig:
    subset_size: int = 14
    sketch_buckets: int = 256
    sketch_bits: int = 8
    sketch_seeds: Tuple[int, ...] = (101, 211, 307)
    message_bits: int = 8
    unlearning_rounds: int = 2
    recovery_rounds: int = 1
    unlearning_lr: float = 0.03
    recovery_lr: float = 0.01
    batch_size: int = 128
    local_epochs: int = 1

    def validate(self, retained_count: int) -> None:
        expected = FrozenConfig()
        if self != expected:
            raise ValueError("RCS-OSD v25 frozen configuration changed")
        if retained_count != 19 or self.subset_size >= retained_count:
            raise ValueError("formal protocol requires 19 retained owners and fixed k=14")


class ContractError(RuntimeError):
    pass


class DisclosureContract:
    """Logical owner-disclosure state machine; not a cryptographic protocol."""

    def __init__(
        self,
        model_version: str,
        target: int,
        retained: Sequence[int],
        nonce: str,
        k: int,
        target_sketch_seeds: Sequence[int],
    ):
        if not model_version or not nonce or target in retained or len(set(retained)) != len(retained):
            raise ContractError("invalid request identity")
        seeds = tuple(int(seed) for seed in target_sketch_seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ContractError("invalid target sketch specification")
        self.model_version = str(model_version)
        self.target = int(target)
        self.retained = tuple(sorted(int(owner) for owner in retained))
        self.nonce = str(nonce)
        self.k = int(k)
        self.required_target_sketch_seeds = seeds
        self.phase = "AUTHORIZED"
        self.target_signal_received = False
        self.target_sketch_seeds = set()
        self.sketch_owners = set()
        self.selected = tuple()
        self.full_owners = set()
        self.recovery_owners = set()

    def add_target_signal(self, owner: int, model_version: str) -> None:
        if self.phase != "AUTHORIZED":
            raise ContractError("target signal disclosed out of order")
        if owner != self.target or model_version != self.model_version:
            raise ContractError("stale or unauthorized target signal")
        self.target_signal_received = True
        self.phase = "TARGET_SIGNAL_BOUND"

    def add_target_sketch(self, owner: int, model_version: str, sketch_seed: int) -> None:
        if self.phase not in {"TARGET_SIGNAL_BOUND", "TARGET_SKETCHING"}:
            raise ContractError("target sketch disclosed out of order")
        if owner != self.target or model_version != self.model_version:
            raise ContractError("stale or unauthorized target sketch")
        seed = int(sketch_seed)
        if seed not in self.required_target_sketch_seeds:
            raise ContractError("unexpected target sketch seed")
        if seed in self.target_sketch_seeds:
            raise ContractError("duplicate target sketch disclosure")
        self.target_sketch_seeds.add(seed)
        self.phase = "TARGET_SKETCHING"

    def add_sketch(self, owner: int, model_version: str) -> None:
        if self.phase not in {"TARGET_SKETCHING", "SKETCHING"}:
            raise ContractError("sketch disclosed out of order")
        if self.target_sketch_seeds != set(self.required_target_sketch_seeds):
            raise ContractError("retained sketch precedes complete target sketches")
        if model_version != self.model_version or owner not in self.retained:
            raise ContractError("stale or unauthorized sketch")
        if owner in self.sketch_owners:
            raise ContractError("duplicate sketch disclosure")
        self.sketch_owners.add(int(owner))
        self.phase = "SKETCHING"

    def seal_selection(self, selected: Sequence[int]) -> None:
        if (
            self.phase != "SKETCHING"
            or not self.target_signal_received
            or self.target_sketch_seeds != set(self.required_target_sketch_seeds)
            or self.sketch_owners != set(self.retained)
        ):
            raise ContractError("selection requires complete target and retained sketch coverage")
        selected_tuple = tuple(int(owner) for owner in selected)
        if len(selected_tuple) != self.k or len(set(selected_tuple)) != self.k:
            raise ContractError("selection size or uniqueness failure")
        if not set(selected_tuple).issubset(self.sketch_owners):
            raise ContractError("selected owner lacks a sketch")
        self.selected = selected_tuple
        self.phase = "SELECTION_SEALED"

    def add_full_gradient(self, owner: int) -> None:
        if self.phase not in {"SELECTION_SEALED", "FULL_DISCLOSURE"}:
            raise ContractError("full gradient disclosed out of order")
        if owner not in self.selected or owner in self.full_owners:
            raise ContractError("unselected or duplicate full-gradient disclosure")
        self.full_owners.add(int(owner))
        self.phase = "FULL_DISCLOSURE"

    def close_unlearning(self) -> None:
        if self.phase != "FULL_DISCLOSURE" or self.full_owners != set(self.selected):
            raise ContractError("selected-owner disclosure is incomplete")
        self.phase = "UNLEARNING_COMPLETE"

    def add_recovery(self, owner: int) -> None:
        if self.phase not in {"UNLEARNING_COMPLETE", "RECOVERY"}:
            raise ContractError("recovery disclosed out of order")
        if owner not in self.retained or owner in self.recovery_owners:
            raise ContractError("unauthorized or duplicate recovery disclosure")
        self.recovery_owners.add(int(owner))
        self.phase = "RECOVERY"

    def complete(self) -> Mapping[str, object]:
        if self.phase != "RECOVERY" or self.recovery_owners != set(self.retained):
            raise ContractError("recovery coverage is incomplete")
        self.phase = "COMPLETE"
        return self.receipt()

    def receipt(self) -> Mapping[str, object]:
        return {
            "model_version": self.model_version,
            "target": self.target,
            "nonce": self.nonce,
            "phase": self.phase,
            "target_signal_owner": self.target if self.target_signal_received else None,
            "required_target_sketch_seeds": list(self.required_target_sketch_seeds),
            "target_sketch_seeds": sorted(self.target_sketch_seeds),
            "retained_owners": list(self.retained),
            "sketch_owners": sorted(self.sketch_owners),
            "selected_owners": list(self.selected),
            "full_gradient_owners": sorted(self.full_owners),
            "recovery_owners": sorted(self.recovery_owners),
            "unselected_full_gradient_disclosures": 0,
        }


def parameter_layout(model: torch.nn.Module) -> List[Tuple[int, int]]:
    layout, offset = [], 0
    for parameter in model.parameters():
        stop = offset + parameter.numel()
        layout.append((offset, stop))
        offset = stop
    return layout


def quantize_layerwise(vector: torch.Tensor, model: torch.nn.Module, bits: int = 8):
    if bits != 8:
        raise ValueError("frozen formal method requires 8-bit full messages")
    qmax, decoded, payload = 127, [], 0
    for start, stop in parameter_layout(model):
        chunk = vector[start:stop]
        maximum = float(chunk.abs().max())
        scale = maximum / qmax if maximum > 0.0 else 1.0
        decoded.append(torch.clamp(torch.round(chunk / scale), -qmax, qmax) * scale)
        payload += chunk.numel() + 4
    return torch.cat(decoded), payload


def countsketch_layout(length: int, buckets: int, seed: int):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    indices = torch.randint(0, buckets, (length,), generator=generator, dtype=torch.int64)
    signs = torch.randint(0, 2, (length,), generator=generator, dtype=torch.int8)
    signs = signs.to(torch.float32).mul_(2.0).sub_(1.0)
    return indices, signs


def quantized_countsketch(vector: torch.Tensor, indices: torch.Tensor, signs: torch.Tensor, buckets: int):
    sketch = torch.zeros(buckets, dtype=vector.dtype, device=vector.device)
    sketch.scatter_add_(0, indices.to(vector.device), vector * signs.to(vector.device, dtype=vector.dtype))
    maximum = float(sketch.abs().max())
    scale = maximum / 127.0 if maximum > 0.0 else 1.0
    return torch.clamp(torch.round(sketch / scale), -127, 127) * scale, buckets + 4


def effective_sketch_seeds(config: FrozenConfig, layout_seed: int) -> Tuple[int, ...]:
    return tuple(
        int(layout_seed) + offset * 1_000_003 + int(public_seed)
        for offset, public_seed in enumerate(config.sketch_seeds)
    )


def quantized_sketch_messages(
    vector: torch.Tensor,
    config: FrozenConfig,
    seeds: Sequence[int],
):
    expected = tuple(int(seed) for seed in seeds)
    if len(expected) != len(config.sketch_seeds) or len(set(expected)) != len(expected):
        raise ValueError("invalid effective sketch seeds")
    messages, payload = [], 0
    for seed in expected:
        indices, signs = countsketch_layout(vector.numel(), config.sketch_buckets, seed)
        sketch, size = quantized_countsketch(
            vector,
            indices.to(vector.device),
            signs.to(vector.device),
            config.sketch_buckets,
        )
        messages.append(sketch)
        payload += size
    return torch.stack(messages), payload


def greedy_conditional_selection_with_audit(
    gram: torch.Tensor, correlations: torch.Tensor, k: int
):
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or correlations.shape != (gram.shape[0],):
        raise ValueError("invalid Gram/correlation dimensions")
    selected, trace = [], []
    diagonal = torch.diagonal(gram)
    for _ in range(k):
        if selected:
            indices = torch.tensor(selected, dtype=torch.long, device=gram.device)
            selected_gram = gram.index_select(0, indices).index_select(1, indices)
            inverse = torch.linalg.pinv(selected_gram, rcond=1e-6)
            cross = gram.index_select(1, indices)
            residual = correlations - cross @ (inverse @ correlations.index_select(0, indices))
            conditional_norm = diagonal - torch.sum((cross @ inverse) * cross, dim=1)
        else:
            residual, conditional_norm = correlations, diagonal
        gains = residual.square() / conditional_norm.clamp_min(1e-12)
        if selected:
            gains[torch.tensor(selected, dtype=torch.long, device=gram.device)] = -torch.inf
        chosen = int(torch.argmax(gains))
        if not torch.isfinite(gains[chosen]):
            chosen = next(index for index in range(len(gains)) if index not in selected)
        competitors = gains.clone()
        competitors[chosen] = -torch.inf
        runner_up = float(torch.max(competitors))
        chosen_gain = float(gains[chosen])
        selected.append(chosen)
        chosen_indices = torch.tensor(selected, dtype=torch.long, device=gram.device)
        chosen_gram = gram.index_select(0, chosen_indices).index_select(1, chosen_indices)
        eigenvalues = torch.linalg.eigvalsh((chosen_gram + chosen_gram.T) * 0.5)
        largest = float(eigenvalues.abs().max()) if eigenvalues.numel() else 0.0
        rank_tolerance = torch.finfo(eigenvalues.dtype).eps * max(chosen_gram.shape) * largest
        positive = eigenvalues[eigenvalues > rank_tolerance]
        numerical_rank = int(positive.numel())
        positive_condition = (
            float(positive.max() / positive.min()) if positive.numel() else math.inf
        )
        trace.append({
            "step": len(selected) - 1,
            "chosen_index": chosen,
            "chosen_gain": chosen_gain,
            "runner_up_gain": runner_up,
            "gain_margin": chosen_gain - runner_up,
            "chosen_conditional_norm": float(conditional_norm[chosen]),
            "selected_gram_numerical_rank": numerical_rank,
            "selected_gram_rank_deficient": numerical_rank < len(selected),
            "selected_gram_minimum_positive_eigenvalue": (
                float(positive.min()) if positive.numel() else 0.0
            ),
            "selected_gram_positive_spectrum_condition_number": positive_condition,
        })
    return selected, trace


def select_from_sketch_messages_with_audit(
    target_messages: torch.Tensor,
    retained_messages: torch.Tensor,
    k: int,
):
    if target_messages.ndim != 2 or retained_messages.ndim != 3:
        raise ValueError("invalid sketch-message dimensions")
    if (
        retained_messages.shape[0] != target_messages.shape[0]
        or retained_messages.shape[2] != target_messages.shape[1]
    ):
        raise ValueError("target and retained sketch layouts differ")
    gram = torch.einsum("mib,mjb->ij", retained_messages, retained_messages) / target_messages.shape[0]
    correlations = torch.einsum("mib,mb->i", retained_messages, target_messages) / target_messages.shape[0]
    return greedy_conditional_selection_with_audit(gram, correlations, k)


def sketch_coverage_diagnostics(
    target_messages: torch.Tensor,
    retained_messages: torch.Tensor,
    selected: Sequence[int],
):
    """Estimate selected-to-full OSD geometry using disclosed sketches only."""
    if target_messages.ndim != 2 or retained_messages.ndim != 3:
        raise ValueError("invalid sketch-message dimensions")
    if (
        retained_messages.shape[0] != target_messages.shape[0]
        or retained_messages.shape[2] != target_messages.shape[1]
    ):
        raise ValueError("target and retained sketch layouts differ")
    selected_indices = torch.tensor(
        [int(index) for index in selected], dtype=torch.long,
        device=retained_messages.device,
    )
    if (
        selected_indices.numel() == 0
        or selected_indices.unique().numel() != selected_indices.numel()
        or int(selected_indices.min()) < 0
        or int(selected_indices.max()) >= retained_messages.shape[1]
    ):
        raise ValueError("invalid selected retained rows")
    views = float(target_messages.shape[0])
    gram = torch.einsum("mib,mjb->ij", retained_messages, retained_messages) / views
    correlations = torch.einsum("mib,mb->i", retained_messages, target_messages) / views
    target_energy = torch.sum(target_messages.square()) / views

    def coverage(indices: torch.Tensor):
        local_gram = gram.index_select(0, indices).index_select(1, indices)
        local_correlations = correlations.index_select(0, indices)
        return torch.dot(
            local_correlations,
            torch.linalg.pinv(local_gram, rcond=1e-6) @ local_correlations,
        ).clamp_min(0.0)

    all_indices = torch.arange(retained_messages.shape[1], device=retained_messages.device)
    selected_coverage = coverage(selected_indices)
    full_coverage = coverage(all_indices)
    signed_coverage_gap = full_coverage - selected_coverage
    coverage_gap = signed_coverage_gap.clamp_min(0.0)
    monotonicity_violation = (-signed_coverage_gap).clamp_min(0.0)
    full_residual_energy = (target_energy - full_coverage).clamp_min(0.0)
    selected_residual_energy = (target_energy - selected_coverage).clamp_min(0.0)
    denominator = max(float(full_coverage), torch.finfo(target_messages.dtype).eps)
    residual_denominator = max(
        float(selected_residual_energy), torch.finfo(target_messages.dtype).eps
    )
    estimated_cosine = math.sqrt(
        max(0.0, float(full_residual_energy)) / residual_denominator
    )
    return {
        "source": "quantized_sketch_messages_only",
        "estimated_target_energy": float(target_energy),
        "estimated_selected_coverage": float(selected_coverage),
        "estimated_full_retained_coverage": float(full_coverage),
        "estimated_selected_to_full_coverage_ratio": float(selected_coverage) / denominator,
        "estimated_signed_full_minus_selected_coverage": float(signed_coverage_gap),
        "estimated_nested_monotonicity_violation": float(monotonicity_violation),
        "estimated_raw_direction_squared_error_to_full_osd": float(coverage_gap),
        "estimated_full_osd_residual_energy": float(full_residual_energy),
        "estimated_selected_osd_residual_energy": float(selected_residual_energy),
        "estimated_raw_direction_cosine_to_full_osd": min(1.0, estimated_cosine),
        "diagnostic_only": True,
    }


def select_by_norm(retained: torch.Tensor, k: int):
    indices = torch.argsort(retained.square().sum(dim=1), descending=True)[:k]
    return [int(index) for index in indices], 4 * retained.shape[0]


def orthogonal_direction(target: torch.Tensor, retained: torch.Tensor):
    gram_inverse = torch.linalg.pinv(retained @ retained.T, rcond=1e-6)
    direction = target - retained.T @ (gram_inverse @ (retained @ target))
    target_norm, direction_norm = target.norm(), direction.norm()
    if float(target_norm) > 0.0 and float(direction_norm) > torch.finfo(direction.dtype).eps:
        direction = direction * (target_norm / direction_norm)
    else:
        direction = torch.zeros_like(target)
    return direction


def recovery_rows(gradients: torch.Tensor, displacement: torch.Tensor):
    """Project retained gradients off the deletion displacement and restore row norms."""
    denominator = torch.dot(displacement, displacement)
    if denominator <= torch.finfo(gradients.dtype).eps:
        return gradients.clone()
    projected = gradients - (gradients @ displacement).unsqueeze(1) * displacement.unsqueeze(0) / denominator
    source_norm = gradients.norm(dim=1)
    projected_norm = projected.norm(dim=1).clamp_min(torch.finfo(gradients.dtype).eps)
    return projected * (source_norm / projected_norm).unsqueeze(1)


def expected_payload_bytes(parameter_count: int, layers: int, retained_count: int, strategy: str, config: FrozenConfig):
    full = parameter_count + 4 * layers
    if strategy == "sketch":
        selector = config.unlearning_rounds * (retained_count + 1) * len(config.sketch_seeds) * (config.sketch_buckets + 4)
        selected = config.subset_size
    elif strategy == "norm":
        selector = config.unlearning_rounds * retained_count * 4
        selected = config.subset_size
    elif strategy == "all":
        selector, selected = 0, retained_count
    else:
        raise ValueError("unknown strategy")
    return selector + config.unlearning_rounds * (selected + 1) * full + config.recovery_rounds * retained_count * full
