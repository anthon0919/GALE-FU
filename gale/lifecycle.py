"""Owner admission, removal and recovery."""

from __future__ import annotations
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


BN_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


BN_POLICY = "selected-owner sample-weighted FedAvg buffers; integer counters included"


COMMUNICATION_COMPARISON_POLICY = "OBSERVED_BYTES_HETEROGENEOUS_ENCODING_NOT_STRICT_MATCHED_PRECISION"


def communication_accounting_regime(method_id: str) -> dict[str, Any]:
    """Describe the actual payload encoding; this metadata never changes execution."""
    fp32 = {"encoding": "FP32_UNCOMPRESSED", "value_bits": 32,
            "payload_scope": "TRAINABLE_PARAMETER_VECTOR_ONLY", "metadata_bytes": 0}
    int8_parameters = {"encoding": "LAYERWISE_SIGNED_INT8_WITH_FP32_SCALE", "value_bits": 8,
                       "payload_scope": "TRAINABLE_PARAMETER_VECTOR_ONLY", "scale_bytes_per_layer": 4}
    int8_sketch = {"encoding": "SIGNED_INT8_COUNTSKETCH_WITH_FP32_SCALE", "value_bits": 8,
                   "payload_scope": "LOW_FIDELITY_SKETCH", "scale_bytes_per_sketch": 4}
    native_state = {"encoding": "NATIVE_STATE_DICT_DTYPES", "value_bits": "PER_TENSOR_DTYPE",
                    "payload_scope": "TRAINABLE_PARAMETERS_AND_BN_BUFFERS",
                    "includes_integer_num_batches_tracked": True}
    if method_id == "M3":
        phases = [{"phase": "removal_and_recovery", "high_fidelity": fp32, "low_fidelity": None}]
        identity = "OFFICIAL_ADAPTED_FP32_PARAMETER_VECTOR"
    elif method_id in ("M4", "M5"):
        phases = [
            {"phase": "RCS_removal", "high_fidelity": int8_parameters,
             "low_fidelity": int8_sketch if method_id == "M5" else None},
            {"phase": "Full_Norm_recovery", "high_fidelity": int8_parameters, "low_fidelity": None},
        ]
        identity = "LAYERWISE_INT8_PARAMETER_MESSAGES"
    elif method_id in ("M6", "M7", "A4", "A5", "A6"):
        phases = [
            {"phase": "RCS_removal", "high_fidelity": int8_parameters, "low_fidelity": int8_sketch},
            {"phase": "Full_Norm_recovery", "high_fidelity": int8_parameters, "low_fidelity": None},
            {"phase": "SGCR_recovery", "high_fidelity": native_state, "low_fidelity": int8_sketch},
        ]
        identity = "MIXED_INT8_REMOVAL_AND_NATIVE_SGCR_STATE"
    else:
        phases = [{"phase": "request", "high_fidelity": fp32, "low_fidelity": None}]
        identity = "FP32_PARAMETER_VECTOR"
    return {"regime_id": identity, "comparison_policy": COMMUNICATION_COMPARISON_POLICY,
            "strict_matched_precision_comparison": False, "phase_regimes": phases}


def canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def tensor_hash(torch, state: Mapping[str, Any]) -> str:
    rows = []
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        if not bool(torch.isfinite(tensor.float()).all().item()):
            raise RuntimeError("non-finite checkpoint tensor: %s" % key)
        rows.append({"key": key, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                     "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest()})
    return canonical_hash(rows)


def state_byte_metadata(state: Mapping[str, Any]) -> tuple[int, int]:
    parameter = sum(int(value.numel() * value.element_size()) for key, value in state.items()
                    if value.is_floating_point() and not key.endswith(BN_SUFFIXES))
    buffers = sum(int(value.numel() * value.element_size()) for key, value in state.items()
                  if not (value.is_floating_point() and not key.endswith(BN_SUFFIXES)))
    return parameter, buffers


def resolve_data(common, repo: Path, task: Mapping[str, Any], poisoned: bool):
    common.seed_all(int(task["seed"]))
    bundle = common.prepare_full_cifar(Path(repo), task["dataset"], int(task["seed"]),
                                       int(task["client_count"]), float(task["dirichlet_alpha"]))
    data = bundle.data
    if data.dataset_hash != task["dataset_hash"] or data.split.partition_hash != task["partition_hash"]:
        raise RuntimeError("dataset or partition identity mismatch: %s" % task["task_id"])
    test_split = canonical_hash({str(owner): {
        "guard": [int(value) for value in data.split.clients[owner].guard],
        "heldout": [int(value) for value in data.split.clients[owner].test],
    } for owner in range(int(task["client_count"]))})
    target = int(task["target_owner_id"])
    identity_checks = {
        "test_split_hash": test_split,
        "target_train_index_sha256": canonical_hash([int(value) for value in data.split.clients[target].train]),
        "target_guard_index_sha256": canonical_hash([int(value) for value in data.split.clients[target].guard]),
        "target_heldout_index_sha256": canonical_hash([int(value) for value in data.split.clients[target].test]),
    }
    for key, observed in identity_checks.items():
        if task.get(key) != observed:
            raise RuntimeError("materialized task identity mismatch (%s): %s" % (key, task["task_id"]))
    if poisoned and task["track"] == "CONTROLLED":
        attack = task.get("attack")
        if not isinstance(attack, dict) or not isinstance(attack.get("poisoned_train_indices"), list):
            raise RuntimeError("controlled attack identity missing")
        if canonical_hash([int(value) for value in attack["poisoned_train_indices"]]) != attack.get("poisoned_train_index_sha256"):
            raise RuntimeError("controlled poison index hash mismatch")
        data = common.apply_recorded_backdoor(data, attack["poisoned_train_indices"], int(attack["target_label"]))
    return data


def budgeted_selection(raw_selected: Sequence[int], retained: Sequence[int], authorized: set[int],
                       budget: int, k: int) -> tuple[list[int], dict[str, Any]]:
    if not 0 < int(k) <= int(budget) <= len(retained):
        raise RuntimeError("invalid k/budget/client domain")
    preferred = list(dict.fromkeys(int(value) for value in raw_selected))
    authorized_before = set(authorized)
    order = list(preferred)
    order.extend(index for index in range(len(retained)) if index not in order)
    selected, blocked, blocked_indices, new_count, reused = [], 0, [], 0, 0
    for index in order:
        owner = int(retained[index])
        if owner in authorized:
            selected.append(index)
            reused += 1
        elif len(authorized) < int(budget):
            selected.append(index)
            authorized.add(owner)
            new_count += 1
        else:
            blocked += 1
            blocked_indices.append(index)
        if len(selected) == int(k):
            break
    if len(selected) != int(k):
        raise RuntimeError("budget exhausted before fixed-k selection")
    return selected, {"new_owner_admissions": new_count, "reused_owner_count": reused,
                      "blocked_new_owner_candidates": blocked,
                      "blocked_candidate_indices": blocked_indices,
                      "preferred_pre_budget_indices": preferred,
                      "blocked_preferred_indices": [index for index in preferred if index not in selected],
                      "selected_fallback_indices": [index for index in selected if index not in preferred],
                      "authorized_owner_ids_before": sorted(authorized_before),
                      "authorized_owner_ids_after": sorted(authorized)}


def _parameter_keys(state: Mapping[str, Any]) -> list[str]:
    return [key for key, value in state.items() if value.is_floating_point() and not key.endswith(BN_SUFFIXES)]


def selected_state(common, torch, current: Mapping[str, Any], local_states: Sequence[Mapping[str, Any]],
                   selected: Sequence[int], weights, sample_counts: Sequence[int]):
    output = common.clone_state(current)
    if abs(sum(float(weights[index]) for index in range(len(selected)))) <= 1e-12:
        raise RuntimeError("selected reconstruction weights sum to zero")
    for key in _parameter_keys(current):
        delta = torch.zeros_like(current[key], dtype=torch.float32)
        for local_index in range(len(selected)):
            delta.add_((local_states[local_index][key].float() - current[key].float()) * float(weights[local_index]))
        output[key] = (current[key].float() + delta).to(dtype=current[key].dtype)
    selected_counts = [float(sample_counts[index]) for index in selected]
    total = sum(selected_counts)
    if total <= 0:
        raise RuntimeError("selected owner sample weights are empty")
    for key in current:
        if key in _parameter_keys(current):
            continue
        value = torch.zeros_like(current[key], dtype=torch.float64)
        for local_index, count in enumerate(selected_counts):
            value.add_(local_states[local_index][key].double() * (count / total))
        output[key] = value.to(dtype=current[key].dtype)
    return output


def solve_weights(torch, sketches, target, selected: Sequence[int]):
    columns = sketches.index_select(0, torch.tensor(selected, dtype=torch.long, device=sketches.device))
    columns = columns.reshape(len(selected), -1).T.to(torch.float64)
    target64 = target.reshape(-1).to(torch.float64)
    solution = torch.linalg.lstsq(columns, target64).solution
    residual = float(torch.linalg.vector_norm(columns @ solution - target64).item())
    try:
        condition = float(torch.linalg.cond(columns).item())
    except RuntimeError:
        condition = math.inf
    return solution.to(dtype=sketches.dtype), residual, condition


def _config(core, schedule: Mapping[str, Any]):
    return core.FrozenConfig(subset_size=14, sketch_buckets=int(schedule["sketch_buckets"]),
                             sketch_bits=int(schedule["sketch_bits"]),
                             sketch_seeds=tuple(int(x) for x in schedule["sketch_seeds"]),
                             message_bits=int(schedule["message_bits"]),
                             unlearning_rounds=int(schedule["unlearning_rounds"]),
                             recovery_rounds=int(schedule["fullnorm_recovery_rounds"]),
                             unlearning_lr=float(schedule["learning_rate"]),
                             recovery_lr=float(schedule["recovery_learning_rate"]),
                             batch_size=int(schedule["batch_size"]), local_epochs=int(schedule["local_epochs"]))


def _removal_budgeted(torch, common, core, endpoint, origin_state, data, task, retained, device,
                      base_seed: int, budget: int, k: int, schedule, author_uce, on_stage=None):
    config = _config(core, schedule)
    model = common.load_model(origin_state, int(origin_state["fc.weight"].shape[0]), device)
    authorized: set[int] = set()
    rounds, total_bytes, high_bytes, low_bytes = [], 0, 0, 0
    optimizer_steps = examples = 0
    for round_index in range(config.unlearning_rounds):
        target_gradient, steps, seen = endpoint.client_gradient(
            model, data, int(task["target_owner_id"]), common, task["dataset"], device,
            config.unlearning_lr, config.batch_size, config.local_epochs,
            base_seed + 10_000_000 + round_index * 100_003 + int(task["target_owner_id"]), True, author_uce)
        optimizer_steps += int(steps); examples += int(seen)
        layout_seed = base_seed * 10_000_019 + round_index * 100_003 + int(task["target_owner_id"])
        seeds = core.effective_sketch_seeds(config, layout_seed)
        target_messages, target_sketch_bytes = core.quantized_sketch_messages(target_gradient, config, seeds)
        target_q, target_full_bytes = core.quantize_layerwise(target_gradient.to(device), model, config.message_bits)
        sketches, retained_cache = [], {}
        for owner in retained:
            gradient, steps, seen = endpoint.client_gradient(
                model, data, owner, common, task["dataset"], device, config.unlearning_lr,
                config.batch_size, config.local_epochs, base_seed + 20_000_000 + round_index * 100_003 + owner,
                False, author_uce)
            optimizer_steps += int(steps); examples += int(seen)
            retained_cache[int(owner)] = gradient
            sketch, _ = core.quantized_sketch_messages(gradient, config, seeds)
            sketches.append(sketch.float())
        retained_messages = torch.stack(sketches).permute(1, 0, 2).contiguous()
        raw, trace = core.select_from_sketch_messages_with_audit(target_messages, retained_messages, int(k))
        selected, admission = budgeted_selection(raw, retained, authorized, budget, k)
        selected_owners = [int(retained[index]) for index in selected]
        preferred_owners = [int(retained[index]) for index in raw]
        score_by_index = {int(index): float(row["chosen_gain"]) for index, row in zip(raw, trace)}
        selected_rows, selected_payload = [], 0
        for owner in selected_owners:
            gradient = retained_cache[int(owner)]
            decoded, payload = core.quantize_layerwise(gradient.to(device), model, config.message_bits)
            selected_rows.append(decoded); selected_payload += int(payload)
        direction = core.orthogonal_direction(target_q, torch.stack(selected_rows))
        before = endpoint.parameter_vector(model)
        endpoint.set_parameter_vector(model, before - config.unlearning_lr * direction.to(before.device))
        if on_stage is not None:
            on_stage(f"Removal{round_index + 1}", common.cpu_state(model))
        retained_sketch_bytes = len(retained) * len(seeds) * (config.sketch_buckets + 4)
        round_low = int(target_sketch_bytes) + int(retained_sketch_bytes)
        round_high = int(target_full_bytes) + int(selected_payload)
        low_bytes += round_low; high_bytes += round_high; total_bytes += round_low + round_high
        rounds.append({"phase": "RCS_removal", "round": round_index + 1,
                       "selected_owner_ids": selected_owners, "authorized_owner_ids_after": sorted(authorized),
                       "preferred_pre_budget_owner_ids": preferred_owners,
                       "preferred_pre_budget_scores": [score_by_index[index] for index in raw],
                       "blocked_new_owner_ids": [int(retained[index]) for index in admission["blocked_candidate_indices"]],
                       "blocked_preferred_owner_ids": [int(retained[index]) for index in admission["blocked_preferred_indices"]],
                       "blocked_candidate_scores_or_marginal_gains": [score_by_index[index] for index in admission["blocked_preferred_indices"]],
                       "selected_fallback_owner_ids": [int(retained[index]) for index in admission["selected_fallback_indices"]],
                       "selected_high_fidelity_release_count": len(selected_owners),
                       "low_fidelity_bytes": round_low, "high_fidelity_bytes": round_high,
                       "unselected_high_fidelity_reads": 0, "budget_ineligible_high_fidelity_reads": 0,
                       "new_owner_admissions_per_round": admission["new_owner_admissions"],
                       "reused_owner_count_per_round": admission["reused_owner_count"],
                       "blocked_new_owner_candidates_per_round": admission["blocked_new_owner_candidates"],
                       "budget_saturation_round": round_index + 1 if len(authorized) == budget else None,
                       "selector_trace": trace, "effective_sketch_seeds": [int(value) for value in seeds]})
        del target_gradient, target_messages, retained_messages, sketches, retained_cache, selected_rows, direction
    state = common.cpu_state(model)
    del model
    torch.cuda.empty_cache()
    return state, rounds, authorized, {"total": total_bytes, "high": high_bytes, "low": low_bytes,
                                       "optimizer_steps": optimizer_steps, "examples": examples}


def _fullnorm_budgeted(torch, common, core, endpoint, current_state, origin_state, data, task, retained,
                       device, base_seed, authorized, budget, schedule, author_uce):
    model = common.load_model(current_state, int(current_state["fc.weight"].shape[0]), device)
    origin_model = common.load_model(origin_state, int(origin_state["fc.weight"].shape[0]), device)
    displacement = (endpoint.parameter_vector(model) - endpoint.parameter_vector(origin_model)).detach().cpu()
    before_authorized = set(authorized)
    for owner in retained:
        if len(authorized) >= budget:
            break
        authorized.add(int(owner))
    selected_owners = [int(owner) for owner in retained if int(owner) in authorized]
    if len(selected_owners) != min(budget, len(retained)):
        raise RuntimeError("full-norm owner admission failed")
    rows, payload_bytes, steps_total, examples_total = [], 0, 0, 0
    for owner in selected_owners:
        gradient, steps, seen = endpoint.client_gradient(
            model, data, owner, common, task["dataset"], device, float(schedule["recovery_learning_rate"]),
            int(schedule["batch_size"]), int(schedule["local_epochs"]), base_seed + 30_000_000 + owner,
            False, author_uce)
        decoded, payload = core.quantize_layerwise(gradient.to(device), model, int(schedule["message_bits"]))
        rows.append(decoded); payload_bytes += int(payload); steps_total += int(steps); examples_total += int(seen)
        del gradient
    projected = core.recovery_rows(torch.stack(rows), displacement.to(device))
    before = endpoint.parameter_vector(model)
    endpoint.set_parameter_vector(model, before - float(schedule["recovery_learning_rate"]) * projected.mean(0).to(before.device))
    state = common.cpu_state(model)
    receipt = {"phase": "Full_Norm_recovery", "round": 1, "selected_owner_ids": selected_owners,
               "authorized_owner_ids_after": sorted(authorized),
               "preferred_pre_budget_owner_ids": [int(owner) for owner in retained],
               "preferred_pre_budget_scores": "NOT_APPLICABLE_FIXED_FULL_RETAINED_ORDER",
               "preferred_set_semantics": "UNRESTRICTED_FULL_NORM_USES_ALL_RETAINED_WITHOUT_LOW_FIDELITY_SELECTOR",
               "blocked_new_owner_ids": [int(owner) for owner in retained if int(owner) not in selected_owners],
               "blocked_candidate_scores_or_marginal_gains": "NOT_APPLICABLE_NO_FULL_NORM_SELECTOR",
               "selected_fallback_owner_ids": [],
               "selected_high_fidelity_release_count": len(selected_owners), "low_fidelity_bytes": 0,
               "high_fidelity_bytes": payload_bytes, "total_bytes": payload_bytes,
               "unselected_high_fidelity_reads": 0, "budget_ineligible_high_fidelity_reads": 0,
               "new_owner_admissions_per_round": len(set(selected_owners) - before_authorized),
               "reused_owner_count_per_round": len(set(selected_owners) & before_authorized),
               "blocked_new_owner_candidates_per_round": max(0, len(retained) - len(selected_owners)),
               "budget_saturation_round": 1 if len(authorized) == budget else None,
               "optimizer_steps": steps_total, "examples_processed": examples_total}
    del model, origin_model, rows, projected
    torch.cuda.empty_cache()
    return state, [receipt], authorized


def _sgcr_recovery(torch, common, core, current_state, data, task, retained, device, trajectory_seed,
                   authorized, budget, k, rounds_count, schedule):
    rounds = []
    parameter_bytes, buffer_bytes = state_byte_metadata(current_state)
    optimizer_steps = examples = 0
    for round_index in range(int(rounds_count)):
        started = time.perf_counter()
        sketches, counts, local_states = [], [], []
        config = _config(core, schedule)
        seeds = core.effective_sketch_seeds(config, int(trajectory_seed) + round_index * 1009)
        for owner in retained:
            owner_seed = int(trajectory_seed) + round_index * 1009 + int(owner)
            local = common.train_one(current_state, data, owner, task["dataset"],
                                     int(current_state["fc.weight"].shape[0]), device,
                                     float(schedule["recovery_learning_rate"]), int(schedule["batch_size"]), owner_seed)
            update = common.parameter_vector(local) - common.parameter_vector(current_state)
            sketch, _ = core.quantized_sketch_messages(update.cpu(), config, seeds)
            sketches.append(sketch.float()); counts.append(len(data.split.clients[owner].train))
            local_states.append(local)
            optimizer_steps += int(math.ceil(counts[-1] / int(schedule["batch_size"])))
            examples += counts[-1]
            del update
        sketch_tensor = torch.stack(sketches)
        count_tensor = torch.tensor(counts, dtype=sketch_tensor.dtype)
        target_sketch = (sketch_tensor * (count_tensor / count_tensor.sum())[:, None, None]).sum(0)
        raw, trace = core.select_from_sketch_messages_with_audit(target_sketch, sketch_tensor.permute(1, 0, 2), int(k))
        _, prebudget_residual, prebudget_condition = solve_weights(torch, sketch_tensor, target_sketch, raw)
        target_sketch_l2 = float(torch.linalg.vector_norm(target_sketch.reshape(-1).to(torch.float64)).item())
        selected, admission = budgeted_selection(raw, retained, authorized, budget, k)
        selected_ids = [int(retained[index]) for index in selected]
        preferred_owners = [int(retained[index]) for index in raw]
        score_by_index = {int(index): float(row["chosen_gain"]) for index, row in zip(raw, trace)}
        selected_local_states = [local_states[index] for index in selected]
        weights, residual, condition = solve_weights(torch, sketch_tensor, target_sketch, selected)
        next_state = selected_state(common, torch, current_state, selected_local_states, selected, weights, counts)
        low_bytes = len(retained) * len(seeds) * (config.sketch_buckets + 4)
        high_bytes = len(selected_ids) * (parameter_bytes + buffer_bytes)
        rounds.append({"phase": "SGCR_recovery", "round": round_index + 1,
                       "selected_owner_ids": selected_ids, "authorized_owner_ids_after": sorted(authorized),
                       "preferred_pre_budget_owner_ids": preferred_owners,
                       "preferred_pre_budget_scores": [score_by_index[index] for index in raw],
                       "blocked_new_owner_ids": [int(retained[index]) for index in admission["blocked_candidate_indices"]],
                       "blocked_preferred_owner_ids": [int(retained[index]) for index in admission["blocked_preferred_indices"]],
                       "blocked_candidate_scores_or_marginal_gains": [score_by_index[index] for index in admission["blocked_preferred_indices"]],
                       "selected_fallback_owner_ids": [int(retained[index]) for index in admission["selected_fallback_indices"]],
                       "selected_high_fidelity_release_count": len(selected_ids),
                       "low_fidelity_bytes": low_bytes, "high_fidelity_bytes": high_bytes,
                       "total_bytes": low_bytes + high_bytes, "unselected_high_fidelity_reads": 0,
                       "budget_ineligible_high_fidelity_reads": 0,
                       "new_owner_admissions_per_round": admission["new_owner_admissions"],
                       "reused_owner_count_per_round": admission["reused_owner_count"],
                       "blocked_new_owner_candidates_per_round": admission["blocked_new_owner_candidates"],
                       "budget_saturation_round": round_index + 1 if len(authorized) == budget else None,
                       "weights": [float(value) for value in weights.tolist()],
                       "negative_weight_count": int((weights < 0).sum().item()),
                       "sketch_lstsq_residual_l2": residual, "condition_number": condition,
                       "prebudget_sketch_lstsq_residual_l2": prebudget_residual,
                       "prebudget_condition_number": prebudget_condition,
                       "target_sketch_l2": target_sketch_l2,
                       "sketch_reconstruction_error_prebudget": prebudget_residual / (target_sketch_l2 + 1e-12),
                       "sketch_reconstruction_error_executed": residual / (target_sketch_l2 + 1e-12),
                       "budget_reconstruction_penalty": (residual - prebudget_residual) / (target_sketch_l2 + 1e-12),
                       "selector_trace": trace, "effective_sketch_seeds": [int(value) for value in seeds],
                       "round_wall_seconds": time.perf_counter() - started})
        current_state = next_state
        del sketches, sketch_tensor, selected_local_states, local_states, target_sketch
        torch.cuda.empty_cache()
    return current_state, rounds, authorized, {"optimizer_steps": optimizer_steps, "examples": examples}


def _authoritative_noop_prefix(torch, common, core, endpoint, origin_state, data, task, retained,
                               device, base_seed, schedule, author_uce, origin_model_version):
    """Use the frozen Stage-B operator for the B19/no-op removal + Full-Norm prefix."""
    config = _config(core, schedule)
    model, legacy = endpoint.run_method(
        "RCS-OSD-fixed-k14-v25-fullnorm-v1", "sketch", origin_state, data,
        int(task["target_owner_id"]), retained, common, core, config, task["dataset"],
        int(origin_state["fc.weight"].shape[0]), device, int(base_seed), str(origin_model_version),
        "%s-gcr-stage-b-v0" % task["task_id"], author_uce)
    state = common.cpu_state(model)
    removal = []
    authorized: set[int] = set()
    for row in legacy.get("round_receipts", []):
        selected = [int(owner) for owner in row["selected_owners"]]
        prior = set(authorized)
        authorized.update(selected)
        low = int(row.get("selector_payload_bytes", 0))
        high = (len(selected) + 1) * (int(endpoint.parameter_vector(model).numel()) + 4 * len(list(model.parameters())))
        removal.append({"phase": "RCS_removal", "round": int(row["round"]) + 1,
                        "selected_owner_ids": selected, "authorized_owner_ids_after": sorted(authorized),
                        "selected_high_fidelity_release_count": len(selected),
                        "low_fidelity_bytes": low, "high_fidelity_bytes": high, "total_bytes": low + high,
                        "unselected_high_fidelity_reads": 0, "budget_ineligible_high_fidelity_reads": 0,
                        "new_owner_admissions_per_round": len(set(selected) - prior),
                        "reused_owner_count_per_round": len(set(selected) & prior),
                        "blocked_new_owner_candidates_per_round": 0, "budget_saturation_round": None,
                        "selector_trace": row.get("selector_numerical_audit", []),
                        "effective_sketch_seeds": [int(seed) for seed in row.get("effective_sketch_seeds", [])]})
    if len(removal) != int(config.unlearning_rounds):
        raise RuntimeError("authoritative no-op removal receipt is incomplete: %s" % task["task_id"])
    prior = set(authorized)
    authorized.update(int(owner) for owner in retained)
    fullnorm_bytes = int(legacy["recovery_communication_bytes"])
    fullnorm = [{"phase": "Full_Norm_recovery", "round": 1,
                 "selected_owner_ids": [int(owner) for owner in retained],
                 "authorized_owner_ids_after": sorted(authorized),
                 "selected_high_fidelity_release_count": len(retained), "low_fidelity_bytes": 0,
                 "high_fidelity_bytes": fullnorm_bytes, "total_bytes": fullnorm_bytes,
                 "unselected_high_fidelity_reads": 0, "budget_ineligible_high_fidelity_reads": 0,
                 "new_owner_admissions_per_round": len(authorized - prior),
                 "reused_owner_count_per_round": len(prior), "blocked_new_owner_candidates_per_round": 0,
                 "budget_saturation_round": 1}]
    if sum(int(row["low_fidelity_bytes"]) + int(row["high_fidelity_bytes"]) for row in removal) != int(legacy["request_communication_bytes"]):
        raise RuntimeError("authoritative no-op removal communication mismatch")
    cost = {"total": int(legacy["communication_bytes"]),
            "high": int(legacy["communication_bytes"]) - sum(int(row["low_fidelity_bytes"]) for row in removal),
            "low": sum(int(row["low_fidelity_bytes"]) for row in removal),
            "optimizer_steps": int(legacy.get("local_optimizer_steps", 0)),
            "examples": int(legacy.get("examples_processed", 0))}
    del model
    torch.cuda.empty_cache()
    return state, removal, fullnorm, authorized, cost


def run_lifecycle(torch, common, core, endpoint, origin_state, data, task, device, method_row,
                  schedule, author_uce, origin_model_version, on_stage=None):
    started = time.perf_counter()
    retained = [int(value) for value in task["retained_owner_ids"]]
    k = int(method_row["k"])
    budget = len(retained) if method_row["owner_budget"] == "ALL_RETAINED_NOOP" else int(method_row["owner_budget"])
    base_seed = int(task["seed"]) + int(task["target_owner_id"]) * 10007 + 30000512
    if method_row["owner_budget"] == "ALL_RETAINED_NOOP":
        state, removal, fullnorm, authorized, removal_cost = _authoritative_noop_prefix(
            torch, common, core, endpoint, origin_state, data, task, retained, device, base_seed,
            schedule, author_uce, origin_model_version)
    else:
        state, removal, authorized, removal_cost = _removal_budgeted(
            torch, common, core, endpoint, origin_state, data, task, retained, device, base_seed,
            budget, k, schedule, author_uce, on_stage=on_stage)
        state, fullnorm, authorized = _fullnorm_budgeted(
            torch, common, core, endpoint, state, origin_state, data, task, retained, device,
            base_seed, authorized, budget, schedule, author_uce)
        if on_stage is not None:
            on_stage("FullNorm", common.clone_state(state))
    state, recovery, authorized, recovery_compute = _sgcr_recovery(
        torch, common, core, state, data, task, retained, device, base_seed + 1000003,
        authorized, budget, k, int(schedule["sgcr_recovery_rounds"]), schedule)
    all_rounds = removal + fullnorm + recovery
    low_bytes = sum(int(row.get("low_fidelity_bytes", 0)) for row in all_rounds)
    high_bytes = sum(int(row.get("high_fidelity_bytes", 0)) for row in all_rounds)
    release_events = sum(int(row["selected_high_fidelity_release_count"]) for row in all_rounds)
    unique = sorted(authorized)
    receipt = {"method_id": method_row["method_id"], "operator": "GALE_FU_LIFECYCLE",
               "k": k, "owner_budget": budget, "owner_budget_noop": budget == len(retained),
               "phase_receipts": all_rounds, "removal_rounds": removal,
               "fullnorm_recovery_rounds": fullnorm, "sgcr_recovery_rounds": recovery,
               "whole_request_low_fidelity_bytes": low_bytes,
               "whole_request_high_fidelity_bytes": high_bytes,
               "whole_request_total_bytes": low_bytes + high_bytes,
               "removal_low_fidelity_bytes": sum(int(row.get("low_fidelity_bytes", 0)) for row in removal),
               "removal_high_fidelity_bytes": sum(int(row.get("high_fidelity_bytes", 0)) for row in removal),
               "recovery_low_fidelity_bytes": sum(int(row.get("low_fidelity_bytes", 0)) for row in fullnorm + recovery),
               "recovery_high_fidelity_bytes": sum(int(row.get("high_fidelity_bytes", 0)) for row in fullnorm + recovery),
               "high_fidelity_release_event_count": release_events,
               "whole_request_unique_high_fidelity_owner_ids": unique,
               "whole_request_unique_high_fidelity_owner_count": len(unique),
               "owner_exposure_ratio": len(unique) / len(retained),
               "unselected_high_fidelity_reads": sum(int(row["unselected_high_fidelity_reads"]) for row in all_rounds),
               "budget_ineligible_high_fidelity_reads": sum(int(row["budget_ineligible_high_fidelity_reads"]) for row in all_rounds),
               "reference_reads": 0, "candidate_outcome_reads": 0, "bn_buffer_policy": BN_POLICY,
               "communication_accounting_regime": communication_accounting_regime(method_row["method_id"]),
               "local_optimizer_steps": removal_cost["optimizer_steps"] +
                   sum(int(row.get("optimizer_steps", 0)) for row in fullnorm) + recovery_compute["optimizer_steps"],
               "examples_processed": removal_cost["examples"] +
                   sum(int(row.get("examples_processed", 0)) for row in fullnorm) + recovery_compute["examples"],
               "wall_clock_seconds": time.perf_counter() - started}
    if len(unique) > budget or receipt["unselected_high_fidelity_reads"] or receipt["budget_ineligible_high_fidelity_reads"]:
        raise RuntimeError("lifecycle authorization invariant failed")
    return state, receipt
