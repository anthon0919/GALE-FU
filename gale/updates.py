"""Local gradients and parameter updates."""

from __future__ import annotations
import copy
import gc


def parameter_vector(model):
    import torch
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


def set_parameter_vector(model, vector):
    import torch
    with torch.no_grad():
        offset = 0
        for parameter in model.parameters():
            stop = offset + parameter.numel()
            parameter.copy_(vector[offset:stop].reshape_as(parameter))
            offset = stop
        if offset != vector.numel():
            raise ValueError("parameter vector length mismatch")


def client_gradient(model, data, client, common, dataset, device, lr, batch_size, epochs, seed, unlearning, author_uce):
    import torch
    import torch.nn.functional as F
    from . import batches as p1
    local = copy.deepcopy(model).to(device)
    start = parameter_vector(local)
    optimizer = torch.optim.SGD(local.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
    steps = examples = 0
    local.train()
    for epoch in range(epochs):
        loader = p1.loader(data, data.split.clients[int(client)].train, batch_size, True, seed + epoch * 1_000_003)
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = local(common.normalize(images, dataset))
            loss = author_uce(logits, labels) if unlearning else F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            steps += 1
            examples += len(labels)
    gradient = (start - parameter_vector(local)) / lr
    del local
    return gradient.detach().cpu(), steps, examples


def record_contract_recovery(contracts, owner):
    """Record recovery only for strategies that instantiate a disclosure contract."""
    for contract in contracts:
        if contract is not None:
            contract.add_recovery(owner)


def complete_contract_receipts(contracts):
    return [contract.complete() for contract in contracts if contract is not None]


def run_method(name, strategy, origin_state, data, target, retained, common, core, config, dataset, classes, device, seed, model_version, nonce, author_uce):
    import torch
    model = common.load_model(origin_state, classes, device)
    initial = parameter_vector(model).clone()
    optimizer_steps = examples = 0
    request_communication = recovery_communication = 0
    rounds = []
    contracts = []
    for round_index in range(config.unlearning_rounds):
        target_gradient, steps, seen = client_gradient(model, data, target, common, dataset, device, config.unlearning_lr, config.batch_size, config.local_epochs, seed + 10_000_000 + round_index * 100_003 + target, True, author_uce)
        optimizer_steps += steps
        examples += seen
        retained_cache = {}
        for owner in retained:
            gradient, steps, seen = client_gradient(model, data, owner, common, dataset, device, config.unlearning_lr, config.batch_size, config.local_epochs, seed + 20_000_000 + round_index * 100_003 + owner, False, author_uce)
            retained_cache[owner] = gradient
            optimizer_steps += steps
            examples += seen
        contract = None
        target_q = None
        if strategy == "sketch":
            selector_layout_seed = seed * 10_000_019 + round_index * 100_003 + target
            round_sketch_seeds = core.effective_sketch_seeds(config, selector_layout_seed)
            contract = core.DisclosureContract(
                model_version,
                target,
                retained,
                "%s-u%d" % (nonce, round_index),
                config.subset_size,
                round_sketch_seeds,
            )
            target_q, target_payload = core.quantize_layerwise(
                target_gradient.to(device), model, config.message_bits
            )
            request_communication += target_payload
            contract.add_target_signal(target, model_version)
            target_messages, selector_payload = core.quantized_sketch_messages(
                target_gradient.to(device), config, round_sketch_seeds
            )
            for sketch_seed in round_sketch_seeds:
                contract.add_target_sketch(target, model_version, sketch_seed)
            retained_messages = []
            for owner in retained:
                messages, payload = core.quantized_sketch_messages(
                    retained_cache[owner].to(device), config, round_sketch_seeds
                )
                retained_messages.append(messages)
                selector_payload += payload
                contract.add_sketch(owner, model_version)
            retained_messages = torch.stack(retained_messages).permute(1, 0, 2).contiguous()
            selected_indices, selector_audit = core.select_from_sketch_messages_with_audit(
                target_messages,
                retained_messages,
                config.subset_size,
            )
            coverage_diagnostics = core.sketch_coverage_diagnostics(
                target_messages,
                retained_messages,
                selected_indices,
            )
            del target_messages, retained_messages
        elif strategy == "norm":
            selector_audit = []
            coverage_diagnostics = None
            retained_tensor = torch.stack([retained_cache[owner] for owner in retained])
            selected_indices, selector_payload = core.select_by_norm(retained_tensor, config.subset_size)
            del retained_tensor
        elif strategy == "all":
            selector_audit = []
            coverage_diagnostics = None
            selected_indices, selector_payload = list(range(len(retained))), 0
        else:
            raise ValueError("unknown strategy")
        selected_owners = [retained[index] for index in selected_indices]
        if contract is not None:
            contract.seal_selection(selected_owners)
        if target_q is None:
            target_q, target_payload = core.quantize_layerwise(
                target_gradient.to(device), model, config.message_bits
            )
            request_communication += target_payload
        request_communication += selector_payload
        selected_rows = []
        for index, owner in zip(selected_indices, selected_owners):
            decoded, payload = core.quantize_layerwise(
                retained_cache[owner].to(device), model, config.message_bits
            )
            request_communication += payload
            selected_rows.append(decoded)
            if contract is not None:
                contract.add_full_gradient(owner)
        if contract is not None:
            contract.close_unlearning()
        direction = core.orthogonal_direction(target_q, torch.stack(selected_rows))
        before = parameter_vector(model)
        set_parameter_vector(model, before - config.unlearning_lr * direction.to(before.device))
        rounds.append({
            "round": round_index,
            "selected_owners": selected_owners,
            "target_gradient_norm": float(target_q.norm()),
            "direction_norm": float(direction.norm()),
            "selector_payload_bytes": int(selector_payload),
            "effective_sketch_seeds": list(round_sketch_seeds) if strategy == "sketch" else [],
            "selector_numerical_audit": selector_audit,
            "sketch_coverage_diagnostics": coverage_diagnostics,
        })
        contracts.append(contract)
        del retained_cache, selected_rows, target_gradient, target_q, direction
        gc.collect()
        torch.cuda.empty_cache()
    for recovery_index in range(config.recovery_rounds):
        displacement = (parameter_vector(model) - initial).detach().cpu()
        rows = []
        for owner in retained:
            gradient, steps, seen = client_gradient(model, data, owner, common, dataset, device, max(config.recovery_lr, 1e-12), config.batch_size, config.local_epochs, seed + 30_000_000 + recovery_index * 100_003 + owner, False, author_uce)
            optimizer_steps += steps
            examples += seen
            decoded, payload = core.quantize_layerwise(gradient.to(device), model, config.message_bits)
            recovery_communication += payload
            rows.append(decoded)
            record_contract_recovery(contracts, owner)
        projected = core.recovery_rows(torch.stack(rows), displacement.to(device))
        direction = projected.mean(dim=0)
        before = parameter_vector(model)
        set_parameter_vector(model, before - config.recovery_lr * direction.to(before.device))
        del rows, projected, direction, displacement
    contract_receipts = complete_contract_receipts(contracts)
    communication = request_communication + recovery_communication
    expected = core.expected_payload_bytes(initial.numel(), len(list(model.parameters())), len(retained), strategy, config)
    if communication != expected:
        raise RuntimeError("communication accounting mismatch for %s: %s != %s" % (name, communication, expected))
    receipt = {
        "method": name,
        "identity": "FROZEN_CANDIDATE" if strategy == "sketch" else "DEFINING_CONTROL",
        "strategy": strategy,
        "local_optimizer_steps": optimizer_steps,
        "examples_processed": examples,
        "communication_bytes": communication,
        "request_communication_bytes": request_communication,
        "recovery_communication_bytes": recovery_communication,
        "expected_communication_bytes": expected,
        "unlearning_rounds": config.unlearning_rounds,
        "recovery_rounds": config.recovery_rounds,
        "unlearning_operator": "target-UCE OSD with target-norm restoration",
        "recovery_operator": "retained-gradient projection off deletion displacement with full norm restoration",
        "recovery_norm_restoration": True,
        "round_receipts": rounds,
        "contract_receipts": contract_receipts,
        "target_raw_export": 0,
        "reference_reads": 0,
        "authorization_violations": 0,
    }
    return model, receipt
