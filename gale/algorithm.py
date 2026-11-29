"""Selective removal and one round of counterfactual recovery."""

import json
import sys
from pathlib import Path

from .correction import correct_blocks


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def generate(torch, engine, common, core, endpoint, origin, data, task, device, origin_hash):
    from .loss import UnLearningCELoss

    schedule = json.loads(Path(__file__).with_name("schedule.json").read_text())
    method = {"method_id": "M7", "k": 14, "owner_budget": 14}
    states = {}

    def save_stage(name, state):
        states[name] = state
        print(f"{name} complete", file=sys.stderr, flush=True)

    raw, receipt = engine.run_lifecycle(
        torch, common, core, endpoint, origin, data, task, device,
        method, schedule, UnLearningCELoss(), origin_hash, on_stage=save_stage,
    )

    phases = [stage["phase"] for stage in receipt["phase_receipts"]]
    require(phases == ["RCS_removal", "RCS_removal", "Full_Norm_recovery", "SGCR_recovery"],
            "Unexpected removal or recovery schedule")
    require(receipt["reference_reads"] == 0, "Retraining reference accessed during unlearning")
    require(receipt["whole_request_unique_high_fidelity_owner_count"] == method["owner_budget"],
            "Unexpected number of full-update providers")
    require(list(states) == ["Removal1", "Removal2", "FullNorm"], "Missing stage output")

    save_stage("SCR1", raw)
    states["GALE"] = correct_blocks(torch, raw, states["FullNorm"], origin)
    print("LayerCone complete", file=sys.stderr, flush=True)
    return states, receipt
