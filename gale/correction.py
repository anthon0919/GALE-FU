"""Blockwise correction of the reconstructed SCR update."""

from collections import defaultdict


def project(u, d, half):
    squared_norm = d.dot(d)
    if squared_norm == 0:
        return u.clone()
    coefficient = u.dot(d) / squared_norm
    if half:
        coefficient = coefficient.clamp_min(0.0)
    return u - coefficient * d


def group(k, family):
    parts = k.split(".")
    if family == "fashion":
        return parts[0]
    if parts[0].startswith("layer"):
        return ".".join(parts[:2])
    return "fc" if parts[0] == "fc" else "stem"


def correct_blocks(torch, raw, full_norm, origin):
    blocks = defaultdict(list)
    for name in raw:
        if name.endswith((".weight", ".bias")):
            blocks[group(name, "cifar")].append(name)

    corrected = raw.copy()
    for names in blocks.values():
        # Both directions start at Full-Norm, as in Eq. (24a).
        update = torch.cat([(raw[k] - full_norm[k]).flatten().double() for k in names])
        toward_origin = torch.cat([(origin[k] - full_norm[k]).flatten().double() for k in names])
        delta = project(update, toward_origin, half=True) - update

        sizes = [raw[k].numel() for k in names]
        for name, part in zip(names, delta.split(sizes)):
            value = raw[name]
            corrected[name] = value + part.reshape_as(value).to(value.dtype)
    return corrected
