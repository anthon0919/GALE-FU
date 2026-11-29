"""CIFAR evaluation."""


def retained_guard_metrics(common, state, data, task, device):
    guard = [
        int(index)
        for owner in task["retained_owner_ids"]
        for index in data.split.clients[owner].guard
    ]
    classes = int(state["fc.weight"].shape[0])
    return common.attack_metrics(
        state, data, guard, task["dataset"], classes, device, task["attack"]["target_label"]
    )


def deterministic_torch(torch, device):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(device)


def probability_l1(torch, common, state, reference, data, indices, task, device):
    model = common.load_model(state, int(state["fc.weight"].shape[0]), device).eval()
    ref = common.load_model(reference, int(reference["fc.weight"].shape[0]), device).eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(indices), 256):
            part = indices[start:start + 256]
            images = torch.from_numpy(data.images[part].copy()).float().div_(255).to(device)
            total += float((model(common.normalize(images, task["dataset"])).softmax(1) -
                            ref(common.normalize(images, task["dataset"])).softmax(1)).abs().sum())
    del model, ref
    return total / len(indices)


def loss_scores(torch, common, state, data, indices, task, device):
    import numpy as np
    model = common.load_model(state, int(state["fc.weight"].shape[0]), device).eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(indices), 256):
            part = indices[start:start + 256]
            images = torch.from_numpy(data.images[part].copy()).float().div_(255).to(device)
            labels = torch.from_numpy(data.labels[part].copy()).long().to(device)
            values.extend((-torch.nn.functional.cross_entropy(
                model(common.normalize(images, task["dataset"])), labels, reduction="none")).cpu().numpy().tolist())
    del model
    return np.asarray(values, dtype="float64")
