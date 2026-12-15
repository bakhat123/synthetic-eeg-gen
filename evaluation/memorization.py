import torch


def nearest(x, train, indices):
    a = torch.tensor(x, device="cuda", dtype=torch.float).flatten(1)
    best = torch.full((len(x),), float("inf"), device="cuda")
    for i in range(0, len(indices), 1024):
        b = torch.tensor(train[indices[i : i + 1024]], device="cuda").flatten(1)
        best = torch.minimum(best, torch.cdist(a, b).min(1).values)
    return best.cpu().numpy() / a.shape[1] ** 0.5
