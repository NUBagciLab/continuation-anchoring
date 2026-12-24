"""Ridge classifiers on hidden states: grouped cross-validation, AUROC, and family resampling. Runs in torch on any device."""
from __future__ import annotations

from .files import hash_order


def family_folds(family_ids, folds: int, seed: int) -> dict[str, int]:
    """Hash order, dealt round-robin: every condition and every model puts a family in the same fold."""
    return {fid: index % folds for index, fid in enumerate(hash_order(set(family_ids), seed))}


def weighted_auroc(torch, scores, labels, weights):
    """AUROC of `scores` for boolean `labels` under each row of `weights` ([B, n]); ties count half. Returns [B]."""
    order = torch.argsort(scores)
    s, y = scores[order], labels[order].to(weights.dtype)
    w = weights[:, order]
    _, group = torch.unique_consecutive(s, return_inverse=True)
    positive, negative = w * y, w * (1 - y)
    per_group = torch.zeros(w.shape[0], int(group.max()) + 1, dtype=w.dtype, device=w.device).index_add_(1, group, negative)
    below = torch.cumsum(per_group, 1) - per_group
    credit = (positive * (below[:, group] + 0.5 * per_group[:, group])).sum(1)
    total = positive.sum(1) * negative.sum(1)
    return torch.where(total > 0, credit / total.clamp_min(1e-300), torch.full_like(total, float("nan")))


def auroc(torch, scores, labels) -> float:
    return float(weighted_auroc(torch, scores, labels, torch.ones(1, len(scores), dtype=torch.float64, device=scores.device))[0])


def family_draws(torch, family_index, families: int, samples: int, seed: int):
    """[samples, n] item weights from resampling whole families with replacement."""
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(families, (samples, families), generator=generator)
    counts = torch.zeros(samples, families, dtype=torch.float64).scatter_add_(1, picks, torch.ones(samples, families, dtype=torch.float64))
    return counts.to(family_index.device)[:, family_index]


def ridge_path(torch, Z, Y, grid):
    """Dual ridge on standardized Z ([n, d]) for centered targets Y ([n, m]); one weight matrix per grid value, [G, d, m]."""
    K = Z @ Z.T
    eigen, vectors = torch.linalg.eigh(K)
    eigen = eigen.clamp_min(0)
    projected = vectors.T @ Y
    scale = eigen.sum() / Z.shape[0]
    weights = []
    for g in grid:
        alpha = vectors @ (projected / (eigen + g * scale)[:, None])
        weights.append(Z.T @ alpha)
    return torch.stack(weights)


def fit(torch, X, Y, rows, grid):
    """Standardization and one ridge weight matrix per penalty, fitted on `rows`."""
    mean, scale = X[rows].mean(0), X[rows].std(0).clamp_min(1e-6)
    Z = (X[rows] - mean) / scale
    offset = Y[rows].mean(0)
    return mean, scale, offset, ridge_path(torch, Z, Y[rows] - offset, grid)


def predict(X, rows, mean, scale, offset, weights):
    return ((X[rows] - mean) / scale) @ weights + offset


def condition_layer(torch, X, Y, folds, grid, n_folds: int) -> dict:
    """Grouped cross-validation for one condition at one layer and position.

    Outer folds give out-of-fold scores; the ridge strength is chosen per label inside each outer
    training set by leaving one of its folds out at a time.
    """
    n, m = Y.shape
    oof = torch.zeros(n, m, dtype=X.dtype, device=X.device)
    models, chosen = [], []
    for k in range(n_folds):
        train, test = folds != k, folds == k
        if not test.any():
            continue
        score = torch.zeros(len(grid), m, dtype=torch.float64)
        for j in range(n_folds):
            inner, held = train & (folds != j), train & (folds == j)
            if j == k or not held.any():
                continue
            mean, scale, offset, path = fit(torch, X, Y, inner, grid)
            predicted = torch.einsum("nd,gdm->gnm", (X[held] - mean) / scale, path) + offset
            for g in range(len(grid)):
                for label in range(m):
                    score[g, label] += auroc(torch, predicted[g, :, label], Y[held, label] > 0.5)
        # Ties go to the stronger penalty.
        best = [len(grid) - 1 - int(torch.argmax(score.flip(0)[:, label])) for label in range(m)]
        mean, scale, offset, path = fit(torch, X, Y, train, grid)
        weights = torch.stack([path[best[label], :, label] for label in range(m)], 1)
        oof[test] = predict(X, test, mean, scale, offset, weights)
        models.append({"fold": k, "mean": mean, "scale": scale, "offset": offset[0], "weight": weights[:, 0]})
        chosen.append(best)
    return {"oof": oof, "models": models, "chosen": chosen}


def direction(torch, X, Y, grid, index: int) -> dict:
    """The first label's classifier fitted on every item, also in raw hidden-state units."""
    rows = torch.ones(X.shape[0], dtype=torch.bool, device=X.device)
    mean, scale, offset, path = fit(torch, X, Y[:, :1], rows, grid)
    weight = path[index, :, 0]
    return {"weight_standardized": weight, "mean": mean, "scale": scale, "offset": offset[0], "weight_raw": weight / scale}
