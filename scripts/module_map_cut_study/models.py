"""Small triplet classifiers with preprocessing fitted on training events only."""

import copy

import numpy as np
import torch
from torch import nn


class Preprocessor:
    def __init__(self, centre, scale, categories):
        self.centre, self.scale, self.categories = centre, scale, categories

    @classmethod
    def fit(cls, physics, context):
        low, centre, high = np.nanquantile(physics, [0.25, 0.5, 0.75], axis=0)
        centre = np.nan_to_num(centre)
        scale = np.nan_to_num(high - low, nan=1.0)
        scale[scale < 1e-12] = 1.0
        return cls(centre, scale, [np.unique(c) for c in context.T])

    def transform(self, existing, physics, context, variant):
        width = sum(len(categories) + 1 for categories in self.categories)
        width += 0 if variant == "geometry" else existing.shape[1]
        width += 2 * physics.shape[1] if variant == "augmented" else 0
        output = np.zeros((len(context), width), dtype=np.float32)
        rows = np.arange(len(context))
        offset = 0
        for column, categories in zip(context.T, self.categories):
            indices = np.searchsorted(categories, column)
            matched = categories[np.minimum(indices, len(categories) - 1)] == column
            indices = np.where(matched, indices, len(categories))
            output[rows, offset + indices] = 1
            offset += len(categories) + 1
        if variant != "geometry":
            output[:, offset : offset + existing.shape[1]] = existing
            offset += existing.shape[1]
        if variant == "augmented":
            output[:, offset : offset + physics.shape[1]] = np.clip(
                np.nan_to_num((physics - self.centre) / self.scale), -20, 20
            )
            output[:, offset + physics.shape[1] :] = ~np.isfinite(physics)
        return output

    def state(self):
        return dict(centre=self.centre, scale=self.scale, categories=self.categories)


def network(n_inputs, variant, hidden_sizes=(32, 32)):
    if variant == "linear":
        return nn.Sequential(nn.Linear(n_inputs, 1))
    layers = []
    for width in hidden_sizes:
        if width < 1:
            raise ValueError("hidden widths must be positive")
        layers.extend([nn.Linear(n_inputs, width), nn.ReLU()])
        n_inputs = width
    return nn.Sequential(*layers, nn.Linear(n_inputs, 1))


def fit_classifier(
    train,
    validation,
    variant,
    seed,
    device,
    epochs=30,
    patience=5,
    hidden_sizes=(32, 32),
):
    """Use inverse-sampling weights and equal total weight for each loss class."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prep = Preprocessor.fit(train["physics"], train["context"])

    def prepare(data):
        selected = data["label"] != 2
        x = prep.transform(
            data["existing"][selected],
            data["physics"][selected],
            data["context"][selected],
            variant,
        )
        y = data["label"][selected].astype(np.float32)
        w = 1 / data["probability"][selected].astype(np.float64)
        for value in (0, 1):
            part = y == value
            if not part.any():
                raise ValueError("both target-true and fake examples required")
            w[part] *= len(y) / (2 * w[part].sum())
        return x, y, w.astype(np.float32)

    x, y, weights = prepare(train)
    vx, vy, vw = prepare(validation)
    model = network(x.shape[1], variant, hidden_sizes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_loss, stale, history = None, float("inf"), 0, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(order), 4096):
            idx = order[start : start + 4096]
            bx = torch.as_tensor(x[idx], device=device)
            by = torch.as_tensor(y[idx], device=device)
            bw = torch.as_tensor(weights[idx], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    model(bx).flatten(), by, reduction="none"
                )
                * bw
            ).mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(vx), 4096):
                sl = slice(start, start + 4096)
                logits = model(torch.as_tensor(vx[sl], device=device)).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.as_tensor(vy[sl], device=device), reduction="none"
                )
                val_loss += (loss * torch.as_tensor(vw[sl], device=device)).sum().item()
        val_loss /= len(vx)
        history.append(
            dict(epoch=epoch, train_loss=total / len(x), validation_loss=val_loss)
        )
        print(dict(variant=variant, seed=seed, **history[-1]), flush=True)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
            if stale >= patience:
                break
    return dict(
        state_dict=best,
        preprocessing=prep.state(),
        n_inputs=x.shape[1],
        variant=variant,
        seed=seed,
        hidden_sizes=list(hidden_sizes),
        history=history,
    )


class Classifier:
    def __init__(self, checkpoint, device="cpu"):
        self.device = device
        self.variant = checkpoint["variant"]
        self.prep = Preprocessor(**checkpoint["preprocessing"])
        self.model = network(
            checkpoint["n_inputs"],
            self.variant,
            checkpoint.get("hidden_sizes", (32, 32)),
        ).to(device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def score(self, data):
        x = self.prep.transform(
            data["existing"], data["physics"], data["context"], self.variant
        )
        output = []
        with torch.no_grad():
            for start in range(0, len(x), 65536):
                output.append(
                    self.model(
                        torch.as_tensor(x[start : start + 65536], device=self.device)
                    )
                    .flatten()
                    .cpu()
                    .numpy()
                )
        return np.concatenate(output) if output else np.empty(0)
