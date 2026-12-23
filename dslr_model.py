"""A scratch full-batch, one-vs-rest logistic regression using NumPy arithmetic."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from dslr_data import HOUSES, METADATA, average, labels, numeric_columns, number, pair_values, pearson, quantile, select_features


def sigmoid(z):
    # exp(-abs(z)) never overflows, including for large negative logits.
    scaled = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + scaled), scaled / (1 + scaled))


def design(table, features, medians, centers, scales, substitutes):
    missing = sorted(set(features) - set(table.columns))
    if missing:
        raise ValueError(f'Missing model features: {", ".join(missing)}')
    samples = []
    for i, row in enumerate(table.rows, 1):
        sample = [1.0]
        for name, median, center, scale, substitute in zip(features, medians, centers, scales, substitutes):
            try:
                value = number(row[name])
                if value is None and substitute is not None:
                    alternate, slope, intercept = substitute
                    backup = number(row.get(alternate, ''))
                    if backup is not None:
                        value = slope * backup + intercept
            except ValueError as error:
                raise ValueError(f'Data row {i}, feature {name!r}: {error}') from error
            sample.append(((median if value is None else value) - center) / scale)
        samples.append(sample)
    result = np.asarray(samples, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Normalization produced a non-finite value')
    return result


@dataclass
class Model:
    features: list[str]
    medians: list[float]
    centers: list[float]
    scales: list[float]
    substitutes: list[list | None]
    weights: list[list[float]]

    def predict(self, table):
        matrix = design(table, self.features, self.medians, self.centers, self.scales, self.substitutes)
        logits = matrix @ np.asarray(self.weights)
        # Sigmoid is strictly increasing, so rank the logits directly.
        return [HOUSES[i] for i in logits.argmax(axis=1)]

    def save(self, path):
        payload = {'version': 1, 'houses': list(HOUSES), **asdict(self)}
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or payload.get('version') != 1 or payload.get('houses') != list(HOUSES):
            raise ValueError('Unsupported weights version or house order')
        names = ('features', 'medians', 'centers', 'scales', 'substitutes', 'weights')
        if any(not isinstance(payload.get(key), list) for key in names):
            raise ValueError('Weights file is missing a required array')
        model = cls(*(payload[key] for key in names))
        if not model.features or any(not isinstance(key, str) or not key or key in METADATA for key in model.features):
            raise ValueError('Invalid model feature names')
        size = len(model.features)
        if len(set(model.features)) != size:
            raise ValueError('Model contains duplicate features')
        for vector in (model.medians, model.centers, model.scales):
            if len(vector) != size or not valid_vector(vector):
                raise ValueError('Invalid model preprocessing parameters')
        if any(value <= 0 for value in model.scales):
            raise ValueError('Invalid model feature scales')
        if len(model.substitutes) != size or any(
            sub is not None and (not isinstance(sub, list) or len(sub) != 3
                                 or not isinstance(sub[0], str) or not sub[0]
                                 or sub[0] in METADATA or not valid_vector(sub[1:]))
            for sub in model.substitutes
        ):
            raise ValueError('Invalid model substitutes')
        if len(model.weights) != size + 1 or any(
            not isinstance(row, list) or len(row) != len(HOUSES) or not valid_vector(row)
            for row in model.weights
        ):
            raise ValueError('Invalid weight matrix')
        return model


def valid_vector(vector):
    return all(type(value) in (int, float) and isfinite(value) for value in vector)


def binary_targets(houses):
    return np.asarray([[float(house == category) for category in HOUSES] for house in houses])


def loss_gradient(x, y, weights, l2):
    logits = x @ weights
    # log(1 + exp(z)) - yz, evaluated without large exponentials.
    loss = (np.logaddexp(0, logits) - y * logits).sum() / len(x)
    loss += l2 * (weights[1:] ** 2).sum() / 2
    gradient = x.T @ (sigmoid(logits) - y) / len(x)
    gradient[1:] += l2 * weights[1:]
    return float(loss), gradient


def linear_substitute(name, columns, features):
    # A dropped near-exact duplicate is still useful when the kept score is missing.
    for alternate in columns:
        if alternate in features:
            continue
        pairs = pair_values(columns[alternate], columns[name])
        if len(pairs) < 10 or abs(pearson(pairs)) < .99999:
            continue
        x, y = map(list, zip(*pairs))
        mx, my = average(x), average(y)
        slope = sum((a - mx) * (b - my) for a, b in pairs) / sum((a - mx) ** 2 for a in x)
        return [alternate, slope, my - slope * mx]
    return None


def fit(table, features=None, *, steps=2400, learning_rate=.3, l2=.0001):
    if steps < 1 or not isfinite(learning_rate) or learning_rate <= 0 or not isfinite(l2) or l2 < 0:
        raise ValueError('Use positive steps and learning rate, and nonnegative L2')
    houses = labels(table, require_all=True)
    columns = numeric_columns(table, courses_only=True)
    features = select_features(columns, houses) if features is None else list(features)
    if not features or len(set(features)) != len(features) or any(key not in columns for key in features):
        raise ValueError('Training needs distinct numeric course columns with observed values')
    medians, centers, scales = [], [], []
    for name in features:
        values = sorted(v for v in columns[name] if v is not None)
        center = average(values)
        scale = (sum((v - center) ** 2 for v in values) / len(values)) ** .5
        medians.append(quantile(values, .5))
        centers.append(center)
        scales.append(scale or 1.0)
    substitutes = [linear_substitute(key, columns, features) for key in features]
    x = design(table, features, medians, centers, scales, substitutes)
    y = binary_targets(houses)
    weights = np.zeros((x.shape[1], len(HOUSES)))
    first_loss, _ = loss_gradient(x, y, weights, l2)
    for _ in range(steps):
        # Four independent binary gradient steps in one matrix multiplication.
        residual = sigmoid(x @ weights) - y
        gradient = x.T @ residual / len(x)
        gradient[1:] += l2 * weights[1:]
        weights -= learning_rate * gradient
    last_loss, _ = loss_gradient(x, y, weights, l2)
    if not isfinite(last_loss) or last_loss > first_loss:
        raise ValueError('Training did not converge: try a lower learning rate')
    return Model(features, medians, centers, scales, substitutes, weights.tolist()), first_loss, last_loss
