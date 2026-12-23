"""CSV parsing, descriptive statistics, and exploratory feature scores."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, sqrt
from pathlib import Path

HOUSE = 'Hogwarts House'
INDEX = 'Index'
HOUSES = ('Gryffindor', 'Hufflepuff', 'Ravenclaw', 'Slytherin')
METADATA = {INDEX, HOUSE, 'First Name', 'Last Name', 'Birthday', 'Best Hand'}
SUMMARY = ('Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max')
MISSING = {'', 'nan', 'na', 'n/a', 'null'}


@dataclass
class Table:
    columns: list[str]
    rows: list[dict[str, str]]


def read_table(path: str | Path) -> Table:
    with open(path, encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream, strict=True)
        columns = [key.strip() for key in next(rows, [])]
        if not columns or '' in columns or len(set(columns)) != len(columns):
            raise ValueError('CSV header is empty or contains blank or duplicate columns')
        data = []
        for row in rows:
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f'CSV line {rows.line_num}: expected {len(columns)} fields, got {len(row)}')
            data.append(dict(zip(columns, (value.strip() for value in row))))
        if not data:
            raise ValueError('CSV has no data rows')
    return Table(columns, data)


def number(value: str) -> float | None:
    if value.casefold() in MISSING:
        return None
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f'Non-finite numeric value: {value!r}')
    return parsed


def numeric_columns(table: Table, *, courses_only: bool = False) -> dict[str, list[float | None]]:
    result = {}
    for key in table.columns:
        if key in (METADATA if courses_only else METADATA - {INDEX}):
            continue
        try:
            values = [number(row[key]) for row in table.rows]
        except ValueError:
            continue
        if any(value is not None for value in values):
            result[key] = values
    return result


def labels(table: Table, *, require_all: bool = False) -> list[str]:
    houses = [row.get(HOUSE, '') for row in table.rows]
    if any(house not in HOUSES for house in houses):
        raise ValueError(f'This command requires a valid {HOUSE} on every row')
    if require_all and set(houses) != set(HOUSES):
        raise ValueError('The dataset must contain all four Hogwarts houses')
    return houses


def average(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


def quantile(ordered: list[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    lower = int(position)
    fraction = position - lower
    if fraction == 0:
        return ordered[lower]
    return ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])


def summary(values: list[float | None]) -> tuple:
    ordered = sorted(v for v in values if v is not None)
    n = len(ordered)
    if not n:
        return (0,) + (float('nan'),) * 7
    mean = average(ordered)
    squared = 0.0
    for value in ordered:
        squared += (value - mean) ** 2
    std = sqrt(squared / (n - 1)) if n > 1 else float('nan')
    return (n, mean, std, ordered[0], *(quantile(ordered, q) for q in (.25, .5, .75)), ordered[-1])


def pair_values(x, y):
    return [(a, b) for a, b in zip(x, y) if a is not None and b is not None]


def pearson(pairs) -> float:
    if len(pairs) < 3:
        return 0.0
    x, y = map(list, zip(*pairs))
    mx, my = average(x), average(y)
    cov = xx = yy = 0.0
    for a, b in pairs:
        dx, dy = a - mx, b - my
        cov += dx * dy
        xx += dx * dx
        yy += dy * dy
    return cov / sqrt(xx * yy) if xx and yy else 0.0


def most_correlated(columns):
    ranked = [(a, b, pearson(pair_values(columns[a], columns[b]))) for a, b in combinations(columns, 2)]
    if not ranked:
        raise ValueError('At least two numeric courses with observations are required')
    return sorted(ranked, key=lambda item: -abs(item[2]))[0]


def grouped(values, houses):
    groups = {house: [] for house in HOUSES}
    for value, house in zip(values, houses):
        if value is not None:
            groups[house].append(value)
    return groups


def histogram_edges(values, bins):
    observed = sorted(v for v in values if v is not None)
    low, high = observed[0], observed[-1]
    if low == high:
        low, high = low - .5, high + .5
    return [low + k * (high - low) / bins for k in range(bins)] + [high]


def histogram_probabilities(values, edges):
    counts = [0] * (len(edges) - 1)
    start, stop = edges[0], edges[-1]
    for value in values:
        index = int((value - start) / (stop - start) * len(counts))
        counts[index if index < len(counts) else -1] += 1
    return [count / len(values) for count in counts]


def homogeneity(columns, houses, bins=18):
    """Rank by mean pairwise total variation distance between normalized histograms."""
    results = []
    for key, values in columns.items():
        if len({v for v in values if v is not None}) < 2:
            continue
        groups = grouped(values, houses)
        if not all(groups.values()):
            continue
        edges = histogram_edges(values, bins)
        distributions = [histogram_probabilities(group, edges) for group in groups.values()]
        distance = average([sum(abs(x - y) for x, y in zip(a, b)) / 2
                            for a, b in combinations(distributions, 2)])
        results.append((key, distance))
    if not results:
        raise ValueError('No varying course has observations for every house')
    return sorted(results, key=lambda item: item[1])


def class_separation(values, houses):
    """Fraction of total variance explained by per-house mean differences (eta squared)."""
    observed = [v for v in values if v is not None]
    mean = average(observed)
    total = sum((v - mean) ** 2 for v in observed)
    if not total:
        return 0.0
    return sum(len(group) * (average(group) - mean) ** 2
               for group in grouped(values, houses).values() if group) / total


def select_features(columns, houses, threshold=.025):
    """Keep courses with separated house means, dropping near-linear duplicates."""
    ranking = sorted(columns, key=lambda key: -class_separation(columns[key], houses))
    selected = []
    for key in ranking:
        if class_separation(columns[key], houses) < threshold:
            continue
        if any(abs(pearson(pair_values(columns[key], columns[other]))) > .995 for other in selected):
            continue
        selected.append(key)
    return selected or [key for key in ranking if len({v for v in columns[key] if v is not None}) > 1]
