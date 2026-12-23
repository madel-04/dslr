#!/usr/bin/env python3
"""Measure accuracy on a reproducible stratified holdout of a labeled CSV."""
import argparse
import csv
from random import Random

from dslr_data import HOUSES, Table, labels, read_table
from dslr_model import fit


def split(table, seed, fraction):
    if not 0 < fraction < 1:
        raise ValueError('Holdout fraction must be between zero and one')
    houses = labels(table, require_all=True)
    rng = Random(seed)
    train, test = [], []
    for house in HOUSES:
        group = [row for row, label in zip(table.rows, houses) if label == house]
        if len(group) < 2:
            raise ValueError(f'{house} needs at least two labeled rows')
        rng.shuffle(group)
        size = max(1, min(len(group) - 1, int(len(group) * fraction)))
        test.extend(group[:size])
        train.extend(group[size:])
    return Table(table.columns, train), Table(table.columns, test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fraction', type=float, default=.2)
    args = parser.parse_args()
    try:
        train, test = split(read_table(args.dataset), args.seed, args.fraction)
        model, _, _ = fit(train)
        expected = labels(test)
        predicted = model.predict(test)
        correct = sum(a == b for a, b in zip(expected, predicted))
        print(f'Accuracy: {correct / len(expected):.2%} ({correct}/{len(expected)}); '
              f'training rows: {len(train.rows)}; seed: {args.seed}')
        print('Rows = expected; columns = predicted')
        print(f'{"":>12} ' + ' '.join(f'{h:>11}' for h in HOUSES))
        for truth in HOUSES:
            counts = [sum(a == truth and b == guess for a, b in zip(expected, predicted)) for guess in HOUSES]
            print(f'{truth:>12} ' + ' '.join(f'{n:>11}' for n in counts))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
