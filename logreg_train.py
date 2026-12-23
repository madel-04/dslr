#!/usr/bin/env python3
"""Train four one-vs-rest logistic regressions and save weights plus preprocessing."""
import argparse
import csv

from dslr_data import read_table
from dslr_model import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('-o', '--output', default='weights.json')
    parser.add_argument('--feature', action='append', dest='features', help='Course to use (repeatable)')
    parser.add_argument('--steps', type=int, default=2400)
    parser.add_argument('--learning-rate', type=float, default=.3)
    parser.add_argument('--l2', type=float, default=.0001)
    args = parser.parse_args()
    try:
        model, initial, final = fit(read_table(args.dataset), args.features, steps=args.steps,
                                    learning_rate=args.learning_rate, l2=args.l2)
        model.save(args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f'Features ({len(model.features)}): {", ".join(model.features)}')
    print(f'Loss: {initial:.6f} -> {final:.6f}; saved {args.output}')


if __name__ == '__main__':
    main()
