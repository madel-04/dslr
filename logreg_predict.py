#!/usr/bin/env python3
"""Generate the evaluator's Index,Hogwarts House prediction CSV."""
import argparse
import csv

from dslr_data import HOUSE, INDEX, read_table
from dslr_model import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('weights')
    parser.add_argument('-o', '--output', default='houses.csv')
    args = parser.parse_args()
    try:
        table = read_table(args.dataset)
        if INDEX in table.columns:
            indices = [row[INDEX] for row in table.rows]
            if any(not value for value in indices) or len(set(indices)) != len(indices):
                raise ValueError('Index values must be nonempty and unique')
        else:
            indices = range(len(table.rows))
        predictions = Model.load(args.weights).predict(table)
        with open(args.output, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow((INDEX, HOUSE))
            writer.writerows(zip(indices, predictions))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f'Saved {len(predictions)} predictions to {args.output}')


if __name__ == '__main__':
    main()
