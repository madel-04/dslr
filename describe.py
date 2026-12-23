#!/usr/bin/env python3
"""Print hand-calculated descriptive statistics for the numeric CSV columns."""
import argparse
import csv

from dslr_data import SUMMARY, numeric_columns, read_table, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', help='Path to a CSV file')
    args = parser.parse_args()
    try:
        columns = numeric_columns(read_table(args.dataset))
        if not columns:
            raise ValueError('No numeric columns found')
        stats = [summary(values) for values in columns.values()]
        widths = [max(13, len(name)) for name in columns]
        print(f'{"Statistic":<10}' + '  '.join(f'{name:>{w}}' for name, w in zip(columns, widths)))
        for i, label in enumerate(SUMMARY):
            cells = [f'{col[i]:>{w}.6f}' for col, w in zip(stats, widths)]
            print(f'{label:<10}' + '  '.join(cells))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
