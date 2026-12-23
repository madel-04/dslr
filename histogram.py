#!/usr/bin/env python3
"""Find the course with the most similar score distributions across houses."""
import csv

from dslr_data import homogeneity, labels, numeric_columns, read_table
from dslr_plot import draw_hist, finish, get_pyplot, plot_arguments


def main():
    parser = plot_arguments(__doc__, 'histogram.png')
    parser.add_argument('--bins', type=int, default=18)
    args = parser.parse_args()
    try:
        if args.bins < 2:
            raise ValueError('At least two bins are required')
        table = read_table(args.dataset)
        houses = labels(table, require_all=True)
        columns = numeric_columns(table, courses_only=True)
        course, distance = homogeneity(columns, houses, args.bins)[0]
        print(f'Most homogeneous: {course} (mean histogram distance: {distance:.3f})')
        plt = get_pyplot(args.show)
        fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
        draw_hist(ax, columns[course], houses, bins=args.bins)
        ax.set(title=f'Most homogeneous course: {course}', xlabel='Score', ylabel='Fraction per house')
        ax.grid(axis='y', alpha=.23)
        ax.legend(frameon=False, ncols=2)
        finish(plt, fig, args, 'histogram.png')
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
