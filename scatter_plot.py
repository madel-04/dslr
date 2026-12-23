#!/usr/bin/env python3
"""Plot the two courses with the strongest absolute Pearson correlation."""
import csv

from dslr_data import labels, most_correlated, numeric_columns, read_table
from dslr_plot import draw_scatter, finish, get_pyplot, plot_arguments


def main():
    parser = plot_arguments(__doc__, 'scatter_plot.png')
    args = parser.parse_args()
    try:
        table = read_table(args.dataset)
        houses = labels(table, require_all=True)
        columns = numeric_columns(table, courses_only=True)
        first, second, r = most_correlated(columns)
        print(f'Most similar: {first} and {second} (Pearson r = {r:.4f})')
        plt = get_pyplot(args.show)
        fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
        draw_scatter(ax, columns[first], columns[second], houses)
        ax.set(title=f'Strongest linear relationship (r = {r:.3f})', xlabel=first, ylabel=second)
        ax.grid(alpha=.23)
        ax.legend(frameon=False)
        finish(plt, fig, args, 'scatter_plot.png')
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
