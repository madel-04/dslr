#!/usr/bin/env python3
"""Plot courses and show which features the classifier will use."""
import csv

from dslr_data import HOUSES, labels, numeric_columns, read_table, select_features
from dslr_plot import COLORS, draw_hist, draw_scatter, finish, get_pyplot, plot_arguments


def pair_grid(plt, columns, keys, houses, selected):
    from matplotlib.lines import Line2D
    from textwrap import fill

    n = len(keys)
    fig, axes = plt.subplots(n, n, squeeze=False, figsize=(1.38*n + 1.65, 1.3*n + 1.8))
    fig.subplots_adjust(left=.14 if n < 7 else .13, right=.98,
                        bottom=.17 if n < 7 else .115, top=.89 if n < 7 else .93,
                        hspace=.07, wspace=.07)
    fig.suptitle('Hogwarts course scores by house', y=.98, fontsize=16, weight='bold')
    fig.text(.5, .942 if n < 7 else .955, '* feature selected for logistic regression', ha='center', fontsize=10)
    handles = [Line2D([], [], color=COLORS[h], marker='o', linestyle='none', label=h) for h in HOUSES]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .007), ncols=4, frameon=False)
    for row, y in enumerate(keys):
        for col, x in enumerate(keys):
            ax = axes[row, col]
            if col > row:
                ax.axis('off')
                continue
            if x == y:
                draw_hist(ax, columns[x], houses, bins=13)
                ax.set_facecolor('#f2f6f9' if x in selected else '#f6f6f6')
            else:
                draw_scatter(ax, columns[x], columns[y], houses, size=3, alpha=.23)
            ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
            for spine in ax.spines.values():
                spine.set_color('#c9d3db')
            if row == n - 1:
                ax.set_xlabel(fill(x + (' *' if x in selected else ''), 17), fontsize=8)
            if col == 0:
                ax.set_ylabel(fill(y + (' *' if y in selected else ''), 19), fontsize=8,
                              rotation=0, ha='right', va='center', labelpad=7)
    return fig


def main():
    parser = plot_arguments(__doc__, 'pair_plot.png')
    parser.add_argument('--feature', action='append', help='Course to plot (repeatable)')
    args = parser.parse_args()
    try:
        table = read_table(args.dataset)
        houses = labels(table, require_all=True)
        columns = numeric_columns(table, courses_only=True)
        keys = args.feature or list(columns)
        if not keys or len(set(keys)) != len(keys) or any(key not in columns for key in keys):
            raise ValueError('Choose distinct numeric courses with observed scores')
        selected = select_features(columns, houses)
        print(f'Model features: {", ".join(selected)}')
        plt = get_pyplot(args.show)
        finish(plt, pair_grid(plt, columns, keys, houses, selected), args, 'pair_plot.png')
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
