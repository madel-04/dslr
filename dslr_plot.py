"""Shared plotting helpers. All feature statistics are calculated in dslr_data."""
import argparse

from dslr_data import HOUSES, grouped, histogram_edges, histogram_probabilities

COLORS = dict(zip(HOUSES, ('#bd342b', '#aa7714', '#2f69b3', '#158267')))


def plot_arguments(description, default_output):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('dataset', nargs='?', default='dataset_train.csv')
    parser.add_argument('-o', '--output', help=f'PNG output (default: {default_output})')
    parser.add_argument('--show', action='store_true', help='Open the plot instead of saving it')
    return parser


def get_pyplot(show):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def finish(plt, figure, args, default):
    if args.output or not args.show:
        path = args.output or default
        figure.savefig(path, dpi=130, bbox_inches='tight', facecolor='white')
        print(f'Saved {path}')
    if args.show:
        plt.show()
    plt.close(figure)


def draw_hist(ax, values, houses, bins=18):
    edges = histogram_edges(values, bins)
    for house, samples in grouped(values, houses).items():
        if samples:
            ax.stairs(histogram_probabilities(samples, edges), edges,
                      label=house, color=COLORS[house], linewidth=1.55)


def draw_scatter(ax, x, y, houses, *, size=13, alpha=.4):
    for house, color in COLORS.items():
        points = [(a, b) for a, b, label in zip(x, y, houses)
                  if label == house and a is not None and b is not None]
        if points:
            a, b = zip(*points)
            ax.scatter(a, b, s=size, linewidths=0, alpha=alpha, color=color, label=house)
