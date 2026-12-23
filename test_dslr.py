"""Unit and CLI tests using a tiny synthetic fixture, independent of 42's CSVs."""
import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dslr_data import HOUSE, HOUSES, INDEX, Table, homogeneity, most_correlated, read_table, summary
from dslr_model import Model, binary_targets, fit, loss_gradient, sigmoid
from validate import split

ROOT = Path(__file__).resolve().parent


def fixture():
    columns = [INDEX, HOUSE, 'First Name', 'Score A', 'Score B', 'Baseline']
    rows = []
    for n, house in enumerate(HOUSES):
        a, b = ((-4, -4), (-4, 4), (4, -4), (4, 4))[n]
        for offset in range(12):
            d = (offset - 5) / 30
            rows.append(dict(zip(columns, (str(101 + 3 * len(rows)), house, 'Synthetic',
                                           str(a + d), str(b - d), str(offset % 6)))))
    return Table(columns, rows)


def write_fixture(path, table):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=table.columns)
        writer.writeheader()
        writer.writerows(table.rows)


class DataTests(unittest.TestCase):
    def test_summary_missing_and_interpolated(self):
        stats = summary([5, None, 1, 3, 7])
        self.assertEqual(stats[:2], (4, 4))
        self.assertAlmostEqual(stats[2], math.sqrt(20 / 3))
        self.assertEqual(stats[3:], (1, 2.5, 4, 5.5, 7))
        self.assertTrue(math.isnan(summary([2])[2]))
        self.assertEqual(summary([None])[0], 0)

    def test_csv_rejects_missing_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text('A,B\n12\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'expected 2 fields'):
                read_table(path)

    def test_plot_rankings(self):
        houses = [h for h in HOUSES for _ in range(4)]
        flat = [1, 2, 3, 4] * 4
        a = list(range(16))
        b = [-2 * v for v in a]
        cols = {'neutral': flat, 'A': a, 'B': b}
        self.assertEqual(homogeneity(cols, houses)[0], ('neutral', 0.0))
        first, second, r = most_correlated(cols)
        self.assertEqual((first, second), ('A', 'B'))
        self.assertAlmostEqual(r, -1.0)


class ModelTests(unittest.TestCase):
    def test_stable_sigmoid_and_gradient(self):
        np.testing.assert_allclose(sigmoid(np.array([-1000., 0., 1000.])), [0., .5, 1.])
        x = np.array([[1., -.4], [1., .5], [1., .3], [1., -.6]])
        y = binary_targets(HOUSES)
        w = np.arange(8, dtype=float).reshape(2, 4) / 10
        _, gradient = loss_gradient(x, y, w, .01)
        for index in np.ndindex(w.shape):
            d = np.zeros_like(w)
            d[index] = 1e-6
            high, _ = loss_gradient(x, y, w + d, .01)
            low, _ = loss_gradient(x, y, w - d, .01)
            self.assertAlmostEqual(gradient[index], (high - low) / 2e-6, places=6)

    def test_fit_separates_and_ignores_metadata(self):
        tr, te = split(fixture(), 42, .25)
        model, start, end = fit(tr, steps=600)
        self.assertLess(end, start / 4)
        self.assertEqual(set(model.features), {'Score A', 'Score B'})
        self.assertEqual(model.predict(te), [row[HOUSE] for row in te.rows])

    def test_missing_score_uses_linear_substitute(self):
        table = fixture()
        table.columns.append('Alternate')
        for row in table.rows:
            row['Alternate'] = str(11 - float(row['Score A']) * 3)
        model, _, _ = fit(table, ['Score A', 'Score B'], steps=500)
        self.assertEqual(model.substitutes[0][0], 'Alternate')
        row = dict(table.rows[0])
        row['Score A'] = ''
        self.assertEqual(model.predict(Table(table.columns, [row])), [row[HOUSE]])

    def test_reject_invalid_model(self):
        model, _, _ = fit(fixture(), steps=10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.json'
            model.save(path)
            self.assertEqual(Model.load(path), model)
            payload = json.loads(path.read_text())
            payload['scales'][0] = 0
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'scales'):
                Model.load(path)


class CLITests(unittest.TestCase):
    def invoke(self, script, *args):
        command = [sys.executable, str(ROOT / script), *map(str, args)]
        return subprocess.run(command, check=True, text=True, capture_output=True).stdout

    def test_pipeline_and_plot_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            train, test, weights, output = (dest / name for name in ('train.csv', 'test.csv', 'weights.json', 'houses.csv'))
            table = fixture()
            write_fixture(train, table)
            expected = [row[HOUSE] for row in table.rows]
            for row in table.rows:
                row[HOUSE] = ''
            write_fixture(test, table)
            stdout = self.invoke('describe.py', train)
            self.assertIn('Score A', stdout)
            self.assertIn('48.000000', stdout)
            self.invoke('logreg_train.py', train, '-o', weights, '--steps', 600)
            self.invoke('logreg_predict.py', test, weights, '-o', output)
            with output.open(newline='') as stream:
                result = list(csv.reader(stream))
            self.assertEqual(result[0], ['Index', 'Hogwarts House'])
            self.assertEqual(result[1:], [[row[INDEX], house] for row, house in zip(table.rows, expected)])
            for plot in ('histogram', 'scatter_plot', 'pair_plot'):
                png = dest / f'{plot}.png'
                self.invoke(f'{plot}.py', train, '-o', png)
                self.assertEqual(png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
                self.assertGreater(png.stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
