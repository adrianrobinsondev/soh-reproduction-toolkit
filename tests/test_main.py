import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import main


class MainCliTests(unittest.TestCase):
    def test_baseline_defaults_are_preserved(self):
        with patch.object(main, 'run_pipeline') as run:
            main.main(['--data', 'data.npz'])
        run.assert_called_once_with(
            'data.npz', models=None, repeats=10, epochs=100, out='images'
        )

    def test_experiment_options_are_forwarded(self):
        with patch.object(main.extensions, 'run_from_args') as run:
            main.main([
                '--data', 'data.npz', '--experiment', 'denoising',
                '--split-mode', 'sample', '--seeds', '2', '4',
                '--split-seed', '3', '--epochs', '5', '--batch-size', '8',
                '--out', 'results',
            ])
        args = run.call_args.args[0]
        self.assertEqual(args.experiment, 'denoising')
        self.assertEqual(args.data, 'data.npz')
        self.assertEqual(args.split_mode, 'sample')
        self.assertEqual(args.seeds, [2, 4])
        self.assertEqual(args.split_seed, 3)
        self.assertEqual(args.epochs, 5)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.out, 'results')

    def test_experiment_defaults_match_standalone(self):
        with patch.object(main.extensions, 'run_from_args') as run:
            main.main(['--data', 'data.npz', '--experiment', 'all'])
        args = run.call_args.args[0]
        self.assertEqual(args.out, 'extension_results')
        self.assertEqual(args.epochs, 100)
        for key, value in main.extensions.EXTENSION_DEFAULTS.items():
            self.assertEqual(getattr(args, key), value)

    def test_incompatible_options_are_rejected(self):
        cases = (
            ['--raw-csv', 'raw.csv', '--experiment', 'all'],
            ['--data', 'data.npz', '--experiment', 'all', '--repeats', '2'],
            ['--data', 'data.npz', '--experiment', 'all', '--models', 'SVR'],
            ['--data', 'data.npz', '--split-mode', 'sample'],
        )
        for args in cases:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main.main(args)
                self.assertEqual(error.exception.code, 2)

    def test_runs_both_experiments_from_main_without_vehicle_ids(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as output_dir:
            path = os.path.join(output_dir, 'dataset.npz')
            np.savez_compressed(
                path,
                hi_map=rng.normal(size=(10, 96, 96)).astype(np.float32),
                hi_seq=rng.normal(size=(10, 2, 96)).astype(np.float32),
                hi_points=rng.normal(size=(10, 15)).astype(np.float32),
                soh=np.linspace(0.75, 0.99, 10, dtype=np.float32),
            )
            main.main([
                '--data', path, '--experiment', 'all', '--split-mode', 'sample',
                '--seeds', '0', '--epochs', '1', '--batch-size', '8', '--out', output_dir,
            ])
            for name in ('missing_stream_runs.csv', 'denoising_runs.csv'):
                self.assertTrue(os.path.isfile(os.path.join(output_dir, name)))
            with open(os.path.join(output_dir, 'extension_metadata.json')) as file:
                metadata = json.load(file)
            self.assertEqual(metadata['experiment'], 'all')
            self.assertEqual(metadata['split_mode'], 'sample')
            self.assertEqual(metadata['seeds'], [0])


if __name__ == '__main__':
    unittest.main()
