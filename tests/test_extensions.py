import unittest
import tempfile
import os
import warnings
import json

import numpy as np
import pandas as pd
import torch

from extensions import (
    _aggregate_denoising_summary,
    _aggregate_missing_summary,
    _basic_metrics,
    _dataset_summary,
    _denoising_summary,
    _denoise,
    _fit_soh_model,
    _metrics,
    _missing_summary,
    _predict,
    _training_batches,
    _validate_extension_data,
    _split_extension_data,
    apply_missing_stream,
    normalize_inputs,
    run_denoising,
    run_missing_stream,
    smooth_voltage_maps,
    split_by_vehicle,
    main as extensions_main,
)
from data_engine import _sample_voltage_map
from liu_data import split_by_sample
from models import (
    ExtensionFusionNet,
    LiuMultiModalNet,
    ResidualDenoiser,
    apply_liu_input_normalizer,
    fit_liu_input_normalizer,
)


class ExtensionHelperTests(unittest.TestCase):
    def test_vehicle_split_keeps_groups_disjoint(self):
        vehicles = np.repeat(np.arange(10), 4)
        train, validation, test = split_by_vehicle(vehicles, seed=7)
        train_vehicles = set(vehicles[train])
        validation_vehicles = set(vehicles[validation])
        test_vehicles = set(vehicles[test])
        self.assertFalse(train_vehicles & validation_vehicles)
        self.assertFalse(train_vehicles & test_vehicles)
        self.assertFalse(validation_vehicles & test_vehicles)
        self.assertEqual(len(train) + len(validation) + len(test), len(vehicles))

    def test_vehicle_split_rejects_single_vehicle_pilot(self):
        with self.assertRaisesRegex(ValueError, 'at least 3 distinct vehicles'):
            split_by_vehicle(np.array(['one'] * 8))

    def test_sample_split_matches_baseline_test_partition_without_vehicle_ids(self):
        data = self.make_extension_data()
        del data['vehicle_id']
        _validate_extension_data(data, 'sample')
        with self.assertRaisesRegex(ValueError, 'vehicle_id'):
            _validate_extension_data(data)
        train, validation, test = _split_extension_data(data, 'sample', 3)
        _, baseline_test = split_by_sample(len(data['soh']), seed=3)
        np.testing.assert_array_equal(test, baseline_test)
        self.assertEqual(len(set(train) | set(validation) | set(test)), len(data['soh']))
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(validation) & set(test))
        summary = _dataset_summary(data, 3, None, 'sample')
        self.assertEqual(summary['split_mode'], 'sample')
        self.assertNotIn('vehicle_count', summary['partitions']['test'])

    def test_sample_mode_accepts_one_vehicle_and_validates_ids(self):
        data = self.make_extension_data()
        data['vehicle_id'] = np.full(len(data['soh']), 'one')
        _validate_extension_data(data, 'sample')
        with self.assertRaisesRegex(ValueError, 'at least 3 distinct vehicles'):
            _validate_extension_data(data)
        data['vehicle_id'] = np.array(['one'])
        with self.assertRaisesRegex(ValueError, 'vehicle_id.*shape'):
            _validate_extension_data(data, 'sample')

    def test_normalization_and_missing_stream_use_training_mean(self):
        maps = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
        sequences = np.arange(4 * 2 * 5, dtype=np.float32).reshape(4, 2, 5)
        points = np.arange(4 * 15, dtype=np.float32).reshape(4, 15)
        normalized_train, normalized_test = normalize_inputs(
            (maps[:3], sequences[:3], points[:3]),
            ((maps[:3], sequences[:3], points[:3]), (maps[3:], sequences[3:], points[3:])),
        )
        corrupted, availability = apply_missing_stream(normalized_test, 'hi_seq')
        np.testing.assert_array_equal(corrupted[1], np.zeros_like(corrupted[1]))
        np.testing.assert_array_equal(availability, [[1.0, 0.0, 1.0]])
        self.assertEqual(normalized_train[0].shape, (3, 4, 4))

    def test_moving_average_preserves_shape_and_denoiser_is_residual(self):
        maps = np.ones((2, 8, 8), dtype=np.float32)
        smoothed = smooth_voltage_maps(maps)
        self.assertEqual(smoothed.shape, maps.shape)
        np.testing.assert_allclose(smoothed, maps)
        denoiser = ResidualDenoiser()
        output = denoiser(torch.ones((2, 1, 8, 8)))
        self.assertEqual(tuple(output.shape), (2, 1, 8, 8))
        torch.testing.assert_close(output, torch.ones_like(output))

    def test_moving_average_smooths_charging_time_rows_not_cell_columns(self):
        source = np.tile(np.arange(12, dtype=np.float32)[:, None], (1, 96))
        voltage_map = _sample_voltage_map(source)
        self.assertTrue(np.all(np.diff(voltage_map[:, 0]) > 0))
        np.testing.assert_array_equal(voltage_map[0], voltage_map[0, 0] * np.ones(96))

        maps = np.array([[
            [0, 100, 200],
            [10, 110, 210],
            [20, 120, 220],
            [30, 130, 230],
        ]], dtype=np.float32)
        smoothed = smooth_voltage_maps(maps)
        np.testing.assert_allclose(smoothed[0, :, 0], [10 / 3, 10, 20, 80 / 3])
        np.testing.assert_allclose(np.diff(smoothed[0], axis=1), 100.0)

    def test_validation_checks_target_scale_and_feature_shapes(self):
        data = self.make_extension_data()
        _validate_extension_data(data)

        invalid_scale = dict(data, soh=data['soh'] * 100)
        with self.assertRaisesRegex(ValueError, 'fraction'):
            _validate_extension_data(invalid_scale)

        invalid_shape = dict(data, hi_points=np.zeros((len(data['soh']), 14)))
        with self.assertRaisesRegex(ValueError, 'hi_points.*shape'):
            _validate_extension_data(invalid_shape)

        invalid_vehicle_count = dict(
            data, vehicle_id=np.repeat(['only_two', 'other'], len(data['soh']) // 2)
        )
        with self.assertRaisesRegex(ValueError, 'at least 3 distinct vehicles'):
            _validate_extension_data(invalid_vehicle_count)

    def test_dataset_summary_reports_split_counts_soh_and_provenance(self):
        data = self.make_extension_data()
        data['soh_label_method'] = np.asarray('synthetic_test_fixture')
        summary = _dataset_summary(data, split_seed=0, data_path='fixture.npz')
        self.assertEqual(
            summary['provenance']['soh_label_method'], 'synthetic_test_fixture'
        )
        for partition in summary['partitions'].values():
            self.assertEqual(
                partition['sample_count'],
                sum(partition['samples_per_vehicle'].values()),
            )
            self.assertEqual(
                partition['vehicle_count'],
                len(partition['samples_per_vehicle']),
            )
            self.assertIn('median', partition['soh_fraction'])

    def test_normalization_statistics_do_not_depend_on_test_values(self):
        maps = np.arange(3 * 96 * 96, dtype=np.float32).reshape(3, 96, 96)
        sequences = np.arange(3 * 2 * 96, dtype=np.float32).reshape(3, 2, 96)
        points = np.arange(3 * 15, dtype=np.float32).reshape(3, 15)
        train_inputs = (maps[:2], sequences[:2], points[:2])
        test_inputs = (maps[2:], sequences[2:], points[2:])
        changed_test = tuple(values + 1_000_000 for values in test_inputs)

        first_stats = fit_liu_input_normalizer(train_inputs)
        second_stats = fit_liu_input_normalizer(train_inputs)
        for modality in ('hi_map', 'hi_seq', 'hi_points'):
            np.testing.assert_array_equal(
                first_stats[modality]['mean'], second_stats[modality]['mean']
            )
            np.testing.assert_array_equal(
                first_stats[modality]['std'], second_stats[modality]['std']
            )
        self.assertNotEqual(
            normalize_inputs(train_inputs, (test_inputs,))[0][0].mean(),
            normalize_inputs(train_inputs, (changed_test,))[0][0].mean(),
        )

    def test_indicator_model_and_hypothesis_summaries(self):
        model = ExtensionFusionNet(use_indicators=True).eval()
        original_model = LiuMultiModalNet()
        baseline_model = ExtensionFusionNet(use_indicators=False)
        self.assertEqual(
            baseline_model.fusion[0].in_features,
            original_model.fusion[0].in_features,
        )
        self.assertEqual(
            (original_model.fusion[0].in_features,
             original_model.fusion[0].out_features),
            (96, 32),
        )
        self.assertEqual(
            baseline_model.fusion[0].out_features,
            original_model.fusion[0].out_features,
        )
        self.assertEqual(
            baseline_model.fusion[2].in_features,
            original_model.fusion[2].in_features,
        )
        self.assertEqual(
            baseline_model.fusion[2].out_features,
            original_model.fusion[2].out_features,
        )
        self.assertIsInstance(baseline_model.fusion[1], torch.nn.ReLU)
        self.assertIsInstance(original_model.fusion[1], torch.nn.ReLU)
        self.assertEqual(
            model.fusion[0].in_features,
            baseline_model.fusion[0].in_features + 3,
        )
        self.assertEqual(
            (model.fusion[0].in_features, model.fusion[0].out_features),
            (99, 32),
        )
        self.assertEqual(
            model.fusion[0].out_features,
            baseline_model.fusion[0].out_features,
        )
        with torch.no_grad():
            output = model(
                torch.zeros(2, 1, 96, 96),
                torch.zeros(2, 2, 32),
                torch.zeros(2, 15),
                torch.ones(2, 3),
            )
        self.assertEqual(tuple(output.shape), (2, 1))

        missing_rows = []
        for variant, complete, lost in (
            ('original', 2.0, 10.0),
            ('indicators_modality_dropout', 2.1, 8.5),
        ):
            missing_rows.append({
                'seed': 1, 'variant': variant, 'condition': 'complete', 'MAPE': complete,
            })
            for modality in ('map', 'seq', 'points'):
                missing_rows.append({
                    'seed': 1, 'variant': variant,
                    'condition': f'missing_{modality}', 'MAPE': lost,
                })
        summary = _missing_summary(missing_rows)
        improved = summary[summary['variant'] == 'indicators_modality_dropout'].iloc[0]
        self.assertAlmostEqual(improved['single_stream_loss_MAPE_reduction_percent'], 15.0)
        self.assertTrue(improved['H1_pass'])
        h1_aggregate = _aggregate_missing_summary(summary)
        improved_aggregate = h1_aggregate[
            h1_aggregate['variant'] == 'indicators_modality_dropout'
        ].iloc[0]
        self.assertTrue(improved_aggregate['H1_aggregate_pass'])

        denoising_rows = []
        for level in (0.0, 0.01, 0.03, 0.05):
            for processing, rmse in (
                ('none', 3.0 if level == 0 else 5.0),
                ('learned_denoiser', 3.1 if level == 0 else 4.0),
                ('moving_average', 4.5),
            ):
                denoising_rows.append({
                    'seed': 1,
                    'noise_level_training_std': level,
                    'processing': processing,
                    'RMSE': rmse,
                })
        denoising_summary = _denoising_summary(denoising_rows)
        row = denoising_summary[
            denoising_summary['noise_level_training_std'] == 0.03
        ].iloc[0]
        self.assertTrue(row['H2_pass_at_0.03'])
        h2_aggregate = _aggregate_denoising_summary(denoising_summary)
        aggregate_row = h2_aggregate[
            h2_aggregate['noise_level_training_std'] == 0.03
        ].iloc[0]
        self.assertTrue(aggregate_row['H2_aggregate_pass'])

    def test_metrics_use_relative_error_and_soh_percentage_points(self):
        y_true = np.array([0.8, 0.9, 1.0])
        prediction = np.array([0.7, 0.9, 1.1])
        metrics = _basic_metrics(y_true, prediction)

        self.assertAlmostEqual(metrics['MAPE'], 7.5)
        self.assertAlmostEqual(metrics['MAE'], 20 / 3)
        self.assertAlmostEqual(metrics['RMSE'], np.sqrt(200 / 3))
        self.assertAlmostEqual(metrics['R2'], 0.0)

        detailed = _metrics(
            np.array([0.8, 0.9, 1.0, 0.85, 0.95]),
            np.array([0.7, 0.9, 1.1, 0.9, 0.95]),
            np.array([1, 2, 3, 4, 5]),
            seed=4,
        )
        self.assertEqual(detailed['SOH_below_85_count'], 1)
        self.assertAlmostEqual(detailed['SOH_below_85_MAE'], 10.0)
        self.assertAlmostEqual(detailed['Vehicle_level_MAE'], 5.0)
        self.assertLessEqual(detailed['MAE_CI_low'], detailed['MAE_CI_high'])

    def test_too_few_vehicles_warn_and_suppress_bootstrap_intervals(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            metrics = _metrics(
                np.array([0.8, 0.9, 0.85]),
                np.array([0.81, 0.88, 0.86]),
                np.array(['vehicle-a', 'vehicle-b', 'vehicle-b']),
                seed=1,
            )
        self.assertTrue(any('distinct vehicles' in str(item.message) for item in caught))
        self.assertTrue(np.isnan(metrics['MAPE_CI_low']))
        self.assertTrue(np.isnan(metrics['RMSE_CI_high']))

    def test_failed_h1_and_h2_thresholds_are_reported_as_failures(self):
        missing_rows = []
        for seed in range(5):
            missing_rows.append({
                'seed': seed, 'variant': 'original',
                'condition': 'complete', 'MAPE': 10.0,
            })
            missing_rows.append({
                'seed': seed, 'variant': 'candidate',
                'condition': 'complete', 'MAPE': 10.3,
            })
            for modality in ('map', 'seq', 'points'):
                missing_rows.extend([
                    {
                        'seed': seed, 'variant': 'original',
                        'condition': f'missing_{modality}', 'MAPE': 10.0,
                    },
                    {
                        'seed': seed, 'variant': 'candidate',
                        'condition': f'missing_{modality}', 'MAPE': 9.5,
                    },
                ])
        h1 = _missing_summary(missing_rows)
        candidate = h1[h1['variant'] == 'candidate'].iloc[0]
        self.assertFalse(candidate['H1_pass'])
        h1_aggregate = _aggregate_missing_summary(h1)
        candidate_aggregate = h1_aggregate[
            h1_aggregate['variant'] == 'candidate'
        ].iloc[0]
        self.assertEqual(candidate_aggregate['seed_count'], 5)
        self.assertEqual(candidate_aggregate['H1_pass_count'], 0)
        self.assertFalse(candidate_aggregate['H1_aggregate_pass'])

        bootstrap_predictions = []
        for variant in ('original', 'candidate', 'training_mean'):
            for condition in (
                'complete', 'missing_hi_map', 'missing_hi_seq', 'missing_hi_points'
            ):
                for vehicle_id in range(5):
                    bootstrap_predictions.append({
                        'seed': 0,
                        'vehicle_id': vehicle_id,
                        'reference_soh': 0.8 + vehicle_id * 0.02,
                        'predicted_soh': 0.81 + vehicle_id * 0.02,
                        'model_variant': variant,
                        'test_condition': condition,
                    })
        bootstrap_aggregate = _aggregate_missing_summary(h1, bootstrap_predictions)
        training_mean_summary = bootstrap_aggregate[
            bootstrap_aggregate['variant'] == 'training_mean'
        ]
        self.assertTrue(
            training_mean_summary[
                'paired_vehicle_bootstrap_MAPE_reduction_CI_low'
            ].isna().all()
        )
        self.assertTrue(training_mean_summary['H1_aggregate_pass'].isna().all())

        denoising_rows = []
        for seed in range(5):
            for level in (0.0, 0.01, 0.03, 0.05):
                baseline = 3.0 if level == 0 else 5.0
                denoised = baseline + 0.3 if level == 0 else baseline * 0.96
                denoising_rows.extend([
                    {
                        'seed': seed, 'noise_level_training_std': level,
                        'processing': 'none', 'RMSE': baseline,
                    },
                    {
                        'seed': seed, 'noise_level_training_std': level,
                        'processing': 'learned_denoiser', 'RMSE': denoised,
                    },
                ])
        h2 = _denoising_summary(denoising_rows)
        target = h2[h2['noise_level_training_std'] == 0.03].iloc[0]
        self.assertFalse(target['H2_pass_at_0.03'])
        h2_aggregate = _aggregate_denoising_summary(h2)
        aggregate_target = h2_aggregate[
            h2_aggregate['noise_level_training_std'] == 0.03
        ].iloc[0]
        self.assertEqual(aggregate_target['seed_count'], 5)
        self.assertEqual(aggregate_target['H2_pass_count'], 0)
        self.assertEqual(aggregate_target['H2_pass_rate'], 0.0)
        self.assertFalse(aggregate_target['H2_aggregate_pass'])

    def test_singleton_final_training_batch_is_processed(self):
        batches = _training_batches(3, 2)
        self.assertEqual(sum(len(batch) for batch in batches), 3)
        self.assertTrue(all(len(batch) >= 2 for batch in batches))

        inputs = (
            np.random.default_rng(1).normal(size=(3, 96, 96)).astype(np.float32),
            np.random.default_rng(2).normal(size=(3, 2, 96)).astype(np.float32),
            np.random.default_rng(3).normal(size=(3, 15)).astype(np.float32),
        )
        val_inputs = tuple(values[:2] for values in inputs)
        model, _, _, _, _ = _fit_soh_model(
            inputs,
            np.array([0.8, 0.9, 1.0], dtype=np.float32),
            val_inputs,
            np.array([0.85, 0.95], dtype=np.float32),
            seed=2,
            epochs=1,
            batch_size=2,
        )
        self.assertIsNotNone(model)

    @staticmethod
    def make_extension_data():
        rng = np.random.default_rng(14)
        sample_count = 20
        return {
            'vehicle_id': np.repeat(np.arange(10), 2),
            'soh': np.linspace(0.75, 0.99, sample_count, dtype=np.float32),
            'hi_map': rng.normal(size=(sample_count, 96, 96)).astype(np.float32),
            'hi_seq': rng.normal(size=(sample_count, 2, 96)).astype(np.float32),
            'hi_points': rng.normal(size=(sample_count, 15)).astype(np.float32),
        }

    def test_sample_mode_runs_both_experiments_without_vehicle_ids(self):
        data = self.make_extension_data()
        del data['vehicle_id']
        with tempfile.TemporaryDirectory() as output_dir:
            dataset_path = os.path.join(output_dir, 'sample_data.npz')
            np.savez_compressed(dataset_path, **data)
            extensions_main([
                '--data', dataset_path, '--split-mode', 'sample', '--experiment', 'all',
                '--seeds', '0', '--epochs', '1', '--batch-size', '8', '--out', output_dir,
            ])
            with open(os.path.join(output_dir, 'extension_metadata.json')) as file:
                metadata = json.load(file)
            self.assertEqual(metadata['split_mode'], 'sample')
            self.assertIsNone(metadata['partition_vehicle_ids'])
            for experiment in ('missing_stream', 'denoising'):
                runs = pd.read_csv(os.path.join(output_dir, f'{experiment}_runs.csv'))
                predictions = pd.read_csv(
                    os.path.join(output_dir, f'{experiment}_predictions.csv')
                )
                aggregate = pd.read_csv(
                    os.path.join(output_dir, f'{experiment}_aggregate.csv')
                )
                self.assertTrue(runs['MAPE'].notna().all())
                self.assertTrue(runs['Vehicle_level_MAPE'].isna().all())
                self.assertTrue(runs['MAPE_CI_low'].isna().all())
                self.assertTrue(predictions['vehicle_id'].isna().all())
                ci_columns = [
                    column for column in aggregate if column.startswith('paired_vehicle_bootstrap_')
                ]
                self.assertTrue(ci_columns)
                self.assertTrue(aggregate[ci_columns].isna().all().all())
            checkpoint = torch.load(
                os.path.join(output_dir, 'checkpoints', 'missing_stream', 'seed_0_original.pt'),
                map_location='cpu', weights_only=False,
            )
            self.assertEqual(checkpoint['split_mode'], 'sample')

    def test_one_seed_runs_save_predictions_checkpoints_and_aggregates(self):
        data = self.make_extension_data()
        with tempfile.TemporaryDirectory() as output_dir:
            missing_rows, missing_splits = run_missing_stream(
                data, output_dir, [0], epochs=1, batch_size=8
            )
            denoising_rows, denoising_splits = run_denoising(
                data, output_dir, [0], epochs=1, batch_size=8
            )

            expected_files = (
                'missing_stream_predictions.csv',
                'missing_stream_aggregate.csv',
                'denoising_predictions.csv',
                'denoising_aggregate.csv',
                os.path.join('checkpoints', 'missing_stream', 'seed_0_original.pt'),
                os.path.join('checkpoints', 'denoising', 'seed_0_soh.pt'),
                os.path.join('checkpoints', 'denoising', 'seed_0_denoiser.pt'),
            )
            for relative_path in expected_files:
                self.assertTrue(os.path.isfile(os.path.join(output_dir, relative_path)))

                missing_aggregate = pd.read_csv(
                    os.path.join(output_dir, 'missing_stream_aggregate.csv')
                )
                self.assertIn('H1_aggregate_pass', missing_aggregate)
                self.assertTrue(missing_aggregate['H1_pass_count'].max() >= 0)
                denoising_aggregate = pd.read_csv(
                    os.path.join(output_dir, 'denoising_aggregate.csv')
                )
                self.assertIn('H2_aggregate_pass', denoising_aggregate)
                self.assertIn(
                    'paired_vehicle_bootstrap_RMSE_reduction_CI_low',
                    denoising_aggregate,
                )

            missing_predictions = pd.read_csv(
                os.path.join(output_dir, 'missing_stream_predictions.csv')
            )
            self.assertTrue({
                'reference_soh', 'predicted_soh', 'vehicle_id', 'seed',
                'model_variant', 'test_condition',
            }.issubset(missing_predictions.columns))
            self.assertEqual(len(missing_rows), 16)
            self.assertEqual(len(denoising_rows), 12)

            missing_checkpoint = torch.load(
                os.path.join(
                    output_dir, 'checkpoints', 'missing_stream', 'seed_0_original.pt'
                ),
                map_location='cpu',
                weights_only=False,
            )
            train_inputs = tuple(
                data[key][missing_splits['train']] for key in ('hi_map', 'hi_seq', 'hi_points')
            )
            test_order = np.argsort(missing_splits['test'])
            test_inputs = tuple(
                data[key][missing_splits['test'][test_order]]
                for key in ('hi_map', 'hi_seq', 'hi_points')
            )
            normalizer = {
                modality: {
                    key: np.asarray(value)
                    for key, value in stats.items()
                }
                for modality, stats in missing_checkpoint['input_normalization'].items()
            }
            normalized_test = apply_liu_input_normalizer((test_inputs,), normalizer)[0]
            restored_model = ExtensionFusionNet(use_indicators=False)
            restored_model.load_state_dict(missing_checkpoint['model_state_dict'])
            restored_prediction = _predict(
                restored_model,
                normalized_test,
                None,
                missing_checkpoint['target_mean'],
                missing_checkpoint['target_std'],
                torch.device('cpu'),
            )
            saved_prediction = missing_predictions[
                (missing_predictions['model_variant'] == 'original')
                & (missing_predictions['test_condition'] == 'complete')
            ].sort_values('sample_index')['predicted_soh'].to_numpy()
            np.testing.assert_allclose(restored_prediction, saved_prediction, rtol=1e-6)

            denoising_checkpoint = torch.load(
                os.path.join(
                    output_dir, 'checkpoints', 'denoising', 'seed_0_soh.pt'
                ),
                map_location='cpu',
                weights_only=False,
            )
            denoiser_checkpoint = torch.load(
                os.path.join(
                    output_dir, 'checkpoints', 'denoising', 'seed_0_denoiser.pt'
                ),
                map_location='cpu',
                weights_only=False,
            )
            restored_soh_model = ExtensionFusionNet(use_indicators=False)
            restored_soh_model.load_state_dict(
                denoising_checkpoint['model_state_dict']
            )
            restored_denoiser = ResidualDenoiser()
            restored_denoiser.load_state_dict(
                denoiser_checkpoint['model_state_dict']
            )
            train_inputs = tuple(
                data[key][denoising_splits['train']]
                for key in ('hi_map', 'hi_seq', 'hi_points')
            )
            test_order = np.argsort(denoising_splits['test'])
            test_inputs = tuple(
                data[key][denoising_splits['test']]
                for key in ('hi_map', 'hi_seq', 'hi_points')
            )
            normalizer = {
                modality: {
                    key: np.asarray(value)
                    for key, value in stats.items()
                }
                for modality, stats in denoising_checkpoint[
                    'input_normalization'
                ].items()
            }
            noise_rng = np.random.default_rng(100_000)
            noisy_at_target_level = None
            for level in (0.0, 0.01, 0.03, 0.05):
                noisy = test_inputs[0] + noise_rng.normal(
                    0.0,
                    level * denoiser_checkpoint['noise_sigma'],
                    test_inputs[0].shape,
                ).astype(np.float32)
                if level == 0.03:
                    noisy_at_target_level = noisy
            denoised = _denoise(
                restored_denoiser,
                noisy_at_target_level,
                torch.device('cpu'),
            )
            processed_test = apply_liu_input_normalizer(
                ((denoised, test_inputs[1], test_inputs[2]),), normalizer
            )[0]
            restored_prediction = _predict(
                restored_soh_model,
                processed_test,
                None,
                denoising_checkpoint['target_mean'],
                denoising_checkpoint['target_std'],
                torch.device('cpu'),
            )
            restored_prediction = restored_prediction[test_order]
            denoising_predictions = pd.read_csv(
                os.path.join(output_dir, 'denoising_predictions.csv')
            )
            saved_prediction = denoising_predictions[
                (denoising_predictions['processing'] == 'learned_denoiser')
                & (denoising_predictions['test_condition'] == 'noise_0.03')
            ].sort_values('sample_index')['predicted_soh'].to_numpy()
            np.testing.assert_allclose(restored_prediction, saved_prediction, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
