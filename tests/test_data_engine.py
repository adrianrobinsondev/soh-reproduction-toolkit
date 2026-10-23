import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_engine import CELL_COUNT, build_prepared_dataset


class BuildPreparedDatasetTests(unittest.TestCase):
    def test_extracts_paper_shaped_features_and_bms_soc_label(self):
        row_count = 24
        maximum_cell_voltage = np.linspace(3.88, 4.08, row_count)
        cell_offsets = np.linspace(-0.006, 0.0, CELL_COUNT)
        raw_data = pd.DataFrame({
            'terminaltime': np.arange(row_count) * 10.0,
            'soc': np.linspace(40, 100, row_count),
            'speed': 0.0,
            'totalodometer': 12000.0,
            'chargestatus': 1,
            'totalvoltage': np.linspace(360, 405, row_count),
            'totalcurrent': -50.0,
            'minvoltagebattery': maximum_cell_voltage - 0.006,
            'maxvoltagebattery': maximum_cell_voltage,
            'mintemperaturevalue': 20.0,
            'maxtemperaturevalue': 24.0,
            'batteryvoltage': [
                '~'.join(f'{voltage + offset:.4f}' for offset in cell_offsets)
                for voltage in maximum_cell_voltage
            ],
            'probetemperatures': ['~'.join(['22'] * 32)] * row_count,
        })

        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / 'vehicle.csv'
            raw_data.to_csv(csv_path, index=False)
            prepared = build_prepared_dataset(
                [csv_path],
                rated_capacity_ah=155.0,
                vehicle_id='test-vehicle',
            )

        self.assertEqual(prepared['hi_map'].shape, (1, 96, 96))
        self.assertEqual(prepared['hi_seq'].shape, (1, 2, 151))
        self.assertEqual(prepared['hi_points'].shape, (1, 15))
        self.assertEqual(prepared['vehicle_id'].tolist(), ['test-vehicle'])
        self.assertEqual(prepared['soh_label_method'].item(), 'bms_soc_approximation')
        self.assertAlmostEqual(float(prepared['hi_points'][0, 6]), 6.0, places=3)

        charged_amp_hours = 50.0 * (row_count - 1) * 10.0 / 3600.0
        expected_soh = charged_amp_hours / 0.6 / 155.0
        self.assertAlmostEqual(float(prepared['soh'][0]), expected_soh, places=6)


if __name__ == '__main__':
    unittest.main()
