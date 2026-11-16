"""Prepare model inputs from the paper authors' EV field CSV format."""

import numpy as np
import pandas as pd
from pathlib import Path


RAW_COLUMNS = (
    'terminaltime', 'soc', 'totalodometer', 'chargestatus', 'totalvoltage',
    'totalcurrent', 'minvoltagebattery', 'maxvoltagebattery',
    'mintemperaturevalue', 'maxtemperaturevalue', 'batteryvoltage',
    'probetemperatures',
)
VOLTAGE_MIN = 3.900
VOLTAGE_MAX = 4.050
CELL_COUNT = 96
VOLTAGE_SEQUENCE_LENGTH = 151


def _read_single_csv(path):
    """Read a single CSV and return a DataFrame with basic cleaning."""
    # Use dtype=str to avoid mixed-type warnings and ensure consistent parsing
    frame = pd.read_csv(path, usecols=lambda column: column in RAW_COLUMNS, dtype=str)
    frame['vehicle_id'] = Path(path).stem
    missing = sorted(set(RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    # Convert numeric columns to proper types immediately
    numeric_cols = [col for col in RAW_COLUMNS if col not in ('batteryvoltage', 'probetemperatures')]
    for col in numeric_cols:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')

    return frame


def _find_charging_events(raw_data):
    charging = raw_data['chargestatus'].eq(1) & raw_data['totalcurrent'].lt(-1.0)
    time_gap = raw_data['terminaltime'].diff().fillna(0)
    starts = charging & (
        ~charging.shift(fill_value=False) | time_gap.gt(3600)
    )
    event_ids = starts.cumsum()
    for _, event in raw_data.loc[charging].groupby(event_ids[charging]):
        if len(event) >= 10:
            yield event


def _parse_sensor_values(value, count, column_name):
    try:
        # Split by tilde and convert to float, ignoring empty strings
        parts = [x for x in str(value).split('~') if x.strip()]
        values = np.array(parts, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if len(values) != count or not np.isfinite(values).all():
        return None
    return values


def _interpolate_by_voltage(voltage, values, target_voltage):
    unique_voltage, inverse = np.unique(voltage, return_inverse=True)
    if len(unique_voltage) < 2:
        raise ValueError("Need at least two distinct voltages for interpolation")

    averaged_values = np.column_stack([
        np.bincount(inverse, weights=values[:, column])
        / np.bincount(inverse)
        for column in range(values.shape[1])
    ])
    return np.column_stack([
        np.interp(target_voltage, unique_voltage, averaged_values[:, column])
        for column in range(values.shape[1])
    ]).astype(np.float32)


def _sample_voltage_map(cell_voltages):
    """Uniformly resample charging-time rows to the paper's 96 x 96 map."""
    source_positions = np.linspace(
        0, len(cell_voltages) - 1, CELL_COUNT
    )
    source_indices = np.arange(len(cell_voltages))
    return np.column_stack([
        np.interp(
            source_positions,
            source_indices,
            cell_voltages[:, cell_index],
        )
        for cell_index in range(CELL_COUNT)
    ]).astype(np.float32)


def _build_sample(event, rated_capacity_ah):
    event = event.reset_index(drop=True)
    soc = event['soc'].to_numpy(dtype=np.float64)
    time_seconds = event['terminaltime'].to_numpy(dtype=np.float64)
    charging_current = -event['totalcurrent'].to_numpy(dtype=np.float64)
    vehicle_id = event['vehicle_id'].iloc[0]

    if soc[0] >= 60 or soc[-1] < 99 or soc[-1] <= soc[0]:
        return None
    elapsed_seconds = np.diff(time_seconds)
    if np.any(elapsed_seconds <= 0) or np.any(elapsed_seconds > 3600):
        return None

    charged_ah = np.sum(
        (charging_current[:-1] + charging_current[1:])
        * 0.5 * elapsed_seconds / 3600
    )
    soc_change = (soc[-1] - soc[0]) / 100
    estimated_capacity_ah = charged_ah / soc_change
    soh_label = estimated_capacity_ah / rated_capacity_ah
    if not np.isfinite(soh_label) or soh_label <= 0:
        return None

    sensor_rows = []
    for row_index, value in enumerate(event['batteryvoltage']):
        if pd.isna(value) or pd.isna(event['probetemperatures'].iloc[row_index]):
            continue
        cell_voltage = _parse_sensor_values(value, CELL_COUNT, 'batteryvoltage')
        if cell_voltage is None:
            continue
        probe_temperature = _parse_sensor_values(
            event['probetemperatures'].iloc[row_index],
            32,
            'probetemperatures',
        )
        if probe_temperature is None:
            continue
        sensor_rows.append((row_index, cell_voltage, probe_temperature.mean()))
    if len(sensor_rows) < 2:
        return None

    sensor_indices = np.asarray([row[0] for row in sensor_rows])
    cell_voltages = np.stack([row[1] for row in sensor_rows])
    average_temperatures = np.asarray([row[2] for row in sensor_rows])
    maximum_cell_voltage = cell_voltages.max(axis=1)
    in_voltage_range = (
        (maximum_cell_voltage >= VOLTAGE_MIN)
        & (maximum_cell_voltage <= VOLTAGE_MAX)
    )
    if in_voltage_range.sum() < 2:
        return None

    window = event.iloc[sensor_indices[in_voltage_range]].reset_index(drop=True)
    window_voltage = maximum_cell_voltage[in_voltage_range]
    window_cells = cell_voltages[in_voltage_range]
    window_temperatures = average_temperatures[in_voltage_range]
    window_current = -window['totalcurrent'].to_numpy(dtype=np.float64)
    window_time = window['terminaltime'].to_numpy(dtype=np.float64)
    window_capacity = np.concatenate((
        np.zeros(1),
        np.cumsum(
            (window_current[:-1] + window_current[1:])
            * 0.5 * np.diff(window_time) / 3600
        ),
    ))

    sequence_voltage = np.linspace(
        VOLTAGE_MIN, VOLTAGE_MAX, VOLTAGE_SEQUENCE_LENGTH
    )
    try:
        interpolated_sequences = _interpolate_by_voltage(
            window_voltage,
            np.column_stack((window_capacity, window_temperatures)),
            sequence_voltage,
        )
    except ValueError:
        return None
    capacity_sequence = interpolated_sequences[:, 0]
    capacity_sequence -= capacity_sequence[0]
    temperature_sequence = interpolated_sequences[:, 1]

    voltage_map = _sample_voltage_map(window_cells)

    voltage_imbalance_mv = (
        window['maxvoltagebattery'].to_numpy(dtype=np.float64)
        - window['minvoltagebattery'].to_numpy(dtype=np.float64)
    ) * 1000
    average_charge_temperature = (
        event['mintemperaturevalue'].to_numpy(dtype=np.float64)
        + event['maxtemperaturevalue'].to_numpy(dtype=np.float64)
    ) / 2
    current_during_charge = -event['totalcurrent'].to_numpy(dtype=np.float64)
    point_features = np.asarray([
        event['totalodometer'].iloc[-1],
        average_charge_temperature.mean(),
        capacity_sequence.mean(),
        np.median(capacity_sequence),
        capacity_sequence.std(),
        np.ptp(capacity_sequence),
        voltage_imbalance_mv.mean(),
        np.median(voltage_imbalance_mv),
        voltage_imbalance_mv.std(),
        np.ptp(voltage_imbalance_mv),
        current_during_charge.max(),
        current_during_charge.mean(),
        event['totalvoltage'].max(),
        event['mintemperaturevalue'].min(),
        event['mintemperaturevalue'].mean(),
    ], dtype=np.float32)
    return (
        voltage_map,
        np.stack((capacity_sequence, temperature_sequence)).astype(np.float32),
        point_features,
        np.float32(soh_label),
        vehicle_id,
    )


def build_prepared_dataset(csv_paths, rated_capacity_ah=155.0, vehicle_id=None):
    """Create HI inputs and approximate SOH labels using iterative processing to avoid OOM."""
    if not np.isfinite(rated_capacity_ah) or rated_capacity_ah <= 0:
        raise ValueError("rated_capacity_ah must be a positive finite number")

    csv_files = []
    for path_val in csv_paths:
        path = Path(path_val)
        if path.is_dir():
            csv_files.extend(sorted(path.glob('*.csv')))
        else:
            csv_files.append(path)

    if not csv_files:
        raise ValueError("No raw CSV files were provided")

    total_files = len(csv_files)
    print(f"Starting dataset build: {total_files} files found.")

    samples = []
    for i, path in enumerate(csv_files, 1):
        if not path.is_file():
            continue

        # Progress update
        percent = int((i / total_files) * 100)
        bar_len = 20
        filled_len = int(bar_len * i / total_files)
        bar = '█' * filled_len + '-' * (bar_len - filled_len)
        print(f'\rProcessing: |{bar}| {percent}% ({i}/{total_files}) - {path.name}', end='', flush=True)

        # Process one file at a time to keep memory low
        try:
            raw_data = _read_single_csv(path)
            for event in _find_charging_events(raw_data):
                if (sample := _build_sample(event, rated_capacity_ah)) is not None:
                    samples.append(sample)
        except Exception as e:
            print(f'\n[Warning] Skipping {path.name} due to error: {e}')

    print('\nFinalizing dataset...')
    if not samples:
        raise ValueError(
            "No valid full-charge samples found. Expected charging-status 1 "
            "records from below 60% SOC to at least 99% SOC, spanning the "
            "3.900-4.050 V cell-voltage interval."
        )

    voltage_maps, sequences, point_features, soh_labels, vehicle_ids = zip(*samples)
    prepared = {
        'hi_map': np.stack(voltage_maps),
        'hi_seq': np.stack(sequences),
        'hi_points': np.stack(point_features),
        'soh': np.asarray(soh_labels, dtype=np.float32),
        'soh_label_method': np.asarray('bms_soc_approximation'),
        'vehicle_id': np.asarray(vehicle_ids),
    }
    return prepared
