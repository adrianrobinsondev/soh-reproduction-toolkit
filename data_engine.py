import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class EVDataProcessor:
    def __init__(self, ocv_table=None):
        self.ocv_table = ocv_table

    def extract_charging_sessions(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        sessions = []
        is_charging = df['totalcurrent'] > 1.0
        session_id = (is_charging != is_charging.shift()).cumsum()
        charging_groups = df[is_charging].groupby(session_id)
        for _, group in charging_groups:
            if len(group) > 10:
                sessions.append(group)
        return sessions

    def calculate_features(self, session: pd.DataFrame, mileage: float) -> Dict:
        v = session['totalvoltage'].values
        i = session['totalcurrent'].values
        t = (session['mintemperaturevalue'].values + session['maxtemperaturevalue'].values) / 2
        dt = session['terminaltime'].diff().fillna(0).values
        features = {
            'mileage': mileage,
            'ave_Tem': np.mean(t),
            't_min': np.min(session['mintemperaturevalue'].values),
            't_min_mean': np.mean(session['mintemperaturevalue'].values[session['mintemperaturevalue'].values <= np.percentile(session['mintemperaturevalue'].values, 10)]) if len(session) > 0 else 0
        }
        dq = (i * dt) / 3600.0
        q_series = np.cumsum(dq)
        features['mean_Q'] = np.mean(dq)
        features['median_Q'] = np.median(dq)
        features['std_Q'] = np.std(dq)
        features['delta_Q'] = q_series[-1] - q_series[0] if len(q_series) > 0 else 0
        safe_dq = np.where(dq == 0, 1e-6, dq)
        dv_dq = np.diff(v) / safe_dq[1:]
        features['mean_dV'] = np.mean(dv_dq) if len(dv_dq) > 0 else 0
        features['median_dV'] = np.median(dv_dq) if len(dv_dq) > 0 else 0
        features['std_dV'] = np.std(dv_dq) if len(dv_dq) > 0 else 0
        features['delta_dV'] = dv_dq[-1] - dv_dq[0] if len(dv_dq) > 1 else 0
        features['mean_current'] = np.mean(i)
        features['max_current'] = np.max(i)
        features['cha_end_v'] = v[-1] if len(v) > 0 else 0
        return features

    def extract_cell_sequences(self, session: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        v_cells = session['batteryvoltage'].apply(lambda x: [float(val) for val in str(x).split('~')])
        t_cells = session['probetemperatures'].apply(lambda x: [float(val) for val in str(x).split('~')])
        return np.array(v_cells.tolist()), np.array(t_cells.tolist())

    def process_dataset(self, raw_df: pd.DataFrame, mileage_map: Dict[int, float]) -> Tuple[pd.DataFrame, List[np.ndarray]]:
        sessions = self.extract_charging_sessions(raw_df)
        feature_list = []
        seq_list = []
        for idx, session in enumerate(sessions):
            mileage = mileage_map.get(idx, 0.0)
            feature_list.append(self.calculate_features(session, mileage))
            v_seq, t_seq = self.extract_cell_sequences(session)
            seq_list.append(np.hstack((v_seq, t_seq)))
        return pd.DataFrame(feature_list), seq_list

class MockEVGenerator:
    @staticmethod
    def generate_session(session_id: int, true_soh: float):
        np.random.seed(session_id)
        time = np.linspace(0, 3600, 1000)
        v = 3.2 + 1.0 * (time / 3600) + np.random.normal(0, 0.01, 1000)
        i = np.full(1000, 50.0)
        i[600:] = 50.0 * np.exp(-0.01 * (time[600:] - 3600*0.6))
        t = 25 + 10 * (time / 3600) + np.random.normal(0, 0.5, 1000)
        soc = 20 + 60 * (time / 3600)
        v_cells = ["~".join([f"{val + np.random.normal(0, 0.01):.3f}" for _ in range(100)]) for val in v]
        t_cells = ["~".join([f"{val + np.random.normal(0, 0.2):.1f}" for _ in range(100)]) for val in t]
        return pd.DataFrame({'terminaltime': time, 'totalvoltage': v, 'totalcurrent': i, 'mintemperaturevalue': t-1, 'maxtemperaturevalue': t+1, 'soc': soc, 'batteryvoltage': v_cells, 'probetemperatures': t_cells})

    @classmethod
    def generate_dataset(cls, n_sessions: int = 100):
        all_data, soh_labels, mileage_map = [], [], {}
        for i in range(n_sessions):
            true_soh = np.random.uniform(0.7, 1.0)
            soh_labels.append(true_soh)
            mileage = (1.0 - true_soh) * 100000 + np.random.normal(0, 5000)
            mileage_map[i] = max(0, mileage)
            all_data.append(cls.generate_session(i, true_soh))
        return pd.concat(all_data).reset_index(drop=True), np.array(soh_labels), mileage_map
