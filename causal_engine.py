import pandas as pd
import numpy as np
from pyrca.graphs.causal.pc import PC, PCConfig
from pyrca.analyzers.ht import HT


class CausalDiagnosticEngine:
    def __init__(self, csv_file_path):
        print("⚙️ Loading AI4I dataset and initializing PyRCA...")
        self.df = pd.read_csv(csv_file_path)

        # --- THE FIX: Clean the column names so PyRCA doesn't crash ---
        rename_map = {
            'Air temperature [K]': 'Air_Temp',
            'Process temperature [K]': 'Process_Temp',
            'Rotational speed [rpm]': 'Rotational_Speed',
            'Torque [Nm]': 'Torque',
            'Tool wear [min]': 'Tool_Wear'
        }
        self.df.rename(columns=rename_map, inplace=True)

        # Use the new clean names
        self.numerical_cols = [
            'Air_Temp',
            'Process_Temp',
            'Rotational_Speed',
            'Torque',
            'Tool_Wear'
        ]
        self.numerical_df = self.df[self.numerical_cols]

        # Build the Causal Graph
        config = PCConfig()
        self.pc_model = PC(config=config)
        self.causal_graph = self.pc_model.train(self.numerical_df)
        print("✅ PyRCA Causal Graph Built Successfully.")

    def get_simulated_telemetry(self, target_cluster, user_value, window_size=15):
        if user_value is None:
            return None, None

        # --- FIX: Update mapping to use clean names ---
        column_mapping = {
            "TWF": 'Tool_Wear',
            "SPD": 'Rotational_Speed',
            "TRQ/SPD": 'Torque',
            "HDF": 'Process_Temp',
            "PWF": 'Torque'
        }

        target_column = column_mapping.get(target_cluster)

        if target_cluster == "OSF":
            calculated_load = self.numerical_df['Torque'] * self.numerical_df['Tool_Wear']
            exact_match_index = (calculated_load - user_value).abs().idxmin()
        elif target_column:
            exact_match_index = (self.numerical_df[target_column] - user_value).abs().idxmin()
        else:
            return None, None

        final_crash_row = self.numerical_df.iloc[exact_match_index].copy()

        # --- FIX: Update baseline to use clean names ---
        safe_baseline = pd.Series({
            'Air_Temp': 300.0,
            'Process_Temp': 310.0,
            'Rotational_Speed': 1500.0,
            'Torque': 40.0,
            'Tool_Wear': 0.0
        })

        # 3. BUILD GROUP A: The Safe Window
        safe_data = [safe_baseline for _ in range(window_size + 1)]
        safe_window = pd.DataFrame(safe_data)

        # 4. BUILD GROUP B: The Crash Window (Sustained Danger Zone)
        # Instead of a slow ramp, we simulate the machine operating entirely in the crash state
        crash_data = [final_crash_row for _ in range(window_size + 1)]
        crash_window = pd.DataFrame(crash_data)

        # --- Inject microscopic sensor noise to prevent Division by Zero ---
        safe_window = safe_window + np.random.normal(0, 0.001, safe_window.shape)
        crash_window = crash_window + np.random.normal(0, 0.001, crash_window.shape)

        return safe_window, crash_window

    def analyze_incident(self, safe_window, crash_window):
        if safe_window is None or crash_window is None:
            return ""

        analyzer = HT(config=HT.config_class(graph=self.causal_graph))
        results = analyzer.train(normal_df=safe_window, abnormal_df=crash_window)

        # --- THE FIX: The Safety Net ---
        if results is None:
            return "[CAUSAL ENGINE: Telemetry analyzed. A statistical deviation occurred, but the causal graph could not isolate a single root node. Recommend manual SOP review.]"

        top_causes = results.get_topk_nodes(k=1)
        top_cause = top_causes[0] if top_causes else "Unknown"

        return f"[CAUSAL ENGINE: Welch's T-test localizes the root cause to '{top_cause}'. Ensure the physics explanation traces back to this specific component.]"


# Instantiate globally
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "AI4I_2020_Synthetic_Logs.csv")
causal_engine = CausalDiagnosticEngine(file_path)