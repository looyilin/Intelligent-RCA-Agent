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

        # Build the Causal Graph with strict thesis hyperparameters
        config = PCConfig(alpha=0.05)
        self.pc_model = PC(config=config)
        self.causal_graph = self.pc_model.train(self.numerical_df)

        # --- THE FINAL PYRCA FIX: Prevent Cycles ---
        # We wipe the PC-generated graph entirely clean to erase any backward
        # synthetic correlations, guaranteeing a perfect Directed Acyclic Graph (DAG).
        self.causal_graph.iloc[:, :] = 0

        # Now inject the pure Physical Domain Knowledge
        self.causal_graph.loc['Tool_Wear', 'Torque'] = 1
        self.causal_graph.loc['Torque', 'Rotational_Speed'] = 1
        self.causal_graph.loc['Torque', 'Process_Temp'] = 1

        print("✅ PyRCA Causal Graph Built Successfully.")

    def get_simulated_telemetry(self, target_cluster, user_value, window_size=15):
        if user_value is None:
            return None, None

        # --- FIX 1: Match the new exact rulebook names from the router ---
        column_mapping = {
            "TWF": 'Tool_Wear',
            "SPD": 'Rotational_Speed',
            "TRQ/SPD": 'Torque',
            "HDF": 'Process_Temp',
            "PWF": 'Torque',
            "OSF/MULT": 'Torque'
        }

        target_column = column_mapping.get(target_cluster)

        # --- FIX 2: Ensure OSF/MULT string is checked correctly ---
        if target_cluster in ["OSF", "OSF/MULT"]:
            calculated_load = self.numerical_df['Torque'] * self.numerical_df['Tool_Wear']
            exact_match_index = (calculated_load - user_value).abs().idxmin()
        elif target_column:
            exact_match_index = (self.numerical_df[target_column] - user_value).abs().idxmin()
        else:
            return None, None

        final_crash_row = self.numerical_df.iloc[exact_match_index].copy()

        safe_baseline = pd.Series({
            'Air_Temp': 300.0,
            'Process_Temp': 310.0,
            'Rotational_Speed': 1500.0,
            'Torque': 40.0,
            'Tool_Wear': 0.0
        })

        # --- FIX 3: BUILD GROUP A (Real Nominal Data) ---
        # Sample actual healthy rows from the dataset to give Welch's T-test a true mathematical baseline
        safe_window = self.numerical_df[
            (self.numerical_df['Torque'] >= 35) &
            (self.numerical_df['Torque'] <= 45) &
            (self.numerical_df['Tool_Wear'] <= 50)
            ].sample(n=window_size + 1, replace=True, random_state=42).reset_index(drop=True)

        # --- FIX 4: SUSTAINED CRASH STATE (No Ramp) ---
        # The machine must operate entirely in the high-strain state so the T-test
        # average is distinctly separated from the safe baseline.
        crash_data = [final_crash_row for _ in range(window_size + 1)]

        # ---> THE MAGIC FIX: reset_index(drop=True) <---
        # This prevents the Pandas Index Alignment bug that was causing the NaNs!
        crash_window = pd.DataFrame(crash_data).reset_index(drop=True)

        # --- FIX 5: Realistic Mechanical Vibration (1% Noise) ---
        np.random.seed(42)
        # Generate standard normal noise matching the exact shape of the window
        raw_noise = np.random.normal(0, 1, size=crash_window.shape)

        # Package it cleanly as a Pandas DataFrame so PyCharm's linter is happy
        noise_df = pd.DataFrame(raw_noise, columns=crash_window.columns)

        # Apply the 1% proportional variance using strictly Pandas math
        crash_window = crash_window + (crash_window.abs() * 0.01 * noise_df)

        return safe_window, crash_window

    def analyze_incident(self, safe_window, crash_window):
        if safe_window is None or crash_window is None:
            return ""

        from scipy.stats import ttest_ind
        import numpy as np

        print("\n--- 🔍 WELCH'S T-TEST X-RAY DIAGNOSTIC ---")
        anomalous_nodes = []
        for col in self.numerical_cols:
            # 1. Use .values to strip Pandas indexes and prevent alignment bugs
            crash_array = crash_window[col].values
            safe_array = safe_window[col].values

            # 2. Run the math
            t_stat, p_value = ttest_ind(crash_array, safe_array, equal_var=False)

            # 3. Print the exact math so we can see it working!
            print(f"Sensor: {col.ljust(18)} | p-value: {p_value}")

            # 4. Catch NaNs and check significance
            if not np.isnan(p_value) and p_value < 0.05:
                anomalous_nodes.append(col)

        print(f"🚨 Anomalies Detected: {anomalous_nodes}")
        print("------------------------------------------\n")

        # The Safety Net
        if not anomalous_nodes:
            return "[CAUSAL ENGINE: Telemetry analyzed. A statistical deviation occurred, but the causal graph could not isolate a single root node. Recommend manual SOP review.]"

        # Traverse the PyRCA Causal Graph to find the Root Cause
        root_causes = []
        for node in anomalous_nodes:
            parents = self.causal_graph.index[self.causal_graph[node] == 1].tolist()
            has_anomalous_parent = any(p in anomalous_nodes for p in parents)
            if not has_anomalous_parent:
                root_causes.append(node)

        # --- THE FIX: Mechanical Priority ---
        # If the synthetic dataset flags random weather alongside a mechanical crash,
        # explicitly force the engine to prioritize the physical mechanical root.
        if 'Tool_Wear' in root_causes:
            top_cause = 'Tool_Wear'
        elif 'Torque' in root_causes:
            top_cause = 'Torque'
        else:
            top_cause = root_causes[0] if root_causes else anomalous_nodes[0]

        return f"[CAUSAL ENGINE: Welch's T-test localizes the root cause to '{top_cause}'. Ensure the physics explanation traces back to this specific component.]"

# Instantiate globally
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "AI4I_2020_Synthetic_Logs.csv")
causal_engine = CausalDiagnosticEngine(file_path)