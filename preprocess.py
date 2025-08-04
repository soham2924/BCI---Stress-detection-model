import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base_dir = 'files'

def preprocess_edf(file_path):
    print(f"\n📂 Processing file: {file_path}")

    raw = mne.io.read_raw_edf(file_path, preload=True, stim_channel='auto')
    raw.filter(l_freq=1.0, h_freq=50.0)

    # Normalize
    raw_data = raw.get_data()
    normalized_data = (raw_data - np.mean(raw_data, axis=1, keepdims=True)) / np.std(raw_data, axis=1, keepdims=True)
    raw._data = normalized_data

    # Compute PSD and stress index
    psd = raw.compute_psd()
    psds, freqs = psd.get_data(return_freqs=True)
    alpha_power = psds[:, (freqs >= 8) & (freqs <= 13)].mean(axis=1)
    beta_power = psds[:, (freqs >= 14) & (freqs <= 30)].mean(axis=1)
    stress_index = np.mean(beta_power / (alpha_power + 1e-6))

    print("🔹 Estimated Stress Index:", round(stress_index, 3))

    return raw, stress_index

def plot_stress_index_over_time(raw, stress_threshold=None, window_sec=10, save_features=False, session_id=None, file_name=None):
    sfreq = int(raw.info['sfreq'])
    total_samples = raw.n_times
    window_size = sfreq * window_sec
    stress_indices = []
    time_stamps = []
    stress_labels = []

    all_features = []

    for start in range(0, total_samples - window_size, window_size):
        stop = start + window_size
        segment = raw.copy().crop(tmin=start / sfreq, tmax=stop / sfreq)
        psd = segment.compute_psd()
        psds, freqs = psd.get_data(return_freqs=True)
        alpha_power = psds[:, (freqs >= 8) & (freqs <= 13)].mean(axis=1)
        beta_power = psds[:, (freqs >= 14) & (freqs <= 30)].mean(axis=1)
        delta_power = psds[:, (freqs >= 1) & (freqs <= 4)].mean(axis=1)
        theta_power = psds[:, (freqs >= 4) & (freqs <= 7)].mean(axis=1)

        stress_index = np.mean(beta_power / (alpha_power + 1e-6))
        label = 1 if (stress_threshold is not None and stress_index > stress_threshold) else 0

        feature_vector = {
            'session': session_id,
            'file': file_name,
            'timestamp': start / sfreq,
            'mean_alpha': np.mean(alpha_power),
            'mean_beta': np.mean(beta_power),
            'mean_delta': np.mean(delta_power),
            'mean_theta': np.mean(theta_power),
            'beta/alpha': stress_index,
            'label': label
        }

        stress_indices.append(stress_index)
        time_stamps.append(start / sfreq)
        stress_labels.append("Stressed" if label == 1 else "Not Stressed")
        all_features.append(feature_vector)

    df = pd.DataFrame(all_features)

    if save_features:
        df.to_csv("stress_features.csv", index=False)
        print("💾 Features saved to 'stress_features.csv'")

    return df, list(zip(time_stamps, stress_indices, stress_labels))

# --- MAIN ---

# --- 1st Pass: Only preprocess and collect stress indices ---

all_raw_data = []
rest_indices = []
stress_indices = []
session_stress_data = {}
session_folders = ['S001', 'S002', 'S003', 'S004', 'S005', 'S006', 'S007', 'S008', 'S009', 'S010']

for session in session_folders:
    session_path = os.path.join(base_dir, session)
    edf_files = [f for f in os.listdir(session_path) if f.endswith('.edf')]
    session_indices = []

    for edf_file in edf_files:
        file_path = os.path.join(session_path, edf_file)
        try:
            processed_raw, stress = preprocess_edf(file_path)
            all_raw_data.append((session, edf_file, processed_raw))  # Save for 2nd pass
            session_indices.append(stress)

            # Categorize for threshold
            if any(run in edf_file for run in ['R01.edf', 'R02.edf']):
                rest_indices.append(stress)
            elif any(run in edf_file for run in ['R08.edf', 'R09.edf', 'R10.edf', 'R11.edf', 'R12.edf', 'R13.edf', 'R14.edf']):
                stress_indices.append(stress)

        except Exception as e:
            print(f"❌ Error processing {edf_file}: {e}")

    session_stress_data[session] = np.nanmean(session_indices) if session_indices else np.nan

# --- 2. Now calculate threshold after 1st pass ---
baseline_mean = np.nanmean(rest_indices)
baseline_std = np.nanstd(rest_indices)
k = 1.0

stress_threshold = baseline_mean + k * baseline_std if not np.isnan(baseline_mean) and not np.isnan(baseline_std) else None

if stress_threshold is not None:
    print(f"\n✅ Baseline Mean: {round(baseline_mean, 3)}")
    print(f"📊 Baseline Std Dev: {round(baseline_std, 3)}")
    print(f"🔻 Dynamic Threshold (k={k}): {round(stress_threshold, 3)}")
else:
    print("\n⚠️ Could not calculate threshold.")

# --- 3. 2nd Pass: Now extract features properly using threshold ---

all_combined_features = []

for session, edf_file, raw_data in all_raw_data:
    df_features, _ = plot_stress_index_over_time(
        raw_data, 
        stress_threshold=stress_threshold, 
        session_id=session, 
        file_name=edf_file
    )
    all_combined_features.append(df_features)

# --- 4. Save the extracted features ---
if all_combined_features:
    final_df = pd.concat(all_combined_features, ignore_index=True)
    final_df.to_csv("all_sessions_stress_features.csv", index=False)
    print("\n✅ All session features saved to 'all_sessions_stress_features.csv'")
else:
    print("\n⚠️ No features extracted.")

# --- 5. Plot Average Stress per Session ---
def plot_stress_index_by_session(session_data):
    sessions = list(session_data.keys())
    stress_values = list(session_data.values())

    plt.figure(figsize=(12, 6))
    plt.bar(sessions, stress_values, color='skyblue')
    plt.xlabel("Session")
    plt.ylabel("Average Stress Index (Beta/Alpha)")
    plt.title("Average Stress Index Across Sessions")
    plt.grid(axis='y')
    plt.tight_layout()
    plt.show()

print("\n📊 Average Stress Index per Session:")
for session, avg_index in session_stress_data.items():
    print(f"{session}: {round(avg_index, 3)}")

plot_stress_index_by_session(session_stress_data)
