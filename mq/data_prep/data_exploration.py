"""
Author: Lynn Ye
Created on: 2026/3/11
Brief:
"""
import math
import pickle
import pickle as pkl
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pretty_midi
import seaborn as sns
from sklearn.cluster import KMeans
from tqdm import tqdm

from mq.config import OUT_DIR
from mq.util.logger import cllog
from mq.util.midi import note_seq_to_midi, midi_to_note_seq


# random.seed(RD_SEED)
# np.random.seed(RD_SEED)


def stats_token_length(metacsv, max_time, split='train'):
    """
    This function uses pretty midi - which ignores notes duration=0
    - however, in our dataset, midi files are parsed using Partitura (because annotation is from Partitura)
    - beware of this!
    """
    meta = pd.read_csv(metacsv)
    data = meta[meta['split'] == split]
    assert len(data) != 0

    # Stats note count within max time, windowed by max_time
    results = []
    for midi_path in tqdm(data['midi_path'], total=len(data)):
        try:
            pm = pretty_midi.PrettyMIDI(midi_path)
            notes = sorted([n.start for inst in pm.instruments for n in inst.notes])
            if not notes:
                continue

            notes = np.array(notes)
            notes -= notes[0]

            num_windows = int(np.ceil(notes[-1] / max_time))
            if num_windows == 0:
                counts = [len(notes)]
            else:
                bins = np.arange(0, (num_windows + 1) * max_time, max_time)
                counts, _ = np.histogram(notes, bins=bins)

            # Pair each window count with its source path
            for c in counts:
                results.append((c, midi_path))

        except Exception as e:
            print(f"Error processing {midi_path}: {e}")

        # Create DataFrame for easier analysis
    df_results = pd.DataFrame(results, columns=['note_count', 'path'])

    # Print Stats
    print(f"--- Stats for {split} split (Window: {max_time}s) ---")
    print(df_results['note_count'].describe(percentiles=[.25, .5, .75, .9]))

    # Find the path with the maximum notes
    max_row = df_results.loc[df_results['note_count'].idxmax()]
    print(f"\nMax Density Found:")
    print(f"Notes: {max_row['note_count']}")
    print(f"Path:  {max_row['path']}")

    return df_results


def stats_duration(metacsv, split='train'):
    """
    Stats for note durations (col index 2 in note_seq).
    Tracks mean, max, min, and quantiles.
    """
    meta = pd.read_csv(metacsv)
    data = meta[meta['split'] == split]
    assert len(data) != 0

    all_durations = []
    path_extremes = {"max_dur": 0, "max_path": "", "min_dur": float('inf'), "min_path": ""}

    for _, row in tqdm(data.iterrows(), total=len(data)):
        midi_path = row['midi_path']

        try:
            # Using your provided extraction logic to get the feature matrix
            # Feature: [pitch, onset_s, duration_s, velocity]
            features = midi_to_note_seq(midi_path)

            if len(features) == 0:
                continue

            durations = features[:, 2]  # Column 2 is duration_s
            all_durations.extend(durations)

            # Track local extremes for debugging/sanity check
            local_max = np.max(durations)
            local_min = np.min(durations)

            if local_max > path_extremes["max_dur"]:
                path_extremes["max_dur"] = local_max
                path_extremes["max_path"] = midi_path

            if local_min < path_extremes["min_dur"]:
                path_extremes["min_dur"] = local_min
                path_extremes["min_path"] = midi_path

        except Exception as e:
            print(f"Error processing {midi_path}: {e}")

    # Convert to Series for statistical analysis
    dur_series = pd.Series(all_durations)

    print(f"\n--- Duration Stats for {split} split ---")
    print(dur_series.describe(percentiles=[.05, .25, .5, .75, .9, .95, .99]))

    print(f"\nExtreme Examples:")
    print(f"Shortest Note: {path_extremes['min_dur']:.4f}s in {path_extremes['min_path']}")
    print(f"Longest Note:  {path_extremes['max_dur']:.4f}s in {path_extremes['max_path']}")

    return dur_series


def stats_time_signature(metacsv, check_timesig=(1, 4)):
    """
    Loop through all MIDI files in the training data, check annotation
    :param metacsv:
    :return:
    """
    meta = pd.read_csv(metacsv)
    splits = ['train', 'validation', 'test']

    time_sigs = []
    for split in splits:
        data = meta[meta['split'] == split]
        time_sigs_per_split = set()
        for i, row in tqdm(data.iterrows(), total=len(data)):
            annot_data = pkl.load(open(row['annot_path'], 'rb'))
            # filter interpolated annotations
            clean_annot_data = annot_data[annot_data[:, -1] == 0]
            ts = map(tuple, clean_annot_data[:, 3:5])
            piece_time_sigs = set(ts)
            if check_timesig in piece_time_sigs:
                print(check_timesig, ': ', row['midi_path'])
            time_sigs_per_split.update(piece_time_sigs)
        time_sigs.append(time_sigs_per_split)

    all_timesigs = set()
    for i, split in enumerate(splits):
        print(f"Split: {split}, time signatures: {time_sigs[i]}")
        all_timesigs.update(time_sigs[i])

    print("All time signatures:", all_timesigs)


def stats_acpas_perf_information(multbp_data_path):
    # split = ['train', 'validation', 'test']
    split = ['test']
    complete_iois = []
    complete_log_iois = []
    complete_log_ioi_ratios = []
    complete_durs = []
    complete_vels = []
    for s in split:
        data = pickle.load(open(f'{multbp_data_path}/{s}.pkl', 'rb'))
        for i in tqdm(range(len(data))):
            perf_feats = data[i][0]
            all_iois = np.diff(perf_feats[:, 1], prepend=perf_feats[0, 1])
            all_log_ioi = np.log1p(all_iois)
            all_log_ioi_ratio = np.diff(all_log_ioi, prepend=all_log_ioi[0])
            # Reversed ioi is just flipping the sign + an additional 0 at the end.
            # we don't want extra vocab on negative values, so it becomes almost the same values as all iois

            all_durs = perf_feats[:, 2]
            all_vels = perf_feats[:, 3]

            complete_iois.extend(all_iois)
            complete_log_iois.extend(all_log_ioi)
            complete_log_ioi_ratios.extend(all_log_ioi_ratio)
            complete_durs.extend(all_durs)
            complete_vels.extend(all_vels)
            # break
        # break
    df = pd.DataFrame({
        "ioi": complete_iois,
        "log_ioi": complete_log_iois,
        "log_ioi_ratio": complete_log_ioi_ratios,
        "dur": complete_durs,
        "vel": complete_vels
    })
    df.to_csv(OUT_DIR + '/stats/test_perf_stats.csv')
    pass


def get_quantization_report(df, threshold_s=5):
    series = df['ioi']

    # 1. Define Bins
    cllog.warn("Now linear bin is in ms unit fix this")
    strategies = {
        "Linear (10ms)": np.arange(0, threshold_s + 1, 10),
        "Log (128 bins)": np.unique(np.geomspace(1, threshold_s, num=128).round(2)),
        "K-Means (128)": np.sort(
            KMeans(n_clusters=128, n_init=10).fit(df[df['ioi'] <= threshold_s][['ioi']]).cluster_centers_.flatten())
    }

    results = []
    for name, bins in strategies.items():
        # Quantize & Reconstruct
        capped = np.minimum(series, threshold_s)
        indices = np.digitize(capped, bins, right=True)
        recon = np.array([bins[i - 1] if 0 < i < len(bins) else threshold_s for i in indices])

        # Calculate Metrics
        abs_err = np.abs(series - recon)
        results.append({
            "Method": name,
            "Tokens": len(np.unique(indices)),
            "MAE": np.mean(abs_err),
            "MedAE": np.median(abs_err),
            "MAPE (%)": np.mean(abs_err / (series + 1e-9)) * 100
        })

    return pd.DataFrame(results)


def plot_ioi_analysis(df, threshold=5):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Zoomed Bulk
    sns.histplot(df[df['ioi'] <= threshold]['ioi'], bins=50, ax=axes[0, 0], kde=True)
    axes[0, 0].set_title(f"IOI Bulk (up to {threshold}s)")

    # Log Distribution
    sns.histplot(df['log_ioi'], bins=50, ax=axes[0, 1], color='orange', kde=True)
    axes[0, 1].set_title("Log IOI (Entire Range)")

    # Ratios
    sns.histplot(df['log_ioi_ratio'], bins=50, ax=axes[1, 0], color='green', kde=True)
    axes[1, 0].set_title("Log IOI Ratios (Symmetry)")

    # Outliers Boxplot
    sns.boxplot(x=df['ioi'], ax=axes[1, 1])
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_title("IOI Spread (Log Scale)")

    plt.tight_layout()
    plt.show()


def do_acpas_perf_stats():
    data_path = OUT_DIR + '/bp-acpas/multbp'
    stats_acpas_perf_information(data_path)


def print_ioi_statistics(df, col_name='ioi', threshold_s=5):
    """
    Prints detailed distribution stats for real IOI data.
    """
    series = df[col_name]

    # Custom percentiles to analyze the 'dense dots' (tail)
    stats = series.describe(percentiles=[.25, .5, .75, .9, .95, .99])

    # Outlier Analysis
    total_count = len(series)
    outliers = series[series > threshold_s]
    outlier_count = len(outliers)
    outlier_pct = (outlier_count / total_count) * 100

    print(f"=== {col_name.upper()} DISTRIBUTION SUMMARY ===")
    print(stats)
    print(f"\n--- Outlier Analysis ( > {threshold_s}s ) ---")
    print(f"Count of outliers: {outlier_count}")
    print(f"Percentage of data in tail: {outlier_pct:.2f}%")
    print(f"Max value in tail: {series.max():.2f}s")

    # Interquartile Range (The 'Rectangle' in your boxplot)
    iqr = stats['75%'] - stats['25%']
    print(f"\n--- Boxplot Dimensions ---")
    print(f"Width of Box (IQR): {iqr:.2f}s")
    print(f"Range of Box: [{stats['25%']:.2f}, {stats['75%']:.2f}]")
    print("=" * 40)


def check_log_resolution(bin_width, test_points=(0.01, 0.1, 0.5, 1)):
    print(f"With Log-Bin Width: {bin_width}")
    for sec in test_points:
        log_val = np.log1p(sec)
        # What is the physical difference of adding one bin width?
        recon_plus = np.expm1(log_val + bin_width)
        diff = recon_plus - sec
        print(f"At {sec:>4}sec, one bin = +{diff:.4f}sec")


def kmeans_ratio(df, col_name='log_ioi', vocab_size=128):
    kmeans = KMeans(n_clusters=vocab_size, n_init=10).fit(df[['log_ioi']])
    bins = np.sort(kmeans.cluster_centers_.flatten())
    print(bins)


def stat_ioi_percent(df, sec_thres_range=np.linspace(0.1, 1.0, 100), over_thres=3):
    """
    Calculate percentage of IOIs below thresholds and plot them.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing an 'ioi' column (in seconds).
    sec_thres_range : iterable of float
        Threshold values in seconds. Example: np.linspace(0.001, 0.02, 10)
    """

    if sec_thres_range is None:
        sec_thres_range = np.linspace(0.001, 0.02, 10)

    percents = []
    over_thres_vals = []

    for th in sec_thres_range:
        pct = (df['ioi'] < th).mean() * 100
        percents.append(pct)
    over_thres_vals.append((df[df['ioi'] > over_thres]['ioi'].values.tolist()))
    over_thres_vals = np.array(over_thres_vals)
    # Print values
    for th, pct in zip(sec_thres_range, percents):
        print(f"{pct:.2f}% of IOI < {th * 1000:.1f} ms")
    print("over thres:", over_thres_vals)
    print("over thres mean:", over_thres_vals.mean())
    print("over thres min:", over_thres_vals.min())
    print("over thres max:", over_thres_vals.max())
    print("over thres median:", np.median(over_thres_vals))
    # Plot
    # plt.figure()
    # plt.bar([th * 1000 for th in sec_thres_range], percents)
    # plt.xlabel("Threshold (ms)")
    # plt.ylabel("Percent of IOI below threshold")
    # plt.title("% notes below IOI threshold")
    # plt.show()


def plot_jitter_scaling(k_values, interval_range=(0.01, 2.0), sample_k_val=0.02):
    # 1. Setup intervals from 10ms to 2.0s
    intervals = np.linspace(interval_range[0], interval_range[1], 500)

    # 2. Plotting curves for each k
    for k in k_values:
        # Calculate sigma: k * sqrt(dt)
        sigma_ms = (k * np.sqrt(intervals)) * 1000  # convert to milliseconds
        plt.plot(intervals, sigma_ms, label=f'k = {k}', linewidth=2.5)

    # 3. Add Human Perception Thresholds for context
    plt.axhline(y=20, color='green', linestyle='--', alpha=0.6, label='Subtle (20ms)')
    plt.axhline(y=50, color='orange', linestyle='--', alpha=0.6, label='Loose (50ms)')

    # 4. Add some simulated jitter points for k=0.05 to show the "spread"
    test_pts = [0.1, 0.5, 1.0, 1.5]
    for pt in test_pts:
        sigma_at_pt = sample_k_val * np.sqrt(pt)
        # Generate 100 random jitter samples at this specific interval
        samples_ms = np.random.normal(0, sigma_at_pt, 100) * 1000
        plt.scatter([pt] * 100, samples_ms, alpha=0.15, color='gray', s=5)

    plt.title('Dynamic Jitter Deviation ($\sigma$) vs. Interval Duration ($\Delta t$)')
    plt.xlabel('Interval Duration (seconds)')
    plt.ylabel('Jitter Magnitude (ms)')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


def check_abs_windowed_note_count(multbp_data_path, win_len=256, max_time=10):
    """
    Given a window length and max time, randomly sample a window from the MIDI given constraint:
    - max 256 notes
    - max_time = 10

    stats:
    - the number of notes per window, hence non-pad token count for encoder
    - downbeat cycles
    """
    split = ['train', 'validation', 'test']
    all_counts = []
    for s in split:
        data = pickle.load(open(f'{multbp_data_path}/{s}.pkl', 'rb'))
        for i in tqdm(range(len(data))):
            perf_feats = data[i][0]
            start_idx = random.randint(0, max(0, len(perf_feats) - win_len))
            end_idx = min(start_idx + win_len, len(perf_feats))
            onset_times = perf_feats[start_idx:end_idx, 1]
            relative_onsets = onset_times - onset_times[0]
            time_mask = relative_onsets < max_time
            actual_count = np.sum(time_mask)
            all_counts.append(actual_count)
    all_counts = np.array(all_counts)
    print(f"====Max Time {max_time}=====")
    print(f"Mean: {all_counts.mean():.3f}")
    print(f"Min: {all_counts.min()}")
    print(f"Max: {all_counts.max()}")
    print(f"Median: {np.median(all_counts)}")
    print(f"Std: {np.std(all_counts)}")
    return all_counts


def log1p_bins(start_t, end_t, n_bin, multiplier=1.0):
    """
    Generate logarithmically spaced bins using log1p, suitable for IOI tokenization.

    Returns:
        bin_edges: array of bin edges (scaled by multiplier)
        bin_widths: array of widths for each bin
    """
    internal_end = (end_t - start_t) / multiplier
    internal_start = 0.0

    delta_log = (math.log1p(internal_end) - math.log1p(internal_start)) / n_bin

    # Bin edges in original time scale
    bin_edges = np.array([math.exp(math.log1p(internal_start) + i * delta_log) - 1
                          for i in range(n_bin + 1)])

    # Apply multiplier scaling to bring it to real-world seconds
    bin_edges *= multiplier
    bin_widths = np.diff(bin_edges)

    return bin_edges, bin_widths


def stats_ioi_ratio(df):
    col = df['log_ioi_ratio'].dropna()

    plt.hist(np.tanh(col), bins=100)
    plt.title('Histogram of log_ioi_ratio')
    plt.xlabel('log_ioi_ratio')
    plt.ylabel('Count')
    plt.show()


def main():
    meta_path = '/Users/kurono/Documents/code/mbt+/output/bp-data/metadata.csv'
    df = pd.read_csv('/Users/kurono/Documents/code/mbt+/output/stats/perf_stats.csv')
    # stats_ioi_ratio(df)
    stats_duration(meta_path, 'train')
    # stats_token_length(meta_path,
    #                    max_time=10)
    # stats_time_signature(meta_path, check_timesig=(1, 2))
    # do_acpas_perf_stats()

    # check_abs_windowed_note_count(OUT_DIR + '/bp-acpas/multbp',
    #                               win_len=256, max_time=10)

    # plot_ioi_analysis(df)
    # print_ioi_statistics(df, col_name='log_ioi')
    # check_log_resolution(0.01)
    # kmeans_ratio(df)

    # stat_ioi_percent(df, over_thres=6)
    # plot_jitter_scaling([0.01, 0.02, 0.035, 0.05, 0.07], sample_k_val=0.02)

    # edges, widths = log1p_bins(0, 10, 255, multiplier=0.5)
    # for i, (e, w) in enumerate(zip(edges[:-1], widths)):
    #     print(f"Bin {i}: start={e:.4f}, \t width={w * 1000:.2f}ms, pct={w / e:.3f}")
    print("Hello, world!")


if __name__ == "__main__":
    main()
