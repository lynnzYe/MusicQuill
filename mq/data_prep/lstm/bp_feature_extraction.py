"""
Author: Lynn Ye
Created on: 2026/3/11
Brief: 
"""
import bisect

import numpy as np
import pretty_midi as pm

from mq.data_prep.lstm.bp_rules import TACTUS_MAP, ts_to_n_tactus
from mq.data_prep.nasap.parse_beat_phase_data import AN_PID, AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_MID
from mq.util.logger import cllog
from mq.util.midi import extract_annot_note_seq, midi_to_note_seq

tolerance = 0.07


def quantized_bp_extractor(row):
    return quantized_bp_extraction(row['midi_path'], row['annot_path'])


def quantized_acpas_extractor(row, tactus_resolution=12, nbin_per_tactus=24):
    if row['source'] == 'nASAP':
        feat, label = quantized_bp_extraction(row['midi_path'], row['annot_path'],
                                              tactus_resolution=tactus_resolution, nbin_per_tactus=nbin_per_tactus)
    else:
        feat, label = quantized_acpas_bp_extraction(row['midi_path'],
                                                    tactus_resolution=tactus_resolution,
                                                    nbin_per_tactus=nbin_per_tactus)
    return feat, label


def quantized_bp_extraction(midi_path, annot_path, tactus_resolution=12, nbin_per_tactus=24,
                            tactus_quant_err_thres=1e-6):
    """
    Considering 5 tactus will cause LCM to be 60. Maybe ignore 5/4 for now esp. limited data
    - The model can still handle 5/4, just not perfectly quantized

    :param tactus_resolution: LCM(2,3,4) = 12, LCM(2,3,4,5) = 60
    :param nbin_per_tactus: 24 (End-to-end Piano Performance-MIDI to Score Conversion with Transformers)
    :return:
    """
    annot_seq = extract_annot_note_seq(midi_path, annot_path,
                                       keep_annot_indices=(AN_PID, AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_MID))

    processed_features = []
    labels = []

    count_quant_err_idx = []
    quant_errs = []
    for i, note in enumerate(annot_seq):
        onset_percent = note[5]

        # 1. Determine the number of beats (tactus) in this measure
        n_bins = tactus_resolution * nbin_per_tactus

        # 2. Quantize according to n bins
        bin_idx = int(round(onset_percent * n_bins)) % n_bins

        # Check quantization error - should be tiny except for irregular tuplets
        phase_quant_err = abs(onset_percent - bin_idx / n_bins)
        if phase_quant_err > tactus_quant_err_thres:
            count_quant_err_idx.append(i)
            quant_errs.append(phase_quant_err)

        # We also want to add a beat label for multitask learning.
        num_tactus = ts_to_n_tactus(note[6], note[7])
        if num_tactus is None:
            raise Exception(f"Unknown time signature: {note[6]}/{note[7]}. Consider breaking the midi?")

        beat_raw = onset_percent * num_tactus
        beat_index = int(np.floor(beat_raw))
        beat_index = min(beat_index, num_tactus - 1)
        intra_beat_phase = beat_raw - beat_index
        phase_bin = int(np.round(intra_beat_phase * nbin_per_tactus))
        if phase_bin == nbin_per_tactus:
            phase_bin = 0
            beat_index += 1
            if beat_index >= num_tactus:
                cllog.warn("Weird onset percent driving beat index to next measure", onset_percent, midi_path)

        # Finally sanity check make sure we did not mess up.
        nbins_per_multbp_tactus = n_bins / num_tactus
        at_n_beat = round(bin_idx / nbins_per_multbp_tactus)

        # deviation upper bound = 1 bin error * corresponding span in n_bins.
        deviation = 1 / nbin_per_tactus * nbins_per_multbp_tactus

        if phase_bin == 0:  # -> at a tactus, should be around n * beat_bin
            # Deviation should be upper bounded by 1 * num_tactus (1 bin deviation within tactus, accumulated n times)
            assert abs(at_n_beat * nbins_per_multbp_tactus - bin_idx) <= deviation, midi_path  # At most 1 bin deviation
        else:
            assert abs(at_n_beat - (bin_idx / nbins_per_multbp_tactus)) > 0.01 or abs(
                at_n_beat * nbins_per_multbp_tactus - bin_idx) > deviation, midi_path  # Must be bigger than 1 bin deviation

        # Select features plus optional downbeat hint
        new_row = list(note[[0, 1, 2, 3]]) + [int(bin_idx == 0)]
        processed_features.append(new_row)
        labels.append([bin_idx, int(phase_bin) == 0])

    return np.array(processed_features), np.array(labels)


def quantized_acpas_bp_extraction(midi_path, tactus_resolution=12, nbin_per_tactus=24, onset_shift_epsilon=1e-4,
                                  tick_tolerance=5):
    """
    Parse acpas dataset (excluding nasap) to quantized
    """
    midi_data = pm.PrettyMIDI(str(midi_path))
    # resolution is ticks per quarter note (e.g., 480)
    ppq = midi_data.resolution
    note_sequence = midi_to_note_seq(midi_path)

    # 1. Get downbeats in ticks
    # We convert seconds to ticks to get a perfectly linear musical grid
    downbeats_sec = midi_data.get_downbeats()
    downbeats_tick = [midi_data.time_to_tick(t) for t in downbeats_sec]
    all_beats_tick = [midi_data.time_to_tick(t) for t in midi_data.get_beats()]

    ts_changes = sorted(midi_data.time_signature_changes, key=lambda x: x.time)

    all_segments = []
    all_labels = []
    temp_notes, temp_labels = [], []

    for i, ts in enumerate(ts_changes):
        start_time = ts.time
        end_time = ts_changes[i + 1].time if i < len(ts_changes) - 1 else midi_data.get_end_time()

        n_tactus = ts_to_n_tactus(ts.numerator, ts.denominator)
        is_valid = n_tactus is not None
        # In theory this can encode any time signature just with some quantization error
        # For fair comparison we use the same setup as multbp's

        if is_valid:
            mask = (note_sequence[:, 1] + onset_shift_epsilon >= start_time) & (
                    note_sequence[:, 1] + onset_shift_epsilon < end_time)
            seg_notes = note_sequence[mask]

            for note in seg_notes:
                # Convert onset to tick (this is the "Logic Grid" position)
                onset_tick = midi_data.time_to_tick(note[1] + onset_shift_epsilon)

                # Find the measure boundaries in ticks
                idx = bisect.bisect_right(downbeats_tick, onset_tick) - 1
                idx = max(0, min(idx, len(downbeats_tick) - 2))

                db_start_tick = downbeats_tick[idx]
                db_end_tick = downbeats_tick[idx + 1]

                # Length of measure in ticks (constant regardless of tempo)
                measure_ticks = db_end_tick - db_start_tick

                # 2. Percentage in measure [0.0, 1.0]
                # This is now immune to tempo changes inside the measure
                rel_pos_pct = (onset_tick - db_start_tick) / measure_ticks

                # 3. Quantize to nbins
                quant_bin = int(round(rel_pos_pct * tactus_resolution * nbin_per_tactus)) % (
                        tactus_resolution * nbin_per_tactus)

                # 4. Additionally provide beat label (from bin information can only know downbeat)
                float_tactus_pos = rel_pos_pct * n_tactus
                tactus_idx = min(int(np.floor(float_tactus_pos)), n_tactus - 1)
                phase_in_tactus = float_tactus_pos - tactus_idx
                tatum_bin = int(round(phase_in_tactus * nbin_per_tactus)) % nbin_per_tactus

                temp_notes.append(note)
                temp_labels.append([quant_bin, int(tatum_bin == 0)])

        # Break/Save segment logic
        if not is_valid or i == len(ts_changes) - 1:
            if temp_notes:
                final_notes = np.array(temp_notes)
                if len(final_notes) >= 10 and final_notes[-1, 1] - final_notes[0, 1] > 5:
                    all_segments.append(final_notes)
                    all_labels.append(np.array(temp_labels))
            temp_notes, temp_labels = [], []

    assert len(all_segments) == len(all_labels)
    # Concat downbeat guidance to features
    for i in range(len(all_segments)):
        dbt_guide = np.array(all_labels[i][:, 0] == 0).astype(int)
        all_segments[i] = np.concatenate([all_segments[i], dbt_guide.reshape(-1, 1)], axis=1)

    return all_segments, all_labels


def multilevel_bp_extractor(row):
    feat, label, stats = multilevel_bp_extraction(row['midi_path'], row['annot_path'])
    return feat, label


def multilevel_bp_extraction(midi_path, annot_path, max_tactus=5, nbin_per_tactus=24, tactus_quant_err_thres=1e-10,
                             log_bp_error=True):
    """
    Produce one additional feature, two labels
    - feature:
        - [pitch, onset, duration, velocity, is_downbeat]
        - downbeat guidance - e.g. scheduled with decaying keep prob in training step
    - label:
        1. tactus: beat interval current onset belongs to
        2. tatum: position within the interval

    :param midi_path: usually just metadata.row['midi_path']
    :param annot_path: ..
    :param max_tactus: max number of dominant "pulses" in a measure. e.g. 6/4 -> 2, 5/4 -> 5, 4/4 -> 4, 12/8 -> 4
    :param nbin_per_tactus: "tatum", or the min quantization level for a pair of tactus(s?)
    :param tactus_quant_err_thres: sanity check
            - err above this value will be considered anomaly, i.e. something not quantizable by 24 bins
            - 1e-15: floating point calculation error
            - 1e-10: a bit more tolerance
            - 2e-2: ± 1/2 bin error (1/24/2 ~= 0.02083333) - max possible quantization error
    :param log_bp_error: whether to print error message

    Failure cases:
    1. ornaments/trills/cadenza - may ± 1/2 bin error
        trill can be a big issue - might want to skip them? although they also carry some time information.
    2. Score error @ Islamey, Chopin Barcarolle m.110 wrong extended measure
    3. Quantization error: Beethoven Sonata No. 30 - m.13 64th note, Schubert Wanderer Fantasy CM (why? Schubert, why?)
    4. Tuples, Prelude Op32-5 quintuplets.
    5. Time signature problem -> 1.2. repeat writes 1/8 + 7/8 (Schubert 142-3 Bbm passage)

    :return: tuple(feature, label)
    """
    annot_seq = extract_annot_note_seq(midi_path, annot_path,
                                       keep_annot_indices=(AN_PID, AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_MID))

    processed_features = []
    labels = []

    count_quant_err_idx = []
    quant_errs = []
    for i, note in enumerate(annot_seq):
        onset_percent = note[5]

        # 1. Determine the number of beats (tactus) in this measure
        num_tactus = ts_to_n_tactus(note[6], note[7])
        if num_tactus is None:
            cllog.warn(f"Unknown time signature: {note[6]}/{note[7]}. Consider breaking the midi?")
            continue
        assert num_tactus <= max_tactus

        # 2. Identify the Tactus Interval - E.g. in 4/4, 0.26 becomes beat index 1 (the second beat)
        beat_raw = onset_percent * num_tactus
        beat_index = int(np.floor(beat_raw))

        # Clip index
        beat_index = min(beat_index, num_tactus - 1)

        # 3. Identify the phase within two tactus
        # We take the remainder of the beat_raw and quantize it by nbin_per_tactus
        intra_beat_phase = beat_raw - beat_index
        phase_bin = int(np.round(intra_beat_phase * nbin_per_tactus))
        if phase_bin == nbin_per_tactus:
            phase_bin = 0
            beat_index += 1
            if beat_index >= num_tactus:
                # cllog.warn("Weird onset percent driving beat index to next measure", onset_percent, midi_path)
                beat_index = min(beat_index, num_tactus - 1)

        # Check quantization error - should be tiny except for irregular tuplets
        phase_quant_err = intra_beat_phase - phase_bin * 1 / nbin_per_tactus
        if phase_quant_err > tactus_quant_err_thres:
            count_quant_err_idx.append(i)
            quant_errs.append(phase_quant_err)

        # Ensure the phase bin stays within [0, nbin_per_tactus - 1]
        phase_bin = min(max(0, phase_bin), nbin_per_tactus - 1)

        # Select features plus optionally downbeat hint
        new_row = list(note[[0, 1, 2, 3]]) + [np.logical_and(beat_index == 0, phase_bin == 0).astype(int)]
        processed_features.append(new_row)
        labels.append([beat_index, phase_bin])

    quant_err_pct = len(count_quant_err_idx) / len(annot_seq)

    qmax = np.max(quant_errs) if count_quant_err_idx else 0
    qmean = np.mean(quant_errs) if count_quant_err_idx else 0
    total = np.sum(quant_errs) if count_quant_err_idx else 0
    if log_bp_error and count_quant_err_idx:
        if quant_err_pct >= 0.1:
            # cllog.debug("Quantization error:", len(count_quant_err_idx) / len(annot_seq), 'indices',
            #             midi_path)
            # elif total < 0.08 or qmean < 0.01 or qmax < 0.02:
            # cllog.warn("Quantization error:", len(count_quant_err_idx) / len(annot_seq), 'indices',
            #            midi_path, 'err stats (max, mean, median):', qmax, qmean,
            #            np.median(quant_errs))
            # pass
            # elif qmean >= 0.01:
            #     cllog.error("Quantization error:", len(count_quant_err_idx) / len(annot_seq), 'indices', midi_path,
            #                 'err stats (max, mean, median):', qmax, qmean,
            #                 np.median(quant_errs))
            # else:
            cllog.debug("Quantization error:", len(count_quant_err_idx) / len(annot_seq), 'indices', midi_path,
                        'err stats (max, mean, median, sum):', qmax, qmean,
                        np.median(quant_errs), total)
            pass

    return np.array(processed_features), np.array(labels), (qmean, qmax, total)


def acpas_mult_bp_extraction(midi_path, max_tactus=5, nbin_per_tactus=24, onset_shift_epsilon=1e-4):
    midi_data = pm.PrettyMIDI(str(midi_path))
    # resolution is ticks per quarter note (e.g., 480)
    ppq = midi_data.resolution
    note_sequence = midi_to_note_seq(midi_path)

    # 1. Get downbeats in ticks
    # We convert seconds to ticks to get a perfectly linear musical grid
    downbeats_sec = midi_data.get_downbeats()
    downbeats_tick = [midi_data.time_to_tick(t) for t in downbeats_sec]

    ts_changes = sorted(midi_data.time_signature_changes, key=lambda x: x.time)

    all_segments = []
    all_labels = []
    temp_notes, temp_labels = [], []

    for i, ts in enumerate(ts_changes):
        start_time = ts.time
        end_time = ts_changes[i + 1].time if i < len(ts_changes) - 1 else midi_data.get_end_time()

        n_tactus = ts_to_n_tactus(ts.numerator, ts.denominator)
        is_valid = n_tactus is not None and n_tactus <= max_tactus

        if is_valid:
            mask = (note_sequence[:, 1] + onset_shift_epsilon >= start_time) & (
                    note_sequence[:, 1] + onset_shift_epsilon < end_time)
            seg_notes = note_sequence[mask]

            for note in seg_notes:
                # Convert onset to tick (this is the "Logic Grid" position)
                onset_tick = midi_data.time_to_tick(note[1] + onset_shift_epsilon)

                # Find the measure boundaries in ticks
                idx = bisect.bisect_right(downbeats_tick, onset_tick) - 1
                idx = max(0, min(idx, len(downbeats_tick) - 2))

                db_start_tick = downbeats_tick[idx]
                db_end_tick = downbeats_tick[idx + 1]

                # Length of measure in ticks (constant regardless of tempo)
                measure_ticks = db_end_tick - db_start_tick

                # 2. Percentage in measure [0.0, 1.0]
                # This is now immune to tempo changes inside the measure
                rel_pos_pct = (onset_tick - db_start_tick) / measure_ticks

                # 3. Quantize to Tactus and Tatum
                float_tactus_pos = rel_pos_pct * n_tactus
                tactus_idx = min(int(np.floor(float_tactus_pos)), n_tactus - 1)

                # Fractional part within the tactus
                phase_in_tactus = float_tactus_pos - tactus_idx
                tatum_bin = int(round(phase_in_tactus * nbin_per_tactus)) % nbin_per_tactus

                temp_notes.append(note)
                temp_labels.append([tactus_idx, tatum_bin])

        # Break/Save segment logic (case we encountered invalid meter in the middle: we drop this part use the two sides
        if not is_valid or i == len(ts_changes) - 1:
            if temp_notes:
                final_notes = np.array(temp_notes)
                if len(final_notes) >= 10 and final_notes[-1, 1] - final_notes[0, 1] > 5:
                    all_segments.append(final_notes)
                    all_labels.append(np.array(temp_labels))
            temp_notes, temp_labels = [], []
    assert len(all_segments) == len(all_labels)
    # Concat downbeat guidance to features
    for i in range(len(all_segments)):
        dbt_guide = np.logical_and(all_labels[i][:, 0] == 0, all_labels[i][:, 1] == 0).astype(int)
        all_segments[i] = np.concatenate([all_segments[i], dbt_guide.reshape(-1, 1)], axis=1)

    return all_segments, all_labels


def multbp_acpas_extractor(row):
    if row['source'] == 'nASAP':
        feat, label, stats = multilevel_bp_extraction(row['midi_path'], row['annot_path'])
    else:
        feat, label = acpas_mult_bp_extraction(row['midi_path'])
    return feat, label


def check_time_signatures():
    all_signatures = {(2.0, 4.0), (1.0, 2.0), (3.0, 4.0), (12.0, 16.0), (5.0, 4.0), (24.0, 16.0), (6.0, 4.0),
                      (9.0, 8.0), (6.0, 16.0), (2.0, 2.0), (3.0, 2.0), (12.0, 8.0), (4.0, 4.0), (3.0, 8.0), (5.0, 8.0),
                      (6.0, 8.0), (1.0, 4.0), (4.0, 2.0), (4.0, 8.0)}

    for s in all_signatures:
        assert ts_to_n_tactus(s[0], s[1]) is not None


def main():
    # check_time_signatures()
    # froot = '/Users/kurono/Documents/code/data/nasap_bp/Schubert/Impromptu_op142/3/Tuncali02.mid'
    # feat = multilevel_bp_extraction(
    #     froot,
    #     '/Users/kurono/Documents/code/mbt+/output/bp-annot/Schubert/Impromptu_op142/3/Tuncali02.pkl',
    #     log_bp_error=True)
    acpas_mult_bp_extraction('/Users/kurono/Documents/code/data/acpas/amaps/MAPS_MUS-chpn_op27_1_AkPnCGdD.mid')
    # quantized_acpas_bp_extraction('/Users/kurono/Documents/code/data/acpas/amaps/MAPS_MUS-chpn_op27_1_AkPnCGdD.mid')
    # quantized_bp_extraction('/Users/kurono/Documents/code/data/nasap_bp/Beethoven/Piano_Sonatas/23-1/Yu01.mid',
    #                         '/Users/kurono/Documents/code/mbt+/output/bp-annot/Beethoven/Piano_Sonatas/23-1/Yu01.pkl')
    print("Hello, world!")


if __name__ == "__main__":
    main()
