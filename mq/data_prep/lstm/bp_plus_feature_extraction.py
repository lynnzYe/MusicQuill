"""
Author: Lynn Ye
Created on: 2026/3/11
Brief: 
"""
import bisect
from collections import Counter

import numpy as np
import pretty_midi as pm

from mq.data_prep.lstm.bp_rules import SUPPORTED_NORMED_METERS_PLUS, METER_MAP_PLUS, ts_to_n_tactus_plus, AN_OFFSET
from mq.data_prep.nasap.parse_beat_phase_data import AN_PID, AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_MID, AN_STAFF, \
    AN_VOICE, AN_KEY, AN_DUR
from mq.util.logger import cllog
from mq.util.midi import extract_annot_note_seq, midi_to_note_seq

tolerance = 0.07


def encode_meter(num, denom):
    try:
        return SUPPORTED_NORMED_METERS_PLUS[(num, denom)]
    except KeyError:
        raise ValueError(f"Unsupported meter: {(num, denom)}")


def ts_to_meter_type(num, denom):
    tup = METER_MAP_PLUS.get(denom, None)
    if tup is None:
        return None
    meter = tup.get(num, None)
    return meter


def multilevel_bp_extractor(row):
    feat, label, stats = multilevel_bp_extraction_plus(row['midi_path'], row['annot_path'])
    return feat, label


def normalize_staff(annot_seq, staff_col_id):
    """
    Normalize staff indices to {0, 1}.

    Rules:
    - If only 1–2 staffs → map directly to 0,1 (MusicXML is 1-based)
    - If >2 staffs:
        1. Find two most frequent staffs (by note count)
        2. Assign them to 0 (top) and 1 (bottom) based on staff number order
        3. Remaining staffs assigned by parity:
           even-indexed → 0, odd-indexed → 1 (after sorting)
    """
    staffs = annot_seq[:, staff_col_id].astype(int)
    unique_staffs = sorted(set(staffs))

    # Case 1: only 1 or 2 staffs → simple normalization
    if len(unique_staffs) <= 2:
        mapping = {s: i for i, s in enumerate(sorted(unique_staffs))}
        # ensure 0/1 (not 0 only)
        if len(mapping) == 1:
            mapping[unique_staffs[0]] = 0
        return np.vectorize(mapping.get)(staffs)

    # Case 2: more than 2 staffs
    # Count occurrences
    counts = Counter(staffs)

    # Get top 2 most common staffs
    top2 = [s for s, _ in counts.most_common(2)]
    top2_sorted = sorted(top2)  # preserve vertical order

    # Assign main two
    mapping = {
        top2_sorted[0]: 0,
        top2_sorted[1]: 1,
    }

    # Remaining staffs
    remaining = sorted(s for s in unique_staffs if s not in top2_sorted)

    # Interleaved assignment
    for i, s in enumerate(remaining):
        mapping[s] = i % 2  # even → 0, odd → 1

    # Apply mapping
    return np.vectorize(mapping.get)(staffs)


def normalize_voice(annot_seq, normalized_staff, voice_col=7):
    """
    Normalizes voice indices to [0, 3] per staff.

    - Groups voices by their normalized staff (0 or 1).
    - Assigns indices 0-3 based on original voice order.
    - Uses modulo 4 to handle cases with more than 4 voices.
    """
    # Create a copy to store the new voice column
    normalized_voices = np.zeros_like(normalized_staff)

    # Extract original voices (assuming column 7 as per docstring)
    original_voices = annot_seq[:, voice_col].astype(int)

    # Process each normalized staff independently
    for staff_id in [0, 1]:
        # Mask for all notes belonging to this staff
        staff_mask = (normalized_staff == staff_id)

        if not np.any(staff_mask):
            continue

        # Get unique voices present in this staff, sorted to preserve order
        unique_voices_in_staff = sorted(set(original_voices[staff_mask]))

        # Create mapping: voice -> (index % 4)
        voice_mapping = {
            v: i % 4 for i, v in enumerate(unique_voices_in_staff)
        }

        # Apply mapping to the voices in this staff section
        staff_voices = original_voices[staff_mask]
        normalized_voices[staff_mask] = [voice_mapping[v] for v in staff_voices]

    return normalized_voices


def remove_spikes(col):
    """
    Clean up measure continuity - heuristic, very preliminary.
    """
    col = col.copy()
    for i in range(1, len(col) - 1):
        prev, curr, next_ = col[i - 1], col[i], col[i + 1]

        # only remove isolated single-point spikes
        if prev == next_ and curr != prev:
            col[i] = prev

    return col


def multilevel_bp_extraction_plus(midi_path, annot_path, max_tactus=5, nbin_per_tactus=24,
                                  tactus_quant_err_thres=1e-10, use_meter_placeholder=False):
    """
    For detailed comment see (multilevel_bp_extraction)
    :param use_meter_placeholder: whether to include meter label per measure start, and use 9 for "keep"
    :return: tuple(feature, label)
    Feature: [pitch, onset_s, duration_s, velocity]
    Label: [tactus, tatum, dur_tactus, dur_tatum, meter_id, key_id, staff, voice]
    """
    annot_seq = extract_annot_note_seq(midi_path, annot_path,
                                       keep_annot_indices=(AN_PID, AN_ONSET, AN_OFFSET, AN_TSNUM, AN_TSDENOM, AN_MID,
                                                           AN_STAFF, AN_VOICE, AN_KEY, AN_DUR))  # New

    ipid = 4
    ionset = 5
    ioffset = 6
    itsnum = 7
    itsdenom = 8
    imid = 9
    istaff = 10
    ivoice = 11
    ikey = 12
    idur = 13

    processed_features = []
    labels = []

    count_quant_err_idx = []
    quant_errs = []

    # Heuristic to set meter only at the start of a measure
    clean_mid = remove_spikes(annot_seq[:, imid])
    change_points = np.where(clean_mid[1:] != clean_mid[:-1])[0] + 1
    starts = np.concatenate(([0], change_points)) if use_meter_placeholder else np.arange(len(annot_seq))
    meter_ids = np.full(len(clean_mid), fill_value=9, dtype=int)  # Init with keep

    for s in starts:
        meter_ids[s] = encode_meter(*ts_to_meter_type(
            annot_seq[s, itsnum],
            annot_seq[s, itsdenom]
        ))

    for i, note in enumerate(annot_seq):
        onset_percent = note[ionset]

        ######################################################
        # Same logic as before for tactus / tatum extraction #
        ######################################################
        # 1. Determine the number of beats (tactus) in this measu
        num_tactus = ts_to_n_tactus_plus(note[itsnum], note[itsdenom])
        if num_tactus is None:
            cllog.warn(f"Unknown time signature: {note[itsnum]}/{note[itsdenom]}. Consider breaking the midi?")
            continue
        assert num_tactus <= max_tactus

        # 2. Identify the Tactus Interval - E.g. in 4/4, 0.26 becomes beat index 1 (the second beat)
        beat_raw = onset_percent * num_tactus
        beat_index = int(np.floor(beat_raw))
        beat_index = min(beat_index, num_tactus - 1)

        # 3. Identify the phase within two tactus
        intra_beat_phase = beat_raw - beat_index
        phase_bin = int(np.round(intra_beat_phase * nbin_per_tactus))
        if phase_bin == nbin_per_tactus:
            phase_bin = 0
            beat_index += 1
            if beat_index >= num_tactus:
                beat_index = min(beat_index, num_tactus - 1)

        phase_quant_err = intra_beat_phase - phase_bin * 1 / nbin_per_tactus
        if phase_quant_err > tactus_quant_err_thres:
            count_quant_err_idx.append(i)
            quant_errs.append(phase_quant_err)
        phase_bin = min(max(0, phase_bin), nbin_per_tactus - 1)

        ######################################################
        # DURATION EXTRACTION (New Logic)                   #
        ######################################################
        duration_percent = note[idur]
        dur_raw_beats = duration_percent * num_tactus  # Total duration in units of 'beats'

        # Whole beats part (Tactus duration)
        dur_tactus = int(np.floor(dur_raw_beats))

        # Fractional part (Tatum duration)
        dur_intra_phase = dur_raw_beats - dur_tactus
        dur_tatum_bin = int(np.round(dur_intra_phase * nbin_per_tactus))

        # Handle overflow for duration tatum
        if dur_tatum_bin == nbin_per_tactus:
            dur_tatum_bin = 0
            dur_tactus += 1

        # Cap duration tactus to a reasonable max - 8 tactus for at most 2 measures
        dur_tactus = min(dur_tactus, 7)
        dur_tatum_bin = min(max(0, dur_tatum_bin), nbin_per_tactus - 1)

        # 4. Meter, (staff, voice), key extraction
        meter_id = meter_ids[i]
        key = note[ikey]
        norm_key = ((key + 5) % 12) - 5  # Normalize key signature to be [-5, 6]

        assert beat_index < 5 and phase_bin < 24, f'Failed to parse {midi_path}'
        # Select features
        labels.append([
            beat_index,
            phase_bin,
            dur_tactus,
            dur_tatum_bin,
            meter_id,
            norm_key
        ])
        processed_features.append(list(note[[0, 1, 2, 3]]))

    # Also process staff by heuristic
    staff_normed = normalize_staff(annot_seq, istaff)
    voice_normed = normalize_voice(annot_seq, staff_normed, ivoice)

    ret_features = np.array(processed_features)
    ret_labels = np.concatenate([np.array(labels), staff_normed[:, np.newaxis], voice_normed[:, np.newaxis]], axis=1)

    return ret_features, ret_labels, None


def key_number_to_fifths(key_number):
    """
    Converts pretty_midi key_number to circle of fifths index.
    C Major / A Minor = 0
    G Major / E Minor = 1
    F Major / D Minor = -1
    """
    # 1. Map Minor keys to their relative Major
    # e.g., A Minor (12) -> C Major (0)
    if key_number >= 12:
        # Relative major is 3 semitones up
        root = key_number - 12
        key_in_semitones = (root + 3) % 12
    else:
        key_in_semitones = key_number

    # 2. Map semitone index to Fifths
    # Index: 0  1   2  3  4  5  6  7  8  9  10 11
    # Key:   C  Db  D  Eb E  F  F# G  Ab A  Bb B
    # Fifth: 0  -5  2  -3 4  -1 6  1  -4 3  -2 5

    semitone_to_fifth = {
        0: 0,  # C
        1: -5,  # Db/C#
        2: 2,  # D
        3: -3,  # Eb
        4: 4,  # E
        5: -1,  # F
        6: 6,  # Gb/F#
        7: 1,  # G
        8: -4,  # Ab
        9: 3,  # A
        10: -2,  # Bb
        11: 5  # B
    }

    return semitone_to_fifth[key_in_semitones]


def acpas_mult_bp_extraction_plus(midi_path, max_tactus=5, nbin_per_tactus=24, onset_shift_epsilon=1e-4,
                                  use_meter_placeholder=False):
    """
    Label order: [tactus, tatum, dur_tactus, dur_tatum, meter_id, key_id, staff, voice]
    """
    midi_data = pm.PrettyMIDI(str(midi_path))
    # note_sequence = midi_to_note_seq(midi_path) # Using Pretty MIDI is fine as alignment is easy to extract either way

    # 1. Meta-Information Extraction
    key_changes = sorted(midi_data.key_signature_changes, key=lambda x: x.time)
    ts_changes = sorted(midi_data.time_signature_changes, key=lambda x: x.time)

    # --- 2. Staff and Voice Heuristic from Tracks ---
    # Mapping: {track_index: (staff_id, voice_id)}
    track_meta = {}

    # Initialize counters - heuristic assignment - I looked at all data without clear hand indication this is basically all
    right_count = 0
    left_count = 0

    for i, track in enumerate(midi_data.instruments):
        name = track.name.strip()
        name_l = name.lower()

        # 1. Fixed Fuga Assignments (Stand-alone, no counter influence)
        if name == 'Fuga 1' or name == 'Fuga1':
            track_meta[i] = (0, 0)  # Staff 0, Voice 0
            continue
        elif name == 'Fuga 2' or name == 'Fuga2':
            track_meta[i] = (0, 1)  # Staff 0, Voice 1
            continue
        elif name == 'Fuga 3' or name == 'Fuga3':
            track_meta[i] = (1, 0)  # Staff 1, Voice 0
            continue
        elif name == 'Fuga 4' or name == 'Fuga4':
            track_meta[i] = (1, 1)  # Staff 1, Voice 1
            continue

        # 2. Theme (Should it increment the counter or be fixed?
        # Based on your prompt, Theme goes to Right, incrementing counter)
        if name == 'Theme':
            track_meta[i] = (0, right_count % 4)
            right_count += 1

        # 3. Specific Ornaments (Triller)
        elif 'triller' in name_l:
            track_meta[i] = (0, right_count % 4)
            right_count += 1

        # 4. Specific Composers/Parts (Liszt / Pedal)
        elif 'liszt' in name_l:
            track_meta[i] = (1, left_count % 4)
            left_count += 1

        elif 'pedal' in name_l or 'pedale' in name_l:
            track_meta[i] = (1, left_count % 4)
            left_count += 1

        # 5. General Hand Keywords
        elif 'right' in name_l:
            track_meta[i] = (0, right_count % 4)
            right_count += 1

        elif 'left' in name_l:
            track_meta[i] = (1, left_count % 4)
            left_count += 1

        # 6. Fallback for unlabelled tracks
        elif len(track.notes) > 0:
            cllog.debug(f"Unlabelled track with notes: '{name}' in {midi_path}")
            track_meta[i] = (0, right_count % 4)
            right_count += 1
    if right_count >= 4 or left_count >= 4:
        print(f"many staves! '{right_count}' {left_count} in {midi_path}")

    # Flatten and Sort: [pitch, start, duration, velocity, track_idx]
    all_notes = []
    for i, track in enumerate(midi_data.instruments):
        for n in track.notes:
            all_notes.append([n.pitch, n.start, n.end - n.start, n.velocity, i])
    all_notes.sort(key=lambda x: (x[1], x[0], x[2], x[4]))
    note_sequence = np.array(all_notes)

    downbeats_tick = [midi_data.time_to_tick(t) for t in midi_data.get_downbeats()]

    all_segments, all_labels = [], []
    temp_notes, temp_labels = [], []

    for i, ts in enumerate(ts_changes):
        start_time = ts.time
        end_time = ts_changes[i + 1].time if i < len(ts_changes) - 1 else midi_data.get_end_time()
        n_tactus = ts_to_n_tactus_plus(ts.numerator, ts.denominator)
        is_valid = n_tactus is not None and n_tactus <= max_tactus

        if is_valid:
            mask = (note_sequence[:, 1] + onset_shift_epsilon >= start_time) & (
                    note_sequence[:, 1] + onset_shift_epsilon < end_time)
            seg_notes = note_sequence[mask]
            last_measure_idx = -1

            for note in seg_notes:
                pitch, onset_sec, dur_sec, vel, track_idx = note
                onset_tick = midi_data.time_to_tick(onset_sec + onset_shift_epsilon)

                # Measure Grid
                m_idx = bisect.bisect_right(downbeats_tick, onset_tick) - 1
                m_idx = max(0, min(m_idx, len(downbeats_tick) - 2))
                db_start, db_end = downbeats_tick[m_idx], downbeats_tick[m_idx + 1]
                measure_ticks = db_end - db_start

                # --- ONSET: Strict % nbin_per_tactus ---
                rel_pos_pct = (onset_tick - db_start) / measure_ticks
                float_tactus_pos = rel_pos_pct * n_tactus
                # 1. Start with the raw floor
                tactus_idx = int(np.floor(float_tactus_pos))
                tatum_bin = int(round((float_tactus_pos - tactus_idx) * nbin_per_tactus))
                if tatum_bin >= nbin_per_tactus:
                    tatum_bin = 0
                    tactus_idx += 1
                # 4. Now clip to the measure boundary
                if tactus_idx >= n_tactus:
                    tactus_idx = n_tactus - 1
                    tatum_bin = nbin_per_tactus - 1

                # --- DURATION: Relative to one Tactus ---
                offset_tick = midi_data.time_to_tick(onset_sec + dur_sec)
                dur_ticks = max(0, offset_tick - onset_tick)
                # Ticks in one beat = measure_ticks / n_tactus
                ticks_per_beat = measure_ticks / n_tactus
                dur_float_beats = dur_ticks / ticks_per_beat

                dur_tactus = int(np.floor(dur_float_beats))
                dur_tatum = int(round((dur_float_beats - dur_tactus) * nbin_per_tactus))

                if dur_tatum >= nbin_per_tactus:
                    dur_tatum = 0
                    dur_tactus += 1

                dur_tactus = min(dur_tactus, 7)
                dur_tatum = min(dur_tatum, nbin_per_tactus - 1)  # Extra safety

                # --- METER ID (9 as filler) ---
                if use_meter_placeholder:
                    if m_idx != last_measure_idx:
                        meter_id = encode_meter(*ts_to_meter_type(ts.numerator, ts.denominator))
                        last_measure_idx = m_idx
                    else:
                        meter_id = 9
                else:
                    meter_id = encode_meter(*ts_to_meter_type(ts.numerator, ts.denominator))

                # --- KEY & HAND ---
                current_key = 0
                for k in reversed(key_changes):
                    if k.time <= onset_sec + onset_shift_epsilon:
                        current_key = ((key_number_to_fifths(k.key_number) + 5) % 12) - 5
                        break
                staff, voice = track_meta.get(int(track_idx), (0, 0))

                temp_notes.append([pitch, onset_sec, dur_sec, vel])
                temp_labels.append(
                    [tactus_idx, tatum_bin, dur_tactus, dur_tatum, meter_id, current_key, staff, voice])
                assert tactus_idx < 5 and tatum_bin < 24, f'Failed to parse {midi_path}'
                assert dur_tactus < 8 and dur_tatum < 24, f'Failed to parse {midi_path}'

        # Termination Logic
        if not is_valid or i == len(ts_changes) - 1:
            if temp_notes:
                final_notes = np.array(temp_notes)
                # Apply your original time-length check
                if len(final_notes) >= 10 and (final_notes[-1, 1] - final_notes[0, 1] > 5):
                    # Add dbt_guide (pitch, onset, dur, vel, dbt_guide)
                    labels_arr = np.array(temp_labels)
                    dbt_guide = np.logical_and(labels_arr[:, 0] == 0, labels_arr[:, 1] == 0).astype(int)
                    final_notes = np.concatenate([final_notes, dbt_guide.reshape(-1, 1)], axis=1)

                    all_segments.append(final_notes)
                    all_labels.append(labels_arr)
            temp_notes, temp_labels = [], []

    return all_segments, all_labels


def multbp_acpas_extractor_plus(row):
    """
    Feature: [pitch, onset_s, duration_s, velocity]
    Label: [tactus, tatum, meter_id, key_id, staff, voice]
    """
    if row['source'] == 'nASAP':
        feat, label, stats = multilevel_bp_extraction_plus(row['midi_path'], row['annot_path'])
    else:
        feat, label = acpas_mult_bp_extraction_plus(row['midi_path'])
    return feat, label


def main():
    # check_time_signatures()
    froot = '/Users/kurono/Documents/code/data/nasap_bp/Schubert/Impromptu_op142/3/Tuncali02.mid'
    feat = multilevel_bp_extraction_plus(
        froot,
        '/Users/kurono/Documents/code/mbt+/output/bp-annot-plus/Schubert/Impromptu_op142/3/Tuncali02.pkl')
    # acpas_mult_bp_extraction_plus(
    #     '/Users/kurono/Documents/code/data/ACPAS-dataset/subset_S/Chopin/172_CPM_Ballad_G_minor_Opus_23/S_1354_CPM.mid')
    print("Hello, world!")


if __name__ == "__main__":
    main()
