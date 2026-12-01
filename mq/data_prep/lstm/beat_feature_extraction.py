"""
Author: Lynn Ye
Created on: 2026/3/16
Brief: 
"""
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import pretty_midi as pm
from mq.data_prep.lstm.bp_rules import ts_to_n_tactus
from mq.data_prep.nasap.parse_beat_phase_data import AN_PID, AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_MID
from mq.util.logger import cllog
from mq.util.midi import midi_to_note_seq, extract_annot_note_seq
from functools import reduce, cmp_to_key

tolerance = 0.07


def beat_bp_extractor(row):
    return beat_extraction_from_multbp(row['midi_path'], row['annot_path'])


def compare_note_order(note1, note2):
    """
    Compare two notes by firstly onset and then pitch.
    """
    if note1.start < note2.start:
        return -1
    elif note1.start == note2.start:
        if note1.pitch < note2.pitch:
            return -1
        elif note1.pitch == note2.pitch:
            return 0
        else:
            return 1
    else:
        return 1


def get_annotations_from_annot_file(annot_file):
    """
    Get annotations from annotation file in ASAP dataset.
    annotatioins in a dict of {
        beats: list of beat times,
        downbeats: list of downbeat times,
    }, all in np.array.
    """
    annot_data = pd.read_csv(str(Path(annot_file)), header=None, sep='\t')

    beats, downbeats = [], []
    for i, row in annot_data.iterrows():
        a = row[2].split(',')
        # beats
        beats.append(row[0])
        # downbeats
        if a[0] == 'db':
            downbeats.append(row[0])

    # save as annotation dict
    annotations = {
        'beats': np.array(beats),
        'downbeats': np.array(downbeats),
    }
    return annotations


def midi_to_noteseq_with_beats(midi_file):
    """
    Get note sequence from midi file.
    Note sequence is in a list of (pitch, onset, duration, velocity) tuples, in np.array.
    """
    midi_data = pm.PrettyMIDI(str(Path(midi_file)))
    note_sequence = reduce(lambda x, y: x + y, [inst.notes for inst in midi_data.instruments])
    note_sequence = sorted(note_sequence, key=cmp_to_key(compare_note_order))

    # conver to numpy array
    note_sequence = np.array([(note.pitch, note.start, note.end - note.start, note.velocity) \
                              for note in note_sequence])

    # beats
    beats = midi_data.get_beats()
    # downbeats
    downbeats = midi_data.get_downbeats()

    return note_sequence, beats, downbeats


def pm2s_midi_to_noteseq_annot(midi_path, annot_path):
    """
    Get beat sequence and annotations from midi file.
    Note sequence is in a list of (pitch, onset, duration, velocity) tuples, in np.array.
    annotations in a dict of {
        beats: list of beat times,
        downbeats: list of downbeat times,
    """
    note_sequence, beats, downbeats = midi_to_noteseq_with_beats(midi_path)

    if not pd.isna(annot_path) and annot_path != midi_path:
        annotations = get_annotations_from_annot_file(annot_path)
    else:
        annotations = {
            'beats': np.array(beats),
            'downbeats': np.array(downbeats),
        }
    annotations['path'] = midi_path
    return note_sequence, annotations


def onlinembt_extractor(row):
    """
    Midi is noteseq [pitch onset dur vel]
    annot is dict of beat/downbeat times
    """
    if 'midi_perfm' in row.keys():
        return pm2s_midi_to_noteseq_annot(row['midi_perfm'], row['annot_file'])
    return pm2s_midi_to_noteseq_annot(row['midi_path'], row['annot_path'])


def og_onlinembt_extrator(row):
    pass


def beat_extraction_from_multbp(midi_path, annot_path, max_tactus=5, nbin_per_tactus=24,
                                tactus_quant_err_thres=1e-10):
    def multibp_to_beat_label(ntactus, ntatum, time_signature):
        # Convert to (is downbeat, is beat)
        is_beat = int(ntatum == 0)
        is_dbt = int(ntactus == ntatum == 0)
        return [is_beat, is_dbt]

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
        tactus_index = int(np.floor(beat_raw))

        # Clip index
        tactus_index = min(tactus_index, num_tactus - 1)

        # 3. Identify the phase within two tactus
        # We take the remainder of the beat_raw and quantize it by nbin_per_tactus
        intra_beat_phase = beat_raw - tactus_index
        tatum_bin = int(np.round(intra_beat_phase * nbin_per_tactus))

        # Check quantization error - should be tiny except for irregular tuplets
        phase_quant_err = intra_beat_phase - tatum_bin * 1 / nbin_per_tactus
        if phase_quant_err > tactus_quant_err_thres:
            count_quant_err_idx.append(i)
            quant_errs.append(phase_quant_err)

        # Ensure the phase bin stays within [0, nbin_per_tactus - 1]
        tatum_bin = min(max(0, tatum_bin), nbin_per_tactus - 1)

        # Select features plus the two new features (include time signature information maybe, even measure)
        new_row = list(note[[0, 1, 2, 3]]) + [int(tactus_index == 0)]
        processed_features.append(new_row)

        # Convert quantized bin to beat information.
        labels.append(multibp_to_beat_label(tactus_index, tatum_bin, time_signature=(note[6], note[7])))

    return np.array(processed_features), np.array(labels)


def get_beat_label(note_seq, annotation):
    note_times = note_seq[:, 1]

    def compute_flags(ntimes, tgt_times):
        flags = np.zeros(len(ntimes), dtype=np.int8)
        idxs = np.searchsorted(tgt_times, ntimes)
        for i, t in enumerate(ntimes):
            candidates = []
            if idxs[i] < len(tgt_times):
                candidates.append(tgt_times[idxs[i]])
            if idxs[i] > 0:
                candidates.append(tgt_times[idxs[i] - 1])
            if any(abs(t - c) <= tolerance for c in candidates):
                flags[i] = 1
        return flags

    is_beat = compute_flags(note_times, annotation['beats'])
    is_downbeat = compute_flags(note_times, annotation['downbeats'])
    assert len(is_beat) == note_seq.shape[0]
    assert len(is_downbeat) == note_seq.shape[0]
    if not np.all(is_beat & is_downbeat == is_downbeat):
        raise ValueError("Beat and Downbeat does not overlap.")
    return np.stack([is_beat, is_downbeat], axis=1)


def asap_beat_extractor(row):
    return beat_extraction_from_asap(row['midi_path'], row['annot_path'])


def beat_extraction_from_asap(midi_path, annot_path):
    feat = midi_to_note_seq(midi_path)
    annot = get_annotations_from_annot_file(annot_path)
    labels = get_beat_label(feat, annot)
    # append downbeat guidance to input feat
    return np.column_stack([feat, labels[:, -1]]), labels


def debug_main():
    midi_path = '/Users/kurono/Desktop/CMU/15798/final/mbt/trdata/amaps/MAPS_MUS-alb_esp6_SptkBGCl.mid'
    annot_path = None
    noteseq, annot = pm2s_midi_to_noteseq_annot(midi_path, pd.NA)
    pass

def main():
    # feat = beat_extraction_from_asap(
    #     '/Users/kurono/Documents/code/data/asap/Schubert/Impromptu_op142/3/Cui04.mid',
    #     '/Users/kurono/Documents/code/data/asap/Schubert/Impromptu_op142/3/Cui04_annotations.txt'
    # )
    # feat = beat_extraction_from_multbp(
    #     '/Users/kurono/Documents/code/data/asap/Schubert/Impromptu_op142/3/Tuncali02.mid',
    #     '/Users/kurono/Documents/code/mbt+/output/bp-annot/Schubert/Impromptu_op142/3/Tuncali02.pkl',
    # )

    debug_main()
    print("Hello, world!")


if __name__ == "__main__":
    main()
