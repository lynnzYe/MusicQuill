"""
Author: Lynn Ye
Created on: 2026/2/17
Brief:
- Extract quantized score beat phase per beat interval from (n)ASAP, ASAP
- For poor alignment / bugs, fallback to ASAP beat label with interpolation (spline/tempo curve estimation)
"""
import json
import logging
import pickle
import warnings
from bisect import bisect_left
from pathlib import Path
import partitura as pt
import partitura.score as ps
import numpy as np
from tqdm import tqdm

from mq.config import OUT_DIR
from mq.data_prep.nasap.partitura_helper import PartituraHelper, collect_nasap_grouped_files
from mq.util.logger import cllog


def write_pkl_data(seq, out_path):
    pickle.dump(seq, open(out_path, "wb"))


def interpolate_phase_data(i_pnote, perf_phase_data, perf_array, asap_annot_path, phase_id_lookup):
    """
    Try interpolating beat phase data for unaligned performance notes.

    We can avoid this problem completely by skipping these insertions. Unless:
    - the resulting data has giant blanks (many insertions)

    First try interpolating from (n)ASAP annotation using adjacent two notes
    If adjacent notes cannot be found, use ASAP beat annotation.

    :param i_pnote:             unaligned performance idx (insertions)
    :param perf_phase_data:     extracted phase data from nASAP annotation
    :param perf_array:            performance note array
    :param asap_annot_path:
    :param phase_id_lookup:   list of pids in perf_phase_data
    """
    phase_data = {'onset_phase_measure': np.nan,
                  'offset_phase_measure': np.nan,
                  'time_sig': (np.nan, np.nan),
                  'measure': np.nan,
                  'interpolated': 1}
    # Not sure whether to interpolate. we don't want to do that for wrong passages, e.g. repeat mismatch,
    # Just start simple and ignore problematic passages
    return phase_data

    # 1. Search for nearest neighbors with valid phase data
    idx = bisect_left(phase_id_lookup, i_pnote)
    prev_valid = None
    next_valid = None

    # If idx > 0, the neighbor to the left exists
    if idx > 0:
        prev_valid = perf_phase_data[idx - 1]

    # If idx < len, the neighbor to the right exists
    if idx < len(perf_phase_data):
        next_valid = perf_phase_data[idx]

    curr_t = perf_array['onset_sec']
    curr_off_t = curr_t + perf_array['duration_sec']

    # 1. Interpolate with (n)ASAP annotation (if prev next found)
    if prev_valid and next_valid:
        # Neighbor Interpolation
        # Note: Index 6 must be the onset_sec of that note
        t0, t1 = perf_array[prev_valid[0]]['onset_sec'], perf_array['duration_sec']

        # Avoid division by zero if two notes have same onset
        denom = max(t1 - t0, 1e-6)
        alpha = (curr_t - t0) / denom

        # Check if they are in the same measure
        if prev_valid[4] == next_valid[4]:
            phase_data['measure'] = prev_valid[4]
            phase_data['ts'] = prev_valid[3]
            phase_data['on_phase'] = prev_valid[1] + alpha * (next_valid[1] - prev_valid[1])
            phase_data['off_phase'] = prev_valid[2] + alpha * (next_valid[2] - prev_valid[2])
            phase_data['interpolated'] = 1
            return phase_data

    # 2. Fallback to ASAP Beat Annotation
    # Assuming asap_beats_interp is a function: time -> global_beat
    if asap_beats_interp:
        beat_on = asap_beats_interp(curr_t)
        beat_off = asap_beats_interp(curr_off_t)

        # You'll need the TS numerator to calculate phase correctly
        # Usually we grab the TS from the nearest neighbor
        nearest = prev_valid if prev_valid else next_valid
        ts_num = nearest[3][0] if nearest else 4

        measure = int((beat_on - 1) // ts_num)
        on_phase = ((beat_on - 1) % ts_num) / ts_num
        off_phase = ((beat_off - 1) % ts_num) / ts_num

        return [i_pnote, on_phase, off_phase, (ts_num, 4), measure, 1]

    return [i_pnote, np.nan, np.nan, np.nan, np.nan, 0]


AN_PID = 0
AN_ONSET = 1
AN_OFFSET = 2
AN_TSNUM = 3
AN_TSDENOM = 4
AN_MID = 5
AN_INTP = 6
AN_STAFF = 7
AN_VOICE = 8
AN_KEY = 9
AN_DUR = 10


def parse_beat_phase_data(nasap_dir, asap_dir, out_dir, interpolate=True):
    """
    Parse beat and beat phase annotation from nasap, asap

    Data format: np.ndarray
    Example: 4/4, notes: (quarter, eighth, eighth, ...)
    | pid | onset_phase_measure | offset_phase_measure | n_beat | unit_beat | measure | interpolated | staff | voice 0~7? | key (fifths) | note_duration_phase (float)
       0           0                     0.25              4        4           0            0          0
       1           0.25                  0.375             4        4           0            0          1       ...
       2           0.375                 0.5               4        4           0            1          2?
      ...
    pid:                    index of performance MIDI note (sorted by onset then pitch ascending)
    onset_phase_measure:    beat phase - note on position within a measure
    offset_phase_measure:   beat phase - note off position within a measure
    n_beat:                 numerator of the time signature for the measure this note belongs to
    unit_beat:              denominator of the time signature.
    interpolated:           is it extracted from (n)ASAP align data or interpolated from adjacent beats
    staff:                  left or right usually 0 1, but may sometimes be 2? not sure
    voice:                  voice in staff, e.g. right 4 left 4 SATB
    key:                    fifth, negative for flats ... default 0 if unknown

    - will create folders in out_dir like ASAP folder structure, contains phase_annot.pkl
    :param nasap_dir:
    :param asap_dir:
    :param out_dir:
    :param interpolate: whether to interpolate phase data for unaligned notes.
    :return:
    {
        "Composer/PieceFolder": {
            "PerformerID": "path/to/annot.pkl",
        }
    }
    """
    nasap_path = Path(nasap_dir)
    asap_path = Path(asap_dir)

    results = {}
    warnings.filterwarnings("ignore", module="partitura")

    nasap_paths = collect_nasap_grouped_files(str(nasap_path))
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cllog.set_level(logging.INFO)

    with tqdm(nasap_paths.keys(), desc="Processing scores") as pbar:
        for score in pbar:
            # 1. Initialize Helper with Score
            scores = nasap_paths[score]
            score_dir = output_path / Path(score)
            score_dir.mkdir(parents=True, exist_ok=True)
            try:
                pt_helper = PartituraHelper(scores['xml_path'])
            except Exception as e:
                cllog.error(f"Failed to load score {score}: {e}")
                continue
            results[score] = {}

            # 2. Process and load each performance file in this piece
            for perf_key, perf_info in scores['alignments'].items():
                pbar.set_postfix(key=perf_key, _score=score, refresh=True)
                loaded = pt_helper.load_perf_align(perf_info['performance'], perf_info['align_info'])
                if not loaded:
                    cllog.error("Cannot load input:", perf_info['performance'])
                    continue

                # 3. Generate Array with Beat Phases
                perf_phase_data = []
                unaligned_perf_idx = []
                results[score][perf_key] = {}

                #########################################################################
                # first check (n)ASAP alignment rate to get exact beat phase / duration #
                #########################################################################
                perf_note_arr = pt_helper.performance.note_array()
                init_key_sigs = list(
                    pt_helper.part.measures[0].start.starting_objects.get(pt.score.KeySignature, {}).keys())
                running_key_sig = init_key_sigs[0].fifths if init_key_sigs else None
                if running_key_sig is None:
                    cllog.warn("Initial key signature not found default 0")
                    running_key_sig = 0
                for i_pnote, p_note in enumerate(perf_note_arr):
                    pid = p_note['id']
                    sid = pt_helper.pid2sid(pid)
                    if sid is None:
                        unaligned_perf_idx.append(i_pnote)
                        continue

                    # Extract beat phase, downbeat, total beats information
                    phase_data = pt_helper.parse_beat_phase(sid)
                    if phase_data is None:
                        cllog.error(f"Cannot parse beat_phase for {sid}, {score}/{perf_key}: {e}")
                        continue

                    if phase_data['key'] is not None:
                        running_key_sig = phase_data['key']

                    perf_phase_data.append([
                        i_pnote,  # perf note array index
                        phase_data['onset_phase_measure'],
                        phase_data['offset_phase_measure'],
                        phase_data['time_sig'][0],
                        phase_data['time_sig'][1],
                        phase_data['measure'],
                        0,
                        phase_data['staff'],
                        phase_data['voice'],
                        running_key_sig,
                        phase_data['dur'],
                    ])

                ######################################################################
                # then, for unaligned performances, use ASAP beat notation to infer  #
                ######################################################################
                misalign_pct = len(unaligned_perf_idx) / len(perf_note_arr)
                if interpolate:
                    # if misalign_pct > 0.1:
                    #     cllog.warn(f"{misalign_pct:.2f} unaligned perf ids found")
                    aligned_pids = [row[0] for row in perf_phase_data]
                    for i_pn_unaligned in unaligned_perf_idx:
                        phase_data = interpolate_phase_data(i_pn_unaligned, perf_phase_data,
                                                            perf_note_arr[i_pn_unaligned],
                                                            str(asap_path / score / perf_key),
                                                            aligned_pids)
                        if phase_data is None:
                            cllog.error(f"Still cannot parse beat_phase for {sid}, {score}/{perf_key}: {e}")
                            continue
                        perf_phase_data.append([
                            i_pn_unaligned,  # perf note array index
                            phase_data['onset_phase_measure'],
                            phase_data['offset_phase_measure'],
                            phase_data['time_sig'][0],
                            phase_data['time_sig'][1],
                            phase_data['measure'],
                            phase_data['interpolated'],
                            0,  # staff
                            0,  # voice
                            0,  # key
                            0,  # duration
                        ])

                ######################
                # finally, save data #
                ######################
                phase_data_arr = np.array(perf_phase_data)
                annot_path = score_dir / f"{perf_key}.pkl"
                write_pkl_data(phase_data_arr, str(annot_path))

                results[score][perf_key] = {
                    perf_key: {
                        'perf_align_pct': round(1.00 - misalign_pct, 3),
                        'score_align_pct': round(pt_helper.get_score_align_rate(), 3),
                        'annot_path': str(annot_path)
                    }
                }

    with open(str(output_path / 'phase_data.json'), 'w') as file:
        json.dump(results, file, indent=4)
    return results


def get_nasap_paths(perf_path):
    score = perf_path.rsplit('/', 1)[0] + "/xml_score.musicxml"
    align = perf_path.rsplit('.', 1)[0] + "_note_alignments/note_alignment.tsv"
    return score, perf_path, align


def ftest_parse_one_perf():
    perf_mid = '/Users/kurono/Documents/code/data/nasap/Liszt/Mephisto_Waltz/Tysman07M.mid'
    score, perf, align = get_nasap_paths(perf_mid)

    cllog.set_level(logging.INFO)

    # 2. Process and load each performance file in this piece
    pt_helper = PartituraHelper(score_path=score)
    loaded = pt_helper.load_perf_align(perf_path=perf_mid, alignment_path=align)

    # 3. Generate Array with Beat Phases
    #########################################################################
    # first check (n)ASAP alignment rate to get exact beat phase / duration #
    #########################################################################
    perf_phase_data = []
    unaligned_perf_idx = []
    perf_note_arr = pt_helper.performance.note_array()
    init_key_sigs = list(pt_helper.part.measures[0].start.starting_objects.get(pt.score.KeySignature, {}).keys())
    running_key_sig = init_key_sigs[0].fifths if init_key_sigs else None
    if running_key_sig is None:
        cllog.warn("Initial key signature not found default 0")
        running_key_sig = 0
    for i_pnote, p_note in enumerate(perf_note_arr):
        pid = p_note['id']
        sid = pt_helper.pid2sid(pid)
        if sid is None:
            unaligned_perf_idx.append(i_pnote)
            continue

        # Extract beat phase, downbeat, total beats information
        phase_data = pt_helper.parse_beat_phase(sid)
        if phase_data is None:
            cllog.error(f"Cannot parse beat_phase for ")
            continue

        # Usually key exists for the first key change
        if phase_data['key'] is not None:
            running_key_sig = phase_data['key']

        perf_phase_data.append([
            i_pnote,  # perf note array index
            phase_data['onset_phase_measure'],
            phase_data['offset_phase_measure'],
            phase_data['time_sig'][0],
            phase_data['time_sig'][1],
            phase_data['measure'],
            0,
            phase_data['staff'],
            phase_data['voice'],
            running_key_sig,
        ])

    ######################################################################
    # then, for unaligned performances, use ASAP beat notation to infer  #
    ######################################################################
    misalign_pct = len(unaligned_perf_idx) / len(perf_note_arr)

    ######################
    # finally, save data #
    ######################
    phase_data_arr = np.array(perf_phase_data)
    # break
    print("Finished")


def main():
    # ftest_parse_one_perf()

    parse_beat_phase_data(
        nasap_dir='/Users/kurono/Documents/code/data/nasap',
        asap_dir='/Users/kurono/Documents/code/data/asap',
        out_dir=OUT_DIR + "/bp-annot-plus"
    )


if __name__ == "__main__":
    main()
