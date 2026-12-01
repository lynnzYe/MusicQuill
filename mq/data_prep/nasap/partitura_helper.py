"""
Author: Lynn Ye
Created on: 2026/2/17
Brief: 
"""
import os
import warnings

import numpy as np
import numpy.lib.recfunctions as rfn
import partitura as pt
import partitura.score as ps
import partitura.utils as putil

from mq.util.logger import cllog

warnings.filterwarnings("ignore", module="partitura")


def get_nasap_piece_name(npath, nasap_base="/nasap/"):
    assert nasap_base in npath
    return npath.split(nasap_base)[-1].rsplit('/', 1)[0]


def collect_nasap_grouped_files(data_dir, key=None, negative_key=None):
    """
    data structure:
    {
        SCORE_NAME: {
            'xml_path': path,
            'midi_score': path,
            'alignments': {
                ALIGN_KEY: {
                    'performance': path,
                    'align_info': path
                },
                ...
            }
        }
    }

    :param data_dir:
    :param key:
    :param negative_key:
    :return:
    """
    nasap_base = data_dir.rsplit('/', 1)[-1] + '/'
    fpath_data = {}
    if key is None:
        key = []
    if negative_key is None:
        negative_key = []

    for root, dirs, files in os.walk(data_dir):
        if not files or 'midi_score.mid' not in files:
            continue
        score_name = get_nasap_piece_name(root + '/', nasap_base)
        score_data = {
            'xml_path': os.path.join(root, 'xml_score.musicxml'),
            'midi_score': os.path.join(root, 'midi_score.mid'),
            'alignments': {}
        }
        assert os.path.exists(score_data['xml_path']) and os.path.exists(score_data['midi_score'])
        for align_dir in dirs:
            if align_dir[0] == '.':
                continue
            align_key = align_dir.split('_note_alignments', 1)[0]
            score_data['alignments'][align_key] = {
                'performance': root + '/' + align_key + '.mid',
                'align_info': os.path.join(root, align_dir, 'note_alignment.tsv')
            }
            assert os.path.exists(score_data['alignments'][align_key]['performance'])
            assert os.path.exists(score_data['alignments'][align_key]['align_info'])
        fpath_data[score_name] = score_data

    return fpath_data


def annotate_notearr_id(note_arr, is_score=True):
    """
    Assign ID to note array using get_note_sequence_from_midi's comparison order
    :param note_arr:
    :param is_score: if is score note array, then use onset_beat. Else assume performance MIDI and use onset_sec
    :return:
    """
    onset_field_name = 'onset_beat' if is_score else 'onset_sec'
    assert note_arr is not None
    order = np.lexsort((note_arr['pitch'], note_arr[onset_field_name]))
    new_arr = rfn.append_fields(
        note_arr,
        'ttm_id',
        np.empty(len(note_arr), dtype=np.int64),
        usemask=False
    )
    new_arr['ttm_id'][order] = np.arange(len(note_arr))
    return new_arr


def get_alignment_idx(part, perf, alignment):
    score_array = part.note_array()
    performance_array = perf.note_array()
    matched_idx = pt.musicanalysis.performance_codec.get_matched_notes(spart_note_array=score_array,
                                                                       ppart_note_array=performance_array,
                                                                       alignment=alignment)
    return matched_idx


def get_alignment_dict(alignment):
    score_dict = {}
    perf_dict = {}
    i_perf = 0
    i_score = 0
    for i, e in enumerate(alignment):
        if 'performance_id' in e:
            perf_dict[e['performance_id']] = {
                'label': e['label'],
                'score_id': e['score_id'] if 'score_id' in e else None,
                'align_idx': i_perf
            }
            i_perf += 1
        if 'score_id' in e:
            score_dict[e['score_id']] = {
                'label': e['label'],
                'performance_id': e['performance_id'] if 'performance_id' in e else None,
                'align_idx': i_score
            }
            i_score += 1
    return score_dict, perf_dict


def build_performance_note_dict(perf_part):
    note_dict = {}
    for i, n in enumerate(perf_part.notes):
        note_dict[n['id']] = (i, n)
    return note_dict


def collect_main_notes_with_grace(part: ps.Part):
    note_collections = []
    group = []

    in_grace = False
    for note in part.notes_tied:
        if isinstance(note, ps.GraceNote):
            in_grace = True
            group.append(note)
        elif isinstance(note, ps.Note):
            if in_grace:
                group.append(group[-1].main_note)
                note_collections.append(group)
                group = []
                in_grace = False
                continue
    return note_collections


def collect_score_notes(part, score_time, forward=True):
    """
    :param part:
    :param score_time:
    :param forward: search forward or backward
    :return:
    """
    start = None if forward else score_time
    end = score_time if forward else None
    notes = [n for n in part.iter_all(ps.GenericNote, include_subclasses=True, start=start, end=end)]
    return notes


def build_score_note_dict(part):
    notes = collect_score_notes(part, None, False)
    note_dict = {}
    for n in notes:
        note_dict[n.id] = n
    return note_dict


def clean_up_score_note_array(part):
    """
    Special case for scores that does not have note id included (Schubert Sonata 664-2)
    :return:
    """
    for n in part.notes:
        if 'p0' in n.id:
            n.id = n.id.replace('p0', '')


def get_nasap_data(score_path=None, midi_path=None, alignment_path=None):
    assert not all([score_path is None, midi_path is None, alignment_path is None])
    score = pt.load_score(filename=score_path) if score_path is not None else None
    part = ps.unfold_part_maximal(pt.score.merge_parts(score)) if score is not None else None
    clean_up_score_note_array(part)
    performance = pt.load_performance_midi(filename=midi_path) if midi_path is not None else None
    alignment = pt.io.importparangonada.load_alignment_from_ASAP(
        filename=alignment_path) if alignment_path is not None else None
    return score, part, performance, alignment


import signal


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("unfold_part_alignment exceeded 4 minutes")


def unfold_with_timeout(part, alignment, timeout=240):
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)
    try:
        return (
            ps.unfold_part_alignment(part, alignment)
            .note_array()
        )
    finally:
        signal.alarm(0)


def compute_score_midi_alignment(xml_score, midi_score, alignment):
    # Kept for legacy
    raise Exception("This computes alignment between score midi and perf midi. "
                    "You probably don't need this for beat phase.")
    try:
        # score_notes = ps.unfold_part_alignment(xml_score.parts[0], alignment).note_array()
        score_notes = unfold_with_timeout(xml_score.parts[0], alignment)
    except Exception as e:
        cllog.error("Ftaking forever unfold xml")
        return None, None, None
    midi_score_notes = midi_score.note_array()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        align = putil.music.match_note_arrays(score_notes, midi_score_notes)
    return align, score_notes, midi_score_notes


float_eps = 1e-10


class PartituraHelper:
    """
    Store partitura score and create useful mapping/dict
    """

    def __init__(self, score_path=None, perf_path=None, score_midi_path=None, alignment_path=None):
        self.score_path = score_path
        self.perf_path = perf_path
        self.score_midi_path = score_midi_path
        self.alignment_path = alignment_path

        self.score_midi = pt.load_score_midi(score_midi_path) if score_midi_path else None

        self.perf_hand_map = {}
        self.score, self.part, self.performance, self.alignment = get_nasap_data(score_path, perf_path, alignment_path)
        self.align_idx = None
        # if alignment_path is not None:
        #     self.midi_score_alignment, self.score_notes, self.midi_score_notes = compute_score_midi_alignment(
        #         self.score, self.score_midi, self.alignment)

        self.perf_to_score_timemap, self.score_to_perf_timemap = None, None  # Time conversion between perf and score
        self.score_align_dict, self.perf_align_dict = None, None  # Map id to align info (match type & id if avail)
        # align dict may encounter key not found - self.alignment does not always provide complete mapping

        self.score_note_dict = None  # map sid to Note
        self.perf_note_dict = None  # map pid to (idx, PerformedNote)

        self.fast_lookup = None
        self.sid_to_mid = self.build_measure_map()

        self.build_align_info()

    def build_measure_map(self):
        assert self.part is not None
        measure_lookup = []
        for i, m in enumerate(self.part.measures):
            measure_lookup.append((m.start.t, m.end.t, i, m))
        sid_to_measure = {}
        notes = sorted(self.part.notes, key=lambda x: x.start.t)
        m_idx = 0
        for snote in notes:
            # Move pointer to the correct measure for this note's onset
            while m_idx < len(measure_lookup) and snote.start.t >= measure_lookup[m_idx][1]:
                m_idx += 1

            if m_idx < len(measure_lookup):
                sid_to_measure[snote.id] = (m_idx, measure_lookup[m_idx][3])
        return sid_to_measure

    def perf_notes(self):
        return self.performance.performedparts[0].notes

    def build_align_info(self):
        if self.contains_perf_align_info():
            self.update_align_info()  # init align info for fixing grace alignment
            self._cleanup_grace_alignments()
            self.update_align_info()  # update align info after cleanup

    def contains_perf_align_info(self):
        return self.part and self.performance and self.alignment

    def contains_score_info(self):
        return self.score and self.score_path and self.part

    def update_align_info(self):
        self.score_note_dict = build_score_note_dict(self.part)
        if self.contains_perf_align_info():
            try:
                self.perf_note_dict = build_performance_note_dict(self.performance.performedparts[0])
                self.align_idx = get_alignment_idx(self.part, self.performance, self.alignment)
                # TODO: check whether idx is used in the context of score note array. - idx is used elsewhere
                self.score_align_dict, self.perf_align_dict = get_alignment_dict(self.alignment)
                return True

            except Exception as e:
                cllog.err(e)
        return False

    def get_score_align_rate(self):
        aligned = [k for k, v in self.score_align_dict.items() if v['label'] == 'match']
        return len(aligned) / len(self.score_align_dict)

    def score_id_to_perf_note(self, sid):
        if self.score_align_dict is None:
            cllog.warn('You need to call build_align_info before using this functionality')
            return None, None
        if sid not in self.score_align_dict.keys():
            cllog.debug(f"Cannot find note id {sid} in score align dict")
            return None, None
        if self.score_align_dict[sid]['label'] != 'match':
            return None, None
        else:
            pid = self.score_align_dict[sid]['performance_id']
            if pid not in self.perf_note_dict.keys():
                cllog.err(f'Cannot find performance id {pid} in parsed MIDI file')
                return None, None
            return self.perf_note_dict[pid]

    def perf_id_to_score_note(self, pid):
        if self.perf_align_dict is None:
            cllog.warn('You need to call build_align_info before using this functionality')
            return None
        if pid not in self.perf_align_dict.keys():
            cllog.debug(f"Cannot find note id {pid} in score align dict")
            return None
        if self.perf_align_dict[pid]['label'] != 'match':
            return None
        else:
            pid = self.perf_align_dict[pid]['score_id']
            if pid not in self.score_note_dict.keys():
                cllog.err(f'Cannot find score id for a matched {pid} in parsed MIDI file')
                return None
            return self.score_note_dict[pid]

    def pid2sid(self, pid):
        if pid not in self.perf_align_dict.keys():
            return None
        sid = self.perf_align_dict[pid]['score_id']
        if sid is None:
            return None
        elif sid not in self.score_note_dict:
            cllog.warn("cannot find sid in note dict", sid)
            return None
        return sid

    def load_perf_align(self, perf_path, alignment_path):
        self.perf_path = perf_path
        self.performance = pt.load_performance_midi(filename=perf_path)
        self.alignment = pt.io.importparangonada.load_alignment_from_ASAP(filename=alignment_path)
        self.build_align_info()

        # Also load midi score to xml alignment
        # self.midi_score_alignment, self.score_notes, self.midi_score_notes = compute_score_midi_alignment(self.score,
        #                                                                                                   self.score_midi,
        #                                                                                                   self.alignment)
        # if self.midi_score_alignment is None or self.score_notes is None or self.midi_score_notes is None:
        #     return False
        return True

    def _cleanup_grace_alignments(self):
        """
        Fix main note + grace note alignment permutation error.  e.g. grace(123) main(4) -> grace(423) main(1)

        Possibly because pt puts all grace notes at the exact timing as the main note's, sometimes alignment tsv can
        map one of the grace note to the performed main note when there's a grace note with the identical pitch as
        the main note's.

        This function gathers main notes with preceding grace notes, then check the corresponding alignment information.
        :return:
        """
        if not self.score_align_dict or not self.perf_align_dict:
            assert self.perf_path is not None and self.alignment_path is not None
            assert self.load_perf_align(self.perf_path, self.alignment_path)
        main_notes_with_grace = collect_main_notes_with_grace(self.part)

        # Enforce main note time
        for i_note_group, note_group in enumerate(main_notes_with_grace):
            # Make sure the main note is aligned to the latest note.
            # Swap alignment if there's a grace note with identical pitch and later onset time
            if note_group[-1] is None:
                # cllog.warn("Main note is None???")
                continue
            _, p_main_note = self.score_id_to_perf_note(note_group[-1].id)
            if p_main_note is None:
                cllog.debug('Cannot find main note during clean up')
                continue
            graces = [e for e in note_group if isinstance(e, ps.GraceNote)]
            for g in graces:
                if g.midi_pitch == p_main_note['midi_pitch']:
                    _, p_grace_note = self.score_id_to_perf_note(g.id)
                    if p_grace_note is None:
                        cllog.debug("Cannot find grace note", g.id)
                        continue
                    if p_grace_note['note_on_tick'] > p_main_note['note_on_tick']:
                        # Grace note should be earlier than the main note
                        cllog.debug('Permuting alignments...')
                        score_to_grace = self.perf_align_dict[p_grace_note['id']]
                        score_to_main = self.perf_align_dict[p_main_note['id']]
                        self.alignment[score_to_grace['align_idx']]['score_id'] = score_to_main['score_id']
                        self.alignment[score_to_main['align_idx']]['score_id'] = score_to_grace['score_id']
                        break

    # --- RUN THIS ONCE BEFORE THE LOOP ---
    def prepare_lookups(self):
        # 1. Get note array data once
        metrical_arr = self.part.note_array(include_metrical_position=True, include_time_signature=True)

        # 2. Combine all info into ONE dictionary indexed by sid
        # This prevents looking into multiple dicts/objects inside the loop
        self.fast_lookup = {}
        for row in metrical_arr:
            sid = row['id']
            if sid in self.sid_to_mid and sid in self.score_note_dict.keys():
                m_idx, measure = self.sid_to_mid[sid]
                key_sigs = list(measure.start.starting_objects.get(pt.score.KeySignature, {}).keys())
                key_sig = key_sigs[0].fifths if key_sigs else None

                m_start, m_end = measure.start.t, measure.end.t
                m_dur = m_end - m_start

                # Pre-calculate phases here if possible,
                # or just store the raw values for O(1) access
                self.fast_lookup[sid] = {
                    'onset_t': self.score_note_dict[sid].start.t,
                    'offset_t': self.score_note_dict[sid].end.t,
                    'm_start': m_start,
                    'm_dur': m_dur,
                    'm_idx': m_idx,
                    'ts': (int(row['ts_beats']), int(row['ts_beat_type'])),
                    'staff': self.score_note_dict[sid].staff,
                    'voice': self.score_note_dict[sid].voice,
                    'key': key_sig,
                }
            else:
                cllog.error(f"Prepare lookup: {sid} not found in keys")

    def parse_beat_phase(self, sid):
        """
        :param sid: score note id
        :return:
        """
        if self.fast_lookup is None:
            self.prepare_lookups()

        data = self.fast_lookup.get(sid)
        if data is None:
            cllog.error(f"Score note {sid} not found in fast lookup")
            return None

        # Calculate Phase using raw ticks
        onset_phase = (data['onset_t'] - data['m_start']) / data['m_dur']
        offset_phase = (data['offset_t'] - data['m_start']) / data['m_dur']

        dur_phase = offset_phase - onset_phase
        if offset_phase - onset_phase <= 0:
            dur_phase = 0.125
        if onset_phase <= 0 - float_eps or offset_phase <= 0 - float_eps:
            raise ValueError(f"Onset/offset phase cannot be negative. {onset_phase}, {offset_phase}")
        elif onset_phase > 1 + float_eps:
            raise ValueError(f"Onset phase out of bound. {onset_phase}")
        # Let's trust the offset phase for now.
        # 1. Assume no cross-measure tied notes with a meter change
        # offset is in percent, 1.5 means 1 tactus + 12 tatum. - duration predicted by (tactus tatum)

        return {
            'onset_phase_measure': onset_phase,
            'offset_phase_measure': offset_phase,
            'dur': dur_phase,
            'time_sig': data['ts'],
            'measure': data['m_idx'],
            'staff': data['staff'],
            'voice': data['voice'],
            'key': data['key'],
        }


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
