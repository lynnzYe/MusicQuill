"""
Author: Lynn Ye
Created on: 2026/3/9
Brief: 
"""
import pickle as pkl
from pathlib import Path
import pretty_midi as pm
import mido
import numpy as np
import partitura as pt
import bisect
from mq.config import MAX_PIANO_PITCH, MIN_PIANO_PITCH
from mq.data_prep.lstm.bp_rules import ts_to_n_tactus
from mq.data_prep.nasap.parse_beat_phase_data import AN_ONSET, AN_TSNUM, AN_TSDENOM, AN_INTP


def midi_to_note_seq(midi_path):
    """
    Get note sequence from midi file.
    Note sequence is in a list of (pitch, onset, duration, velocity) tuples, in np.array.
    """
    note_array = pt.midi_to_notearray(str(Path(midi_path)))

    if len(note_array) == 0:
        raise ValueError("Flawed midi: no notes found")
    note_sequence = np.array([
        (note["pitch"],
         note["onset_sec"],
         note["duration_sec"],
         note["velocity"])
        for note in note_array
    ], dtype=float)
    return note_sequence


def note_seq_to_midi(note_array, ticks_per_beat=480, tempo=500000):
    """
    Convert note array to a MIDI file using mido - will skip ghost notes
    :param note_array:
    :param ticks_per_beat:
    :param tempo:
    :return:
    """
    note_array = np.array(note_array, dtype=float)
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # Helper: convert seconds → MIDI ticks
    def sec_to_ticks(seconds):
        beats = (seconds * 1e6) / tempo
        return int(round(beats * ticks_per_beat))

    # Sort by onset time
    note_array = note_array[note_array[:, 1].argsort()]

    # Build events
    events = []
    for pitch, onset, duration, velocity in note_array:
        start_tick = sec_to_ticks(onset)
        end_tick = sec_to_ticks(onset + duration)
        events.append((start_tick, 'note_on', int(pitch), int(velocity)))
        events.append((end_tick, 'note_off', int(pitch), 0))

    # Sort events by tick
    events.sort(key=lambda e: e[0])

    # Write events with delta times
    last_tick = 0
    for tick, event_type, pitch, velocity in events:
        delta = tick - last_tick
        track.append(mido.Message(event_type, note=pitch, velocity=velocity, time=delta))
        last_tick = tick
    return mid


def extract_annot_note_seq(midi_path, annot_path, keep_annot_indices=(AN_ONSET, AN_TSNUM, AN_TSDENOM)):
    """
    Given performance and beat phase annotation
    - convert it to note array with additional columns
    - may filter those with interpolated phase annot

    Careful! use annot_data's note id to find matching note array
    """
    ns = midi_to_note_seq(midi_path)
    annot_data = pkl.load(open(annot_path, 'rb'))
    assert len(ns) == len(annot_data), 'annotation must have same number of performance events as input midi'
    annot_data = annot_data[annot_data[:, 0].argsort()]
    note_mask = annot_data[:, AN_INTP] == 0
    filtered_ns = ns[note_mask]
    clean_annot_data = annot_data[note_mask]  # filter interpolated data

    return np.concatenate([filtered_ns, clean_annot_data[:, keep_annot_indices]], axis=1)


def load_cpm_score_midi(midi_path, ):
    pass


def sonify_beats(beats, sr, num_samples=-1, phase=None):
    midi = pm.PrettyMIDI()
    click = pm.Instrument(program=0, is_drum=True)
    for i, t in enumerate(beats):
        beat_pitch = 33 + phase[i]
        if phase[i] == 0:
            beat_pitch = 34  # 1st Metronome click, accent or downbeat sound
        elif phase[i] == 1:
            beat_pitch = 33  # 2nd Metronome click, non-accented sound
        click.notes.append(pm.Note(
            velocity=100,
            pitch=beat_pitch,
            start=t,
            end=t + 0.1)
        )
    midi.instruments.append(click)
    audio = midi.fluidsynth(fs=sr)
    audio = audio[:num_samples]
    if len(audio) < num_samples:
        audio = np.pad(audio, (0, num_samples - len(audio)))
    norm = np.max(np.abs(audio))
    if norm > 0:
        audio /= norm
    return audio


def pitch_shift_to_key_change(key_col, pitch_shift):
    """
    Adjusts key signature indices based on a chromatic pitch shift.

    Mapping:
    -5: Db (5 flats)
     0: C  (0 sharps/flats)
     6: F# (6 sharps)
    """
    # K_new = ((K_old + 7*p + 5) % 12) - 5
    # We use 7 * pitch_shift because 7 is the multiplier
    # that maps semitones to circle-of-fifth steps.

    new_key = ((key_col + 7 * pitch_shift + 5) % 12) - 5
    return new_key.astype(int)


def check_pitch_shift_bounds_and_logic():
    # Test keys from 5 flats (-5) to 6 sharps (6)
    original_keys = np.arange(-5, 7)

    # Test a wide range of semitone shifts (-24 to 24)
    for shift in range(-24, 25):
        shifted_keys = pitch_shift_to_key_change(original_keys, shift)

        # 1. Range Constraint Check
        assert np.all(shifted_keys >= -5), f"Lower bound violation at shift {shift}"
        assert np.all(shifted_keys <= 6), f"Upper bound violation at shift {shift}"

        # 2. Octave Invariance Check
        if shift % 12 == 0:
            np.testing.assert_array_equal(
                shifted_keys, original_keys,
                err_msg=f"Octave shift {shift} should not change key signature"
            )

        # 3. Circle of Fifths direction check
        # A shift of +7 semitones (Perfect 5th) should result in Key + 1 step
        # We use modulo 12 for the expected step because +6 can wrap to -5
        plus_7_shift = pitch_shift_to_key_change(original_keys, 7)
        for i, val in enumerate(original_keys):
            expected = ((val + 1 + 5) % 12) - 5
            assert plus_7_shift[i] == expected, f"Perfect 5th shift logic failed for key {val}"

        minus_7_shift = pitch_shift_to_key_change(original_keys, -7)
        for i, val in enumerate(original_keys):
            expected = ((val - 1 + 5) % 12) - 5
            assert minus_7_shift[i] == expected, f"Perfect 5th downward logic failed for key {val}"

        plus_3_shift = pitch_shift_to_key_change(original_keys, 3)
        for i, val in enumerate(original_keys):
            expected = ((val - 3 + 5) % 12) - 5
            assert plus_3_shift[i] == expected, f"Min 3rd up = 3 circ down {val}"

        plus_4_shift = pitch_shift_to_key_change(original_keys, 4)
        for i, val in enumerate(original_keys):
            expected = ((val + 4 + 5) % 12) - 5
            assert plus_4_shift[i] == expected, f"Maj 3rd up = 4 circ up {val}"


def main():
    # extract_annot_note_seq('/Users/kurono/Documents/code/data/nasap/Schubert/Impromptu_op.90_D.899/1/Duepree08M.mid',
    #                        '/Users/kurono/Documents/code/mbt+/output/bp-annot/Schubert/Impromptu_op.90_D.899/1/Duepree08M.pkl')
    check_pitch_shift_bounds_and_logic()


if __name__ == "__main__":
    main()
