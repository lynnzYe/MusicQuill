"""
Author: Lynn Ye
Created on: 2026/3/4
Brief: tokenize note sequence w/ beat phase gt labels using AMT framework

Token types:
- event tokens (arrival-time tokenization of note events)
    - notes: one triplet of tokens: [time, duration, pitch]
    - rest: one triplet of tokens: [time, duration=0, special pitch] and special pitch (the last token in event block)
- beat phase tokens (control tokens):
    - SOB (start of beat prediction)
    - downbeat token
    - beat token
    - phase token
    - EOB (end of beat prediction)
- special tokens:
    - AR: autoregressively predict pitches
    - ONB: online beat phase tracking with zero architectural latency
    - ANTB: beat phase tracking with small lookahead
"""

import numpy as np

from mq.config import MAX_TIME, MAX_PIANO_PITCH, MIN_PIANO_PITCH, MAX_DUR, TIME_RESOLUTION

TOKEN_ORDER = {
    'event_token': 0,
    'bp_token': 1,
    'special': 3
}

TOKEN_NUM_DICT = {
    'time': MAX_TIME,
    'dur': MAX_DUR,
    'pitch': MAX_PIANO_PITCH - MIN_PIANO_PITCH + 1,
    'db': 1,
    'b': 6,
    'bp': 24,  # start with 24 quantized beat phase (covers triplets & dotted 16th. but not e.g. quintuplets)
    'special': 3
}


def vocab_size():
    return sum([v for v in TOKEN_NUM_DICT.values()])


def time_token(time):
    """
    :param time: in seconds
    :return:
    """
    quantized_time = int(round(max(0, min(time * TIME_RESOLUTION, MAX_TIME))))
    return f'<T_{quantized_time}>'


def pitch_token(pitch):
    assert MIN_PIANO_PITCH <= pitch <= MAX_PIANO_PITCH
    return f'<P_{pitch - MIN_PIANO_PITCH}>'


def dur_token(dur):
    quantized_dur = int(round(max(0, min(dur * TIME_RESOLUTION, MAX_DUR))))
    return f'<D_{quantized_dur}'


def tokenize_arp(annot_note_seq):
    """
    Autoregressive mode for note events only (delta = 0)
    :param annot_note_seq:
    :return:
    """


def tokenize_beat(annot_note_seq, delta=2):
    """
    Anticipatory mode, notes interleaved with beats according to delta (in seconds)
    :param annot_note_seq:
    :param delta: in seconds
            =0 -> online beat tracking
            in (0, k) -> anticipatory beat tracking,
            in [k, inf) -> offline seq2seq
    :return:
    """



def amt_tokenize(annot_note_seq):
    """
    Tokenize a note sequence with beat phase annotation following AMT's arrival-time tokenization method
    :param annot_note_seq:
    :return: concatenated token sequence
    """
    assert np.max(annot_note_seq[:, -1] - annot_note_seq[:, 0]) < MAX_TIME, \
        'amt cannot handle note seq with total duration longer than max time'


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
