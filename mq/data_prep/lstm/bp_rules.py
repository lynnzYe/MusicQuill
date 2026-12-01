"""
Author: Lynn Ye
Created on: 2026/3/11
Brief: 
"""

tolerance = 0.07

AN_PID = 0  # performance note id, corresponds to note_seq[id, :] = midi_to_note_seq(...)
AN_ONSET = 1  # Onset percentage in a measure
AN_OFFSET = 2  # Offset percentage in a measure (noisy and buggy, do not use)
AN_TSNUM = 3  # time signature numerator
AN_TSDENOM = 4  # time signature denominator
AN_MID = 5  # Measure id
AN_INTP = 6  # Is interpolated or not

TACTUS_MAP = {
    2: {
        1: 1,  # Scriabin Sonata No. 5
        2: 4,
        3: 3,  # Bach WTC Book 2 No. 11 Prelude
        4: 4,  # Schubert Impromptu Gb Maj (D.899 No. 3)
    },
    4: {
        1: 1,  # Ravel Miroirs, 3
        2: 4,  # Beethoven The Hunt mvt. II
        3: 3,
        4: 4,
        5: 5,  # Ravel Miroirs, 3
        6: 2,
        8: 4
    },
    8: {
        3: 1,
        4: 4,  # Debussy
        5: 5,  # Scriabin Sonata No. 5
        6: 2,
        8: 4,
        9: 3,
        12: 4
    },
    16: {
        6: 2,  # Bach WTC Book 2 No. 11 Fugue!
        8: 2,
        9: 3,  # ?
        12: 4,  # Beethoven Sonata No. 31 mvt. 3 and Islamey, Bach
        16: 4,
        24: 4,  # Bach WTC Book 1 No. 15 Prelude!
    }
}

TACTUS_MAP_PLUS = {
    2: {
        1: 1,  # Scriabin Sonata No. 5
        2: 4,
        3: 3,  # Bach WTC Book 2 No. 11 Prelude
        4: 4,  # Schubert Impromptu Gb Maj (D.899 No. 3)
    },
    4: {
        1: 1,  # Ravel Miroirs, 3
        2: 4,  # Beethoven The Hunt mvt. II
        3: 3,
        4: 4,
        5: 5,  # Ravel Miroirs, 3
        6: 2,  # Brahms Symphony No. 3
        8: 4
    },
    8: {
        3: 1,
        4: 4,  # Debussy
        5: 5,  # Scriabin Sonata No. 5
        6: 2,
        8: 4,
        9: 3,
        12: 4,
        15: 5,
    },
    16: {
        6: 2,  # Bach WTC Book 2 No. 11 Fugue!
        8: 4,
        9: 3,  # ?
        12: 4,  # Beethoven Sonata No. 31 mvt. 3 and Islamey, Bach
        16: 4,
        24: 4,  # Bach WTC Book 1 No. 15 Prelude!
    }
}

METER_TO_TACTUS = {
    2: {  # We should never run into denominator=2 case. Our meter heuristic only handles n/4 or n/8 for simple/compound
        1: 1,  # Scriabin Sonata No. 5
        2: 2,
        3: 3,  # Bach WTC Book 2 No. 11 Prelude
        4: 4,  # Schubert Impromptu Gb Maj (D.899 No. 3)
    },
    4: {
        1: 1,  # Ravel Miroirs, 3
        2: 2,  # [NOTICE] During training we set this to 2:4, then during inference our model should never predict 2/4!
        # Because offline model should never run into this situation,
        # We set it to 2:2 to accommodate online model's prediction (which can be in 2/4)
        # 2: 4,
        # This is the original setting for our offline model's training, and seems to alleviate weird wait issues?
        3: 3,
        4: 4,
        5: 5,  # Ravel Miroirs, 3
        6: 2,
        8: 4
    },
    8: {
        3: 1,
        4: 4,  # Debussy
        5: 5,  # Scriabin Sonata No. 5
        6: 2,
        8: 4,
        9: 3,
        12: 4
    },
    16: {
        6: 2,  # Bach WTC Book 2 No. 11 Fugue!
        8: 2,
        9: 3,  # ?
        12: 4,  # Beethoven Sonata No. 31 mvt. 3 and Islamey, Bach
        16: 4,
        24: 4,  # Bach WTC Book 1 No. 15 Prelude!
    }
}

# Below are the configurations for new end-to-end model

METER_MAP_PLUS = {  # Limit meter vocab for simplicity & tactus coherence
    2: {
        1: [1, 4],
        2: [4, 4],
        3: [3, 4],
        4: [4, 4],
    },
    4: {
        1: [1, 4],
        2: [2, 4],
        3: [3, 4],
        4: [4, 4],
        5: [5, 4],
        6: [6, 8],
        8: [4, 4],
    },
    8: {
        3: [3, 8],
        4: [2, 4],
        5: [5, 4],
        6: [6, 8],
        8: [4, 4],
        9: [9, 8],
        12: [12, 8],
    },
    16: {
        6: [6, 8],
        8: [2, 4],
        9: [3, 4],
        12: [12, 8],
        16: [4, 4],
        24: [12, 8],
    }
}

SUPPORTED_NORMED_METERS_PLUS = {
    (1, 4): 0,  # mapping type to idx
    (2, 4): 1,
    (3, 4): 2,
    (4, 4): 3,
    (5, 4): 4,
    (3, 8): 5,
    (6, 8): 6,
    (9, 8): 7,
    (12, 8): 8,
    # ('keep', 'keep'): 9,  # Special token for keeping the previous meter.
}
IDX_TO_METER = {v: k for k, v in SUPPORTED_NORMED_METERS_PLUS.items()}

METER_TO_TACTUS_PLUS = {  # 27 vocab
    0: 1,
    1: 4,
    2: 3,  # Our resolution for 2/4, 4/8, 8/16 is 4 tactus beats
    3: 4,
    4: 5,
    5: 1,
    6: 2,
    7: 3,
    8: 4,
}

# Column idx in label np array
PLS_TACTUS = 0
PLS_TATUM = 1
PLS_DUR_TACTUS = 2
PLS_DUR_TATUM = 3
PLS_METER_IDX = 4
PLS_KEY_IDX = 5
PLS_STAFF_IDX = 6
PLS_VOICE_IDX = 7


# Helper functions

def ts_to_n_tactus(num, denom):
    """
    return the tactus (number of prominent beats) of a given time signature
    e.g. n_tactus(12/8) == n_tactus(4/4) == 4
    :param num: numerator
    :param denom: denominator
    :return:
    """
    tup = TACTUS_MAP.get(denom, None)
    if tup is None:
        return None
    res = tup.get(num, None)
    return res


def ts_to_n_tactus_plus(num, denom):
    """
    return the tactus (number of prominent beats) of a given time signature
    e.g. n_tactus(12/8) == n_tactus(4/4) == 4
    :param num: numerator
    :param denom: denominator
    :return:
    """
    tup = TACTUS_MAP_PLUS.get(denom, None)
    if tup is None:
        return None
    res = tup.get(num, None)
    return res


def check_time_signatures():
    all_signatures = {(2.0, 4.0), (1.0, 2.0), (3.0, 4.0), (12.0, 16.0), (5.0, 4.0), (24.0, 16.0), (6.0, 4.0),
                      (9.0, 8.0), (6.0, 16.0), (2.0, 2.0), (3.0, 2.0), (12.0, 8.0), (4.0, 4.0), (3.0, 8.0), (5.0, 8.0),
                      (6.0, 8.0), (1.0, 4.0), (4.0, 2.0), (4.0, 8.0)}

    for s in all_signatures:
        assert ts_to_n_tactus(s[0], s[1]) is not None


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
