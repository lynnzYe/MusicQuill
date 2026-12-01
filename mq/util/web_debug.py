"""
Author: Lynn Ye
Created on: 2026/4/5
Brief: 
"""
import numpy as np
import mido

from mq.config import OUT_DIR

notearr = [
    [80, 64, 4, 4, 0.25, 0.375, 0], [68, 64, 4, 4, 0.25, 0.375, 0], [56, 64, 4, 4, 0.25, 0.375, 0],
    [44, 64, 4, 4, 0.25, 0.375, 0], [78, 64, 4, 4, 0.3125, 0.4375, 0], [76, 64, 4, 4, 0.375, 0.5, 0],
    [75, 64, 4, 4, 0.4375, 0.5625, 0], [73, 64, 4, 4, 0.5, 0.625, 0], [37, 64, 4, 4, 0.5, 0.625, 0],
    [85, 64, 4, 4, 0.5, 0.625, 0], [49, 64, 4, 4, 0.5, 0.625, 0], [75, 64, 4, 4, 0.5625, 0.6875, 0],
    [72, 64, 4, 4, 0.625, 0.75, 0], [73, 64, 4, 4, 0.6875, 0.8125, 0], [69, 64, 4, 4, 0.75, 0.875, 0],
    [66, 64, 4, 4, 0.75, 0.875, 0], [75, 64, 4, 4, 0.75, 0.875, 0], [76, 64, 4, 4, 0.8125, 0.9375, 0],
    [73, 64, 4, 4, 0.875, 1, 0], [75, 64, 4, 4, 0.9375, 1.0625, 0], [68, 64, 4, 4, 0, 0.125, 1],
    [64, 64, 4, 4, 0, 0.125, 1], [76, 64, 4, 4, 0, 0.125, 1], [78, 64, 4, 4, 0.0625, 0.1875, 1],
    [75, 64, 4, 4, 0.125, 0.25, 1],
    [76, 64, 4, 4, 0.1875, 0.3125, 1], [63, 64, 4, 4, 0.25, 0.375, 1], [66, 64, 4, 4, 0.25, 0.375, 1],
    [78, 64, 4, 4, 0.25, 0.375, 1], [80, 64, 4, 4, 0.3125, 0.4375, 1], [76, 64, 4, 4, 0.375, 0.5, 1],
    [78, 64, 4, 4, 0.4375, 0.5625, 1], [64, 64, 4, 4, 0.5, 0.625, 1], [80, 64, 4, 4, 0.5, 0.625, 1],
    [61, 64, 4, 4, 0.5, 0.625, 1], [81, 64, 4, 4, 0.5625, 0.6875, 1], [80, 64, 4, 4, 0.625, 0.75, 1],
    [85, 64, 4, 4, 0.6875, 0.8125, 1], [66, 64, 4, 4, 0.75, 0.875, 1], [61, 64, 4, 4, 0.75, 0.875, 1],
    [57, 64, 4, 4, 0.75, 0.875, 1], [78, 64, 4, 4, 0.75, 0.875, 1], [80, 64, 4, 4, 0.8125, 0.9375, 1],
    [78, 64, 4, 4, 0.875, 1, 1], [85, 64, 4, 4, 0.9375, 1.0625, 1], [76, 64, 4, 4, 0, 0.125, 2],
    [64, 64, 4, 4, 0, 0.125, 2], [56, 64, 4, 4, 0, 0.125, 2], [61, 64, 4, 4, 0, 0.125, 2],
    [78, 64, 4, 4, 0.0625, 0.1875, 2], [76, 64, 4, 4, 0.125, 0.25, 2], [85, 64, 4, 4, 0.1875, 0.3125, 2],
    [75, 64, 4, 4, 0.25, 0.375, 2], [61, 64, 4, 4, 0.25, 0.375, 2], [63, 64, 4, 4, 0.25, 0.375, 2],
    [54, 64, 4, 4, 0.25, 0.375, 2], [76, 64, 4, 4, 0.3125, 0.4375, 2], [75, 64, 4, 4, 0.375, 0.5, 2],
    [85, 64, 4, 4, 0.4375, 0.5625, 2], [49, 64, 4, 4, 0.5, 0.625, 2], [56, 64, 4, 4, 0.5, 0.625, 2],
    [73, 64, 4, 4, 0.5, 0.625, 2], [64, 64, 4, 4, 0.5, 0.625, 2], [80, 64, 4, 4, 0.5625, 0.6875, 2]
]


def scoreMeasuresToMid(notearr, tpqn=480, output_path=OUT_DIR + "/debug_web.mid"):
    """
    notearr format: [pitch, velocity, num, den, onset_p, offset_p, measure_id]
    """
    mid = mido.MidiFile(ticks_per_beat=tpqn)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    notearr = np.array(notearr)
    # Sort by measure_id first, then by onset_p to ensure chronological processing
    notearr = notearr[np.lexsort((notearr[:, 4], notearr[:, 6]))]

    events = []
    last_num, last_den = None, None

    # We need to track the absolute tick start of each measure
    # This dictionary will cache the start tick of a measure based on the previous measures' lengths
    measure_starts = {int(notearr[0, 6]): 0}

    # 1. First pass: Pre-calculate measure start times to handle gaps or jumps
    # We iterate through the unique measures present in the array
    unique_measures = np.unique(notearr[:, 6]).astype(int)
    current_tick = 0

    for i in range(len(unique_measures)):
        m_id = unique_measures[i]

        # Get the time signature for this specific measure (from the first note found)
        mask = notearr[:, 6] == m_id
        m_num = notearr[mask, 2][0]
        m_den = notearr[mask, 3][0]

        measure_starts[m_id] = current_tick

        # Increment current_tick by the full duration of this measure
        quarters_per_measure = m_num * (4 / m_den)
        current_tick += int(round(quarters_per_measure * tpqn))

    # 2. Second pass: Create MIDI events
    for note in notearr:
        pitch, vel, num, den, onset_p, offset_p, m_id = note
        m_id = int(m_id)

        # Time Signature Change handling
        if num != last_num or den != last_den:
            track.append(mido.MetaMessage('time_signature',
                                          numerator=int(num),
                                          denominator=int(den),
                                          time=0))
            last_num, last_den = num, den

        # Calculate ticks relative to the start of the specific measure
        q_per_m = num * (4 / den)
        m_start = measure_starts[m_id]

        # Absolute ticks = Measure Start + (Percent * Measure Length in Ticks)
        on_tick = m_start + int(round(onset_p * q_per_m * tpqn))
        off_tick = m_start + int(round(offset_p * q_per_m * tpqn))

        events.append({'t': 'on', 'p': int(pitch), 'v': int(vel), 'tick': on_tick})
        events.append({'t': 'off', 'p': int(pitch), 'v': 0, 'tick': off_tick})

    # 3. Sort and convert to delta times
    events.sort(key=lambda x: (x['tick'], x['t'] == 'on'))

    last_tick = 0
    for e in events:
        delta = max(0, e['tick'] - last_tick)
        track.append(mido.Message('note_on' if e['t'] == 'on' else 'note_off',
                                  note=e['p'], velocity=e['v'], time=delta))
        last_tick = e['tick']

    mid.save(output_path)
    return mid


def main():
    scoreMeasuresToMid(notearr)
    # print("Hello, world!")


if __name__ == "__main__":
    main()
