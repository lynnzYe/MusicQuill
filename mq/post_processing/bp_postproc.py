"""
Author: Lynn Ye
Created on: 2026/4/2
Brief: Implements Offline Interpolator (originally in Typescript)
- beat-phase based post-processing methods
"""
import math
import copy
import bisect
import numpy as np
import mido

from mq.data_prep.lstm.bp_rules import METER_TO_TACTUS
from mq.model.hand_separator import NaiveHandSeparator
from mq.post_processing.bp_types import BeatPoint, TACTUS_MAX_GAP_LIMIT, TACTUS_MIN_GAP_LIMIT, BpPos, BpMeasure
from mq.post_processing.key_finder import estimate_global_key_signature, fifths_to_mido_name


def rotate_right(arr, start, end):
    """
    Rotates the segment arr[start:end+1] to the right by one.
    """
    if start >= end:
        return

    temp = arr[end]
    # Manually shift only the elements in the window
    for k in range(end, start, -1):
        arr[k] = arr[k - 1]
    arr[start] = temp


def sort_beat_points_by_rotation(bps, n_lookahead=10, time_window=0.200):
    i = 0
    n = len(bps)

    while i < n - 1:
        curr = bps[i]
        nxt = bps[i + 1]

        # Is the current next note a "drop" - earlier beat point, implies measure reset?
        nxt_is_drop = (nxt.tactus < curr.tactus) or \
                      (nxt.tactus == curr.tactus and nxt.tatum < curr.tatum)

        found_idx = -1
        for j in range(i + 2, min(i + 2 + n_lookahead, n)):
            cand = bps[j]
            if cand.timestamp - curr.timestamp > time_window:
                break

            # Rule 1: Candidate must be a valid musical successor to 'curr'
            is_valid_successor = (cand.tactus > curr.tactus) or \
                                 (cand.tactus == curr.tactus and cand.tatum >= curr.tatum)

            if is_valid_successor:
                # Rule 2: Is it "Better" than our current 'nxt'?
                if nxt_is_drop:
                    # If next is a drop, any valid successor is better than a drop.
                    found_idx = j
                    break
                else:
                    # If next is NOT a drop, only pull candidate if it is strictly earlier than nxt
                    is_better_than_nxt = (cand.tactus < nxt.tactus) or \
                                         (cand.tactus == nxt.tactus and cand.tatum < nxt.tatum)
                    if is_better_than_nxt:
                        found_idx = j
                        break

        if found_idx != -1:
            rotate_right(bps, i + 1, found_idx)
            # Re-check this index to see if another note needs to be pulled in
            continue

        i += 1
    return bps


def repair_tactus_collapse(sorted_bps: list[BeatPoint], tactus_per_measure: int = 4):
    """
    Sometimes bp model can predict all zero tactus.
    This is a possibility, because we defined 3/8 to be 1 tactus (maybe could be 3, better)
    This function address places wheer tactus does not increment at all despite tatum and time change

    :param sorted_bps:
    :param tactus_per_measure:
    :return:
    """

    if not sorted_bps:
        return []

    # 1. Work on a copy
    repaired_bps = [copy.copy(bp) for bp in sorted_bps]

    # Track the cumulative offset we are applying
    running_offset = 0

    for i in range(1, len(repaired_bps)):
        # We compare the RAW original values to see the model's behavior
        raw_prev = sorted_bps[i - 1]
        raw_curr = sorted_bps[i]

        # Determine if a beat boundary occurred (Tatum reset)
        is_tatum_reset = (raw_curr.tatum < raw_prev.tatum or
                          (raw_curr.tatum == raw_prev.tatum
                           and TACTUS_MAX_GAP_LIMIT > raw_curr.timestamp - raw_prev.timestamp > TACTUS_MIN_GAP_LIMIT))

        if is_tatum_reset:
            # If the model didn't change the tactus during a tatum reset,
            # it's "stuck", so we increment our manual offset.
            if raw_curr.tactus == raw_prev.tactus:
                running_offset = (running_offset + 1) % tactus_per_measure
            else:
                # If the model DID change the tactus, it's back in sync.
                # We reset our manual offset to 0.
                running_offset = 0

        # Apply the sticky offset to EVERY token in this segment
        if running_offset != 0:
            repaired_bps[i].tactus = (raw_curr.tactus + running_offset) % tactus_per_measure

    return repaired_bps


def compute_bp_pos(beat_points):
    # sorted_bps = sort_beat_points_problematic(beat_points)
    # sorted_bps = sort_beat_points_2stage(beat_points)
    # sorted_bpts = sort_beat_points_structural(beat_points)
    sorted_bpts = sort_beat_points_by_rotation(beat_points)
    # sorted_bpts = sort_beat_points_by_metrical_distance(beat_points)
    sorted_bpts = repair_tactus_collapse(sorted_bpts)
    bp_positions = []

    i = 0
    while i < len(sorted_bpts):
        current_bp = sorted_bpts[i]
        group = [current_bp]

        j = i + 1
        while j < len(sorted_bpts):
            next_bp = sorted_bpts[j]
            time_gap = abs(next_bp.timestamp - sorted_bpts[j - 1].timestamp)

            if time_gap > TACTUS_MAX_GAP_LIMIT: break

            is_same_pos = (next_bp.tactus == current_bp.tactus and
                           next_bp.tatum == current_bp.tatum)

            if is_same_pos:
                group.append(next_bp)
                j += 1
            else:
                break

        median_ts = np.median([bp.timestamp for bp in group])
        assert current_bp.tactus <= 5 and current_bp.tatum <= 24
        bp_positions.append(BpPos(
            tactus=current_bp.tactus,
            tatum=current_bp.tatum,
            beatpoints=group,
            timestamp=float(median_ts),
            is_anchor=any(bp.is_anchor for bp in group)
        ))
        i = j
    return bp_positions


def slice_into_measures_v2(bp_positions):
    if not bp_positions: return []

    # Calculate global tempo (msPB / seconds per beat)
    beat_gaps = []
    tmp_anchors = [p for p in bp_positions if p.tatum == 0]

    for i in range(1, len(tmp_anchors)):
        prev, curr = tmp_anchors[i - 1], tmp_anchors[i]
        if curr.tactus > prev.tactus:
            num_beats = curr.tactus - prev.tactus
            beat_gaps.append((curr.timestamp - prev.timestamp) / num_beats)

    global_spb = np.median(beat_gaps) if beat_gaps else 1.0

    measures = []
    curr_measure_pos = []
    ambiguous_indices = []  # Indices of measures needing a meter update

    for i in range(len(bp_positions)):
        curr = bp_positions[i]
        next_bp = bp_positions[i + 1] if i + 1 < len(bp_positions) else None
        curr_measure_pos.append(curr)

        # 1. End of measure detection
        is_new_measure = False
        if not next_bp:
            is_new_measure = True
        elif (next_bp.tactus < curr.tactus) or \
                (next_bp.tactus == curr.tactus and next_bp.tatum < curr.tatum) or \
                (next_bp.tactus == curr.tactus and next_bp.tatum == curr.tatum and
                 next_bp.timestamp - curr.timestamp > TACTUS_MAX_GAP_LIMIT):
            is_new_measure = True
        else:
            # [new logic] check for e.g. consecutive 0 that should've be a new measure
            logical_dist = (next_bp.tactus - curr.tactus) + next_bp.tatum / 24.0 - curr.tatum / 24.0
            actual_gap = next_bp.timestamp - curr.timestamp

            if logical_dist > 0:
                pass # Fix: do not consider 00, 10 new measure case
                # expected_time_gap = logical_dist * global_spb
                # if actual_gap >= 4.0 * expected_time_gap:
                #     is_new_measure = True
            elif logical_dist == 0:
                # If distance is exactly 0, rely on the static limit to prevent tiny onset gaps from triggering a split
                if actual_gap > 0.9:
                    is_new_measure = True

        if not is_new_measure: continue

        # 2. Local Meter Inference
        inferred_upper = 0
        if next_bp and next_bp.timestamp - curr.timestamp <= TACTUS_MAX_GAP_LIMIT:
            # We have a valid 'next' to calculate the gap
            curr_base_time = curr.timestamp - ((curr.tatum / 24.0) * global_spb if curr.tatum > 0 else 0)
            gap_time = next_bp.timestamp - curr_base_time
            inferred_upper = int(max(curr.tactus + 1, min(5, round(gap_time / global_spb))))

        # Create the measure
        m_idx = len(measures)
        new_measure = BpMeasure(list(curr_measure_pos), [inferred_upper, 4], inferred_upper)
        measures.append(new_measure)
        curr_measure_pos = []

        # 3. Efficient Backfill
        if inferred_upper == 0:
            # Mark this index as "to be filled"
            ambiguous_indices.append(m_idx)
        else:
            # We found a valid meter! Fill all previous ambiguous measures
            while ambiguous_indices:
                idx = ambiguous_indices.pop()
                measures[idx].meter = [inferred_upper, 4]
                measures[idx].n_tactus = inferred_upper
        assert inferred_upper <= 5

    return measures


def refine_meter(measures):
    if not measures:
        return []

    refined = []
    # Initialize with a sensible default or the first measure's hint
    # Assume simple (4/4) unless the first measure proves otherwise
    last_is_compound = False

    for m in measures:
        simple_votes = 0
        compound_votes = 0
        num = int(m.meter[0])

        for pos in m.bp_positions:
            # Skip the downbeat as it provides no subdivisional info
            if pos.tatum == 0:
                continue

            # Compound Logic: 24 tatums per tactus.
            # In 6/8, eighth notes fall at tatums 0, 8, 16.
            if pos.tatum % 8 == 0:
                compound_votes += 3

            # Simple Logic: In 4/4, eighths at 0, 12. Sixteenths at 0, 6, 12, 18.
            # We filter out 12 because it's a shared "neutral" point (half-tactus).
            if pos.tatum % 6 == 0 and pos.tatum % 12 != 0:
                simple_votes += 2
            elif pos.tatum % 12 == 0:
                simple_votes += 0.5  # Prefer simple if mostly 12

            # Triplets in simple time usually land on 8 and 16,
            # which is why we need the "Strong Vote" threshold.

        # --- Decision Logic with Hysteresis ---
        # 1. Calculate if there is a "Strong" mandate to switch
        strong_compound = compound_votes > (simple_votes * 2)
        strong_simple = simple_votes > (compound_votes * 2)

        # 2. Determine current state
        if last_is_compound:
            # If we were compound, only switch to simple if simple is overwhelmingly stronger
            if strong_simple:
                current_is_compound = False
            else:
                current_is_compound = True
        else:
            # If we were simple, only switch to compound if compound is overwhelmingly stronger
            if strong_compound:
                current_is_compound = True
            else:
                current_is_compound = False

        # 3. Apply the meter
        assert num <= 5
        if current_is_compound:
            m.meter = [num * 3, 8]
        else:
            m.meter = [num, 4]

        last_is_compound = current_is_compound
        refined.append(m)

    return refined


def compute_global_tactus_map(measures):
    """
    Creates a mapping of timestamp -> global_tactus for interpolation.
    """
    ts_to_gt = []  # List of (timestamp, global_tactus)
    cumulative_base = 0.0

    for m in measures:
        for pos in m.bp_positions:
            # Calculate fractional tactus within this specific measure
            local_gt = pos.tactus + (pos.tatum / 24.0)
            ts_to_gt.append((pos.timestamp, cumulative_base + local_gt))

        # Advance the base by the inferred number of tactus in this measure
        # e.g., if it's 4/4, we add 4.
        cumulative_base += m.n_tactus

    return sorted(ts_to_gt)


def get_floor_tactus(target_ts, gt_map):
    """
    Finds the Global Tactus of the BpPos immediately preceding (or at) target_ts.
    gt_map: list of (timestamp, global_tactus)
    """
    # 1. Extract timestamps for bisection
    timestamps = [item[0] for item in gt_map]

    # 2. bisect_right finds the insertion point after any existing entries
    # If target_ts is 500 and timestamps has [400, 500, 600], idx will be 2.
    idx = bisect.bisect_right(timestamps, target_ts)

    # If idx is 0, the target is before the first BpPos
    if idx == 0:
        return gt_map[0][1]

    # The 'floor' is always the element at idx - 1
    return gt_map[idx - 1][1]


def update_note_durations_heuristic(measures, bp_poss):
    """
    Refined duration heuristic:
    - Tracks two staves (hands) separately.
    - Fills gaps < 0.5 tactus (removes short rests).
    - Extends large gaps (> 0.5) by half, rounding to 0.5 tactus increments.
    """
    # 1. Map timestamps to global tactus
    gt_map = compute_global_tactus_map(measures)

    # 2. Filter bp_poss into two streams while maintaining original references
    # hand 0 = Right, hand 1 = Left
    hand_streams = {0: [], 1: []}
    for pos in bp_poss:
        # Check if this position has any notes for hand 0 or hand 1
        rh_notes = [bp for bp in pos.beatpoints if bp._hand == 0]
        lh_notes = [bp for bp in pos.beatpoints if bp._hand == 1]

        # We create "virtual" positions for each hand that point back
        # to the actual BeatPoint objects.
        if rh_notes:
            hand_streams[0].append({'timestamp': pos.timestamp, 'notes': rh_notes})
        if lh_notes:
            hand_streams[1].append({'timestamp': pos.timestamp, 'notes': lh_notes})

    # 3. Process each hand independently
    for hand_idx in [0, 1]:
        stream = hand_streams[hand_idx]
        for i in range(len(stream)):
            curr_item = stream[i]
            curr_notes = curr_item['notes']
            curr_start_bp = get_floor_tactus(curr_item['timestamp'], gt_map)
            curr_start_t = curr_item['timestamp']

            # --- Handle Last Note ---
            if i + 1 >= len(stream):
                for bp in curr_notes:
                    offset_bp = get_floor_tactus(bp.timestamp + bp.duration, gt_map)
                    bp._duration_tactus = max(1.0, offset_bp - curr_start_bp)
                continue

            next_item = stream[i + 1]
            next_start_bp = get_floor_tactus(next_item['timestamp'], gt_map)

            # --- CHORD LOGIC ---
            max_orig_offset_bp = 0.0
            max_actual_duration_ms = 0.0

            # We need to store individual note durations for the grace note check
            note_data = []

            for bp in curr_notes:
                off_bp = get_floor_tactus(bp.timestamp + bp.duration, gt_map)
                actual_dur_ms = bp.duration

                note_data.append({
                    'bp_ref': bp,
                    'off_bp': off_bp,
                    'dur_ms': actual_dur_ms
                })

                if off_bp > max_orig_offset_bp:
                    max_orig_offset_bp = off_bp
                if actual_dur_ms > max_actual_duration_ms:
                    max_actual_duration_ms = actual_dur_ms

            gap = next_start_bp - max_orig_offset_bp
            curr_max_dur_bp = max_orig_offset_bp - curr_start_bp

            # --- Extension Heuristic (Main Chord) ---
            if gap <= 0:
                new_chord_duration = next_start_bp - curr_start_bp
            elif gap < 0.5 or (curr_max_dur_bp <= 0.25 and gap <= 0.5):
                new_chord_duration = next_start_bp - curr_start_bp
            else:
                extension = min(2, gap / 2.0)
                raw_new_dur = curr_max_dur_bp + extension
                new_chord_duration = math.ceil(raw_new_dur * 2) / 2
                new_chord_duration = min(new_chord_duration, next_start_bp - curr_start_bp)

            # --- Final Assignment with Corrected Grace Note Detection ---
            for item in note_data:
                bp = item['bp_ref']

                # Ratio of this note's MS duration to the longest note in the chord
                # Avoid division by zero if max_actual_duration_ms is 0
                dur_ratio = (item['dur_ms'] / max_actual_duration_ms) if max_actual_duration_ms > 0 else 1.0

                # GRACE NOTE HEURISTIC:
                # 1. Must be significantly shorter than the main chord notes (e.g., < 15%)
                # 2. Must be an objectively short duration in tactus units (e.g., < 0.2)
                is_grace_note = ((dur_ratio < 0.1) and (item['off_bp'] - curr_start_bp < 0.2)
                                 and max_actual_duration_ms > 0.5)

                if is_grace_note:
                    bp._duration_tactus = 0.125
                else:
                    # Ensure normal notes at least have a visible duration
                    bp._duration_tactus = max(0.125, new_chord_duration)


def pm2s_refined(note_matrix, ticks_per_beat=480, hand_separator=None) -> mido.MidiFile:
    """
    Convert note matrix to a score MIDI

    Note matrix: [pitch, onset, duration, velocity, tactus, tatum]

    - Onset position computed via post-processing the tactus/tatum labels
    - Staff assignment heuristically interpolated (NaiveHandSeparator - online)
    - Duration heuristically interpolated (remove 16th rest, extend note duration if too short)

    Relies on the definition of tactus / tatum. See METER_TO_TACTUS

    :param note_matrix:
    :param ticks_per_beat:
    :param hand_separator:
    :return:
    """
    fifths = estimate_global_key_signature(note_matrix)  # Krumhansl-Schmuckler
    bps = []
    if hand_separator is None:
        hand_separator = NaiveHandSeparator(alpha=0.2)
    for row in note_matrix:
        hand = hand_separator.classify(row[0])
        bps.append(BeatPoint(
            pitch=int(row[0]), timestamp=float(row[1]), duration=float(row[2]),
            velocity=int(row[3]), tactus=int(row[4]), tatum=int(row[5]), is_anchor=False,
            _duration_tactus=0, _hand=hand, meter=-1  # placeholder
        ))

    bp_pos_list = compute_bp_pos(bps)
    # measures = refine_meter(slice_into_measures(bp_pos_list))
    measures = refine_meter(slice_into_measures_v2(bp_pos_list))
    # update_note_durations_in_tactus(measures, bps)
    update_note_durations_heuristic(measures, bp_pos_list)

    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    # Create two tracks: 0 for Right Hand, 1 for Left Hand
    right_track = mido.MidiTrack()
    left_track = mido.MidiTrack()
    mid.tracks.extend([right_track, left_track])

    right_events = [{'type': 'key_sig', 'fifths': fifths, 'tick': 0}]
    left_events = [{'type': 'key_sig', 'fifths': fifths, 'tick': 0}]

    current_total_ticks = 0  # Track absolute ticks directly for safety
    last_meter = [None, None]

    for i, measure in enumerate(measures):
        num, den = measure.meter

        # 1. Determine scaling: how many denominator units per tactus?
        # Default to 1 if mapping is missing
        n_beats_per_tactus = num / METER_TO_TACTUS.get(den, {}).get(num, 1)

        # 2. Add Time Signature (at the start of the measure, for both tracks)
        if measure.meter != last_meter:
            for ev_list in [right_events, left_events]:
                ev_list.append({'type': 'time_sig', 'num': num, 'den': den, 'tick': int(current_total_ticks)})
            last_meter = measure.meter

        # 3. Process Notes
        for pos in measure.bp_positions:
            # The progress within the measure in terms of the denominator unit:
            # (Tactus Index + Tatum Fraction) * Units per Tactus
            # Example 6/8: (Tactus 1 + 0/24) * 3 = 3rd eighth note index.
            units_in_measure = (pos.tactus + (pos.tatum / 24.0)) * n_beats_per_tactus

            # Convert to ticks.
            tick_scaler = 4.0 / den
            abs_tick = int(round(current_total_ticks + (units_in_measure * ticks_per_beat * tick_scaler)))

            for bp in pos.beatpoints:
                hand = bp._hand
                target_list = right_events if hand == 0 else left_events

                dur_ticks = int(
                    round(
                        bp._duration_tactus * n_beats_per_tactus * ticks_per_beat * tick_scaler)) if bp._duration_tactus > 0 else int(
                    ticks_per_beat * 0.25)

                target_list.append({'type': 'note_on', 'pitch': bp.pitch, 'vel': bp.velocity, 'tick': abs_tick})
                target_list.append({'type': 'note_off', 'pitch': bp.pitch, 'vel': 0, 'tick': abs_tick + dur_ticks})

        # 4. Advance measure offset
        # A measure of 6/8 at 480 PPQ (quarter) is (6 * 480 * (4/8)) = 1440 ticks
        measure_len_ticks = num * ticks_per_beat * (4.0 / den)
        current_total_ticks += measure_len_ticks

    # --- FINAL ASSEMBLY ---
    def finalize_track(mido_track, event_list):
        # Sort events by tick, then type priority
        event_list.sort(
            key=lambda e: (e['tick'], 0 if e['type'] == 'time_sig' else (1 if e['type'] == 'note_off' else 2),
                           e.get('pitch', 0)))

        last_tick = 0
        for e in event_list:
            delta = max(0, int(e['tick'] - last_tick))
            if e['type'] == 'time_sig':
                mido_track.append(
                    mido.MetaMessage('time_signature', numerator=e['num'], denominator=e['den'], time=delta))
            elif e['type'] == 'key_sig':
                mido_track.append(
                    mido.MetaMessage('key_signature', key=fifths_to_mido_name(e['fifths']), time=delta))
            else:
                mido_track.append(mido.Message(e['type'], note=e['pitch'], velocity=e['vel'], time=delta))
            last_tick = e['tick']

    finalize_track(right_track, right_events)
    finalize_track(left_track, left_events)

    return mid
