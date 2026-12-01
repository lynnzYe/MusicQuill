"""
Author: Lynn Ye
Created on: 2026/4/9
Brief: Post processor from Liu et. al.'s PM2S https://archives.ismir.net/ismir2022/paper/000047.pdf
- beat based post-processing
"""
import numpy as np

# ========== data representation related constants ==========
## quantisation resolution
resolution = 0.01  # quantization resolution: 0.01s = 10ms
tolerance = 0.07  # tolerance for beat alignment: 0.05s = 50ms
ibiVocab = int(
    4 / resolution) + 1  # vocabulary size for inter-beat-interval: 4s = 4/0.01s + 1, index 0 is ignored during training

# ========== post-processing constants ==========
min_bpm = 40
max_bpm = 240
ticks_per_beat = 240


class PM2SPostProcessor:
    @staticmethod
    def pps(beat_probs, downbeat_probs, onsets, prob_thresh=0.5, penalty=1.0, method='dp'):
        """
        Post-processing with dynamic programming.

        Parameters
        ----------
        beat_probs: np.ndarray, shape=(n_notes,)
            beat probabilities at each note
        downbeat_probs: np.ndarray, shape=(n_notes,)
            downbeat probabilities at each note
        onsets: np.ndarray, shape=(n_notes,)
            onset times of each note

        Returns
        -------
        beats: np.ndarray, shape=(n_beats,)
            beat times
        """
        N_notes = len(beat_probs)

        # ========== Dynamic thrsholding ==========
        # window length in seconds
        wlen_beats = (60. / min_bpm) * 4
        wlen_downbeats = (60. / min_bpm) * 8

        # initialize beat and downbeat thresholds
        thresh_beats = np.ones(N_notes) * prob_thresh
        thresh_downbeats = np.ones(N_notes) * prob_thresh

        l_b, r_b, l_db, r_db = 0, 0, 0, 0  # sliding window indices

        for i, onset in enumerate(onsets):
            # udpate pointers
            while onsets[l_b] < onset - wlen_beats / 2:
                l_b += 1
            while r_b < N_notes and onsets[r_b] < onset + wlen_beats / 2:
                r_b += 1
            while onsets[l_db] < onset - wlen_downbeats / 2:
                l_db += 1
            while r_db < N_notes and onsets[r_db] < onset + wlen_downbeats / 2:
                r_db += 1
            # update beat and downbeat thresholds
            thresh_beats[i] = np.max(beat_probs[l_b:r_b]) * prob_thresh
            thresh_downbeats[i] = np.max(downbeat_probs[l_db:r_db]) * prob_thresh

        # threshold beat and downbeat probabilities
        beats = onsets[beat_probs > thresh_beats]
        downbeats = onsets[downbeat_probs > thresh_downbeats]

        note_beat_labels = beat_probs > thresh_beats
        note_downbeat_labels = downbeat_probs > thresh_downbeats

        # ========= Remove in-note-beats that are too close to each other =========
        beats_min = beats[np.concatenate([[True], np.abs(np.diff(beats)) > tolerance * 2])]
        beats_max = beats[::-1][np.concatenate([[True], np.abs(np.diff(beats[::-1])) > tolerance * 2])][::-1]
        beats = np.mean([beats_min, beats_max], axis=0)
        downbeats_min = downbeats[np.concatenate([[True], np.abs(np.diff(downbeats)) > tolerance * 2])]
        downbeats_max = downbeats[::-1][
            np.concatenate([[True], np.abs(np.diff(downbeats[::-1])) > tolerance * 2])][
            ::-1]
        downbeats = np.mean([downbeats_min, downbeats_max], axis=0)

        # ========= Merge downbeats to beats if they are not in beat prediction =========
        beats_to_merge = []
        for downbeat in downbeats:
            if np.min(np.abs(beats - downbeat)) > tolerance * 2:
                beats_to_merge.append(downbeat)
        beats = np.concatenate([beats, beats_to_merge])
        beats = np.sort(beats)

        if method == 'dp':
            beats = PM2SPostProcessor.beat_complement_dp(beats, penalty)
        elif method == None:
            pass

        return beats, downbeats, note_beat_labels, note_downbeat_labels

    @staticmethod
    def beat_complement_dp(beats, penalty=1.0):

        # === dynamic programming for adding out-of-note beats prediction ======
        # minimize objective function:
        #   O = sum(abs(log((t[k] - t[k-1]) / (t[k-1] - t[k-2]))))      (O1)
        #       + lam1 * insertions                                     (O2)
        #       + lam2 * deletions                                      (O3)
        #   t[k] is the kth beat after dynamic programming.
        # ======================================================================

        # ========= fill up out-of-note beats by inter-beat intervals =========
        # fill up by neighboring beats
        wlen = 5  # window length for getting neighboring inter-beat intervals (+- wlen)
        IBIs = np.diff(beats)
        beats_filled = []

        for i in range(len(beats) - 1):
            beats_filled.append(beats[i])

            # current and neighboring inter-beat intervals
            ibi = IBIs[i]
            ibis_near = IBIs[max(0, i - wlen):min(len(IBIs), i + wlen + 1)]
            ibis_near_median = np.median(ibis_near)

            for ratio in [2, 3, 4]:
                if abs(ibi / ibis_near_median - ratio) / ratio < 0.15:
                    for x in range(1, ratio):
                        beats_filled.append(beats[i] + x * ibi / ratio)
        beats = np.sort(np.array(beats_filled))

        # ============= insertions and deletions ======================
        beats_dp = [
            [beats[0], beats[1]],  # no insertion
            [beats[0], beats[1]],  # insert one beat
            [beats[0], beats[1]],  # insert two beats
            [beats[0], beats[1]],  # insert three beats
        ]
        obj_dp = [0, 0, 0, 0]

        for i in range(2, len(beats)):
            beats_dp_new = [0] * len(beats_dp)
            obj_dp_new = [0, 0, 0, 0]

            # insert x beats
            for x in range(4):
                ibi = (beats[i] - beats[i - 1]) / (x + 1)
                objs = []
                for x_prev in range(4):
                    o1 = np.abs(np.log(ibi / (beats_dp[x_prev][-1] - beats_dp[x_prev][-2])))
                    o = obj_dp[x_prev] + o1 + penalty * x
                    objs.append(o)

                x_prev_best = np.argmin(objs)
                beats_dp_new[x] = beats_dp[x_prev_best] + [beats[i - 1] + ibi * k for k in range(1, x + 1)] + [
                    beats[i]]
                obj_dp_new[x] = objs[x_prev_best]

            beats_dp = beats_dp_new
            obj_dp = obj_dp_new

        x_best = np.argmin(obj_dp)
        beats = beats_dp[x_best]
        return np.array(beats)


def beat_probs_to_beat_time(beat_probs, downbeat_probs, onset_times):
    """
    Return the beat time and whether current beat time is a downbeat.
    :param beat_probs:
    :param downbeat_probs:
    :param onset_times:
    :return:
    """
    beats, downbeats, _, _ = PM2SPostProcessor.pps(
        beat_probs, downbeat_probs, onset_times
    )

    # 1. Tactus Map: Reset counter at every downbeat
    is_downbeat = np.any(np.abs(beats[:, None] - downbeats) < 1e-4, axis=1)
    # --- REMOVE CONSECUTIVE DOWNBEATS ---
    # If we have [True, True], the second one is ignored.
    # We ensure a '1' is followed by a '0' if no beats elapsed.
    for i in range(1, len(is_downbeat)):
        if is_downbeat[i] and is_downbeat[i - 1]:
            is_downbeat[i] = False
    return beats, is_downbeat


def beat_prob_to_note_matrix(midiseq, beat_probs, downbeat_probs):
    # Post-process beats/downbeats
    beats, is_downbeat = beat_probs_to_beat_time(beat_probs, downbeat_probs, midiseq[:, 1])

    tactus_map = np.zeros(len(beats), dtype=int)
    count = 0
    for i in range(len(beats)):
        if is_downbeat[i]:
            count = 0
        else:
            count += 1
        tactus_map[i] = count

    onsets = midiseq[:, 1]
    idx_next = np.searchsorted(beats, onsets)

    # 2. Handle Boundary Masks
    before_start = idx_next == 0
    after_end = idx_next >= len(beats)

    # Clip for safe indexing
    idx_next_safe = np.clip(idx_next, 1, len(beats) - 1)
    idx_prev_safe = idx_next_safe - 1

    # 3. Interpolation
    prev_b = beats[idx_prev_safe]
    next_b = beats[idx_next_safe]

    # Avoid div by zero for notes outside beat range
    denom = next_b - prev_b
    denom[denom == 0] = 1.0
    tol = 0.07

    rel_pos = (onsets - prev_b) / denom
    tatum_raw = rel_pos * 24

    # 4. Hybrid Rounding (Standard + Musical Gravity)
    preferred = np.array([0, 4, 6, 8, 12, 16, 18, 20, 24])

    tatum_standard = np.round(tatum_raw).astype(int)

    # Calculate distance to musical grid
    diffs = np.abs(tatum_raw[:, None] - preferred)
    dist_to_pref = np.min(diffs, axis=1)
    tatum_pref = preferred[np.argmin(diffs, axis=1)]

    # Gravity logic: pull toward preferred if within 0.8 units
    # Otherwise, trust the standard rounding (e.g., 1.999 -> 2)
    tatum_weighted = np.where(dist_to_pref <= 1.5, tatum_pref, tatum_standard)

    # 5. Logical Snapping (70ms tolerance)
    dist_prev = np.abs(onsets - prev_b)
    dist_next = np.abs(onsets - next_b)

    tactus = tactus_map[idx_prev_safe]
    tatum = tatum_weighted

    # Gate: Snapping to beats (Next)
    # We include tatum >= 24 here because 23.9 should snap to the next beat
    snap_next = (dist_next <= tol) | (tatum >= 24)
    tactus = np.where(snap_next, tactus_map[idx_next_safe], tactus)
    tatum = np.where(snap_next, 0, tatum)

    # Gate: Snapping to beats (Prev) - takes priority if very close
    snap_prev = (dist_prev <= tol)
    tactus = np.where(snap_prev, tactus_map[idx_prev_safe], tactus)
    tatum = np.where(snap_prev, 0, tatum)

    # 6. Boundary Corrections
    tactus[before_start] = tactus_map[0]
    tatum[before_start] = 0
    tactus[after_end] = tactus_map[-1]
    tatum[after_end] = 0

    # 7. Construct Matrix
    note_matrix = np.zeros((midiseq.shape[0], 6))
    note_matrix[:, :4] = midiseq
    note_matrix[:, 4] = tactus
    note_matrix[:, 5] = tatum

    # Finally, resolve meter for passages with more than 4 consecutive beats predicted without downbeats
    note_matrix = refine_online_bp(note_matrix)
    return note_matrix


def refine_online_bp(note_matrix, default_max_tactus=4):
    """
    Refines tactus by wrapping incremental values based on the most recent
    valid cycle's length.
    """
    if note_matrix.shape[0] == 0:
        return note_matrix

    tactus_raw = note_matrix[:, 4].astype(int)
    refined_tactus = np.copy(tactus_raw)

    # Identify indices where a reset occurs (new measure/segment starts)
    # A reset is defined as a drop in value or a hard 0
    is_reset = np.zeros(len(tactus_raw), dtype=bool)
    is_reset[0] = True
    is_reset[1:] = (tactus_raw[1:] < tactus_raw[:-1]) | (tactus_raw[1:] == 0)
    reset_indices = np.where(is_reset)[0]

    # Initialize the hypothesis with the default
    active_max_tactus = default_max_tactus

    for i in range(len(reset_indices)):
        start_idx = reset_indices[i]
        end_idx = reset_indices[i + 1] if i + 1 < len(reset_indices) else len(tactus_raw)

        segment = tactus_raw[start_idx:end_idx]
        if len(segment) == 0:
            continue

        # 1. Update Hypothesis:
        # Check if the PREVIOUS segment was long enough to redefine our meter.
        # We look at the value just before the current reset.
        if i > 0:
            # The peak value of the segment that just finished. Use it to compute meter numerator (n tactus)
            last_segment_max = tactus_raw[start_idx - 1]
            if default_max_tactus - 1 >= last_segment_max >= 1:
                active_max_tactus = last_segment_max + 1

        # 2. Heuristic for "Unusually Long" segments:
        # If the PM2S output failed to provide a downbeat for a long time
        # (e.g., segment goes 0...11), we wrap it by the active_max_tactus.
        refined_tactus[start_idx:end_idx] = segment % active_max_tactus

    ret_note_matrix = note_matrix.copy()
    ret_note_matrix[:, 4] = refined_tactus
    if __debug__:
        debug_compare = np.concatenate([note_matrix[:, (0, 1, 4, 5)], ret_note_matrix[:, (0, 1, 4, 5)]], axis=1)
    return ret_note_matrix


def debug_main():
    pass


def main():
    print("Hello, world!")


if __name__ == "__main__":
    # main()
    debug_main()
