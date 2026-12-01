"""
Author: Lynn Ye
Created on: 2026/4/24
Brief: python implementation of Krumhansl-Schmuckler key-finding algorithm
"""

import numpy as np

# 0=C, 1=C#, 2=D, 3=D#, 4=E, 5=F, 6=F#, 7=G, 8=G#, 9=A, 10=A#, 11=B
fifths_map = {
    0: 0,  # C
    7: 1,  # G
    2: 2,  # D
    9: 3,  # A
    4: 4,  # E
    11: 5,  # B
    6: 6,  # F# / Gb
    # 1: 7,  # C# / Db (we use -5 -> Db major not C# major)
    5: -1,  # F
    10: -2,  # Bb
    3: -3,  # Eb
    8: -4,  # Ab
    1: -5,  # Db
}


def fifths_to_mido_name(fifths: int) -> str:
    """
    Maps an integer (number of fifths) to a Mido-compatible key string.
    Always returns the Major name as it defines the key signature.
    """
    mapping = {
        0: 'C',
        1: 'G', 2: 'D', 3: 'A', 4: 'E', 5: 'B', 6: 'F#', 7: 'C#',  # Sharps
        -1: 'F', -2: 'Bb', -3: 'Eb', -4: 'Ab', -5: 'Db', -6: 'Gb', -7: 'Cb'  # Flats
    }
    return mapping.get(fifths, 'C')  # Default to C Major if out of range


class MIDIKeyEstimator:
    def __init__(self, note_sequence):
        """
        note_sequence: np.array where [:, 0] is pitch, [:, 1] is onset,
                       [:, 2] is duration, [:, 3] is velocity.
        """
        self.notes = note_sequence
        self.pitches = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        # Krumhansl-Schmuckler Profiles
        self.maj_profile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
        self.min_profile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

        self.pitch_histogram = self._build_histogram()
        self.results = self._estimate_key()

    def _build_histogram(self):
        """Weights pitch classes by their total duration in the sequence."""
        histogram = np.zeros(12)
        for note in self.notes:
            pitch = int(note[0]) % 12  # MIDI pitch to pitch class
            duration = note[2]  # Using duration as weight
            histogram[pitch] += duration
        return histogram

    def _estimate_key(self):
        key_correlations = {}

        for i in range(12):
            # Rotate the histogram so the current pitch 'i' is at index 0
            shifted_hist = np.roll(self.pitch_histogram, -i)

            # Correlation with Major profile
            maj_corr = np.corrcoef(self.maj_profile, shifted_hist)[0, 1]
            key_correlations[f"{self.pitches[i]} Major"] = maj_corr

            # Correlation with Minor profile
            min_corr = np.corrcoef(self.min_profile, shifted_hist)[0, 1]
            key_correlations[f"{self.pitches[i]} Minor"] = min_corr

        # Sort results by correlation strength
        return sorted(key_correlations.items(), key=lambda x: x[1], reverse=True)

    def print_result(self):
        best_key, best_corr = self.results[0]
        second_key, second_corr = self.results[1]

        print(f"Top Estimate: {best_key} ({best_corr:.3f})")
        if second_corr > (best_corr * 0.9):
            print(f"Likely Alternative: {second_key} ({second_corr:.3f})")

    def get_key(self):
        """
        Returns the key signature as an integer (number of fifths).
        Sharps are positive, Flats are negative.
        Example: C=0, G=1, D=2, F=-1, Bb=-2
        """
        # 1. Get the best estimate from the results
        best_name, _ = self.results[0]  # e.g., "C# Major" or "A Minor"

        # 2. Extract the root note (strip " Major" or " Minor")
        root = best_name.split(' ')[0]
        is_minor = "Minor" in best_name

        # 3. Map the root note to its 'Major' equivalent for the Circle of Fifths
        # If it's minor, we move up 3 semitones to get the relative major
        # (e.g., A Minor -> C Major)
        pitch_to_idx = {p: i for i, p in enumerate(self.pitches)}
        root_idx = pitch_to_idx[root]

        if is_minor:
            root_idx = (root_idx + 3) % 12

        # 4. Circle of Fifths mapping (Major keys)
        return fifths_map[root_idx]


def estimate_global_key_signature(note_matrix, context_len=200):
    """
    Returns the number of fifths (positive for sharps, negative for flats).
    Weights pitches by duration to ensure tonicity is captured correctly.
    """
    # Krumhansl-Schmuckler profiles
    maj_profile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    min_profile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

    # 1. Build duration-weighted pitch histogram
    histogram = np.zeros(12)
    for row in note_matrix[:context_len, :]:
        pitch_class = int(row[0]) % 12
        duration = row[2]
        histogram[pitch_class] += duration

    # 2. Find best correlation across all 12 keys
    best_corr = -1
    best_key_idx = 0
    is_minor = False

    for i in range(12):
        shifted_hist = np.roll(histogram, -i)

        maj_corr = np.corrcoef(maj_profile, shifted_hist)[0, 1]
        if maj_corr > best_corr:
            best_corr, best_key_idx, is_minor = maj_corr, i, False

        min_corr = np.corrcoef(min_profile, shifted_hist)[0, 1]
        if min_corr > best_corr:
            best_corr, best_key_idx, is_minor = min_corr, i, True

    # 3. Map to Relative Major if minor (Relative major is 3 semitones up)
    if is_minor:
        best_key_idx = (best_key_idx + 3) % 12

    # 4. Map Major Tonic to Circle of Fifths
    return fifths_map.get(best_key_idx, 0)


if __name__ == '__main__':
    # Example Usage:
    sequence = np.array([[60, 0, 1.0, 100], [64, 1, 1.0, 100], [67, 2, 1.0, 100]])  # C Major triad
    estimator = MIDIKeyEstimator(sequence)
    estimator.print_result()
    print("Key:", estimator.get_key())

    print('=' * 10)
    print('Func for estimation. Key:', estimate_global_key_signature(sequence))
