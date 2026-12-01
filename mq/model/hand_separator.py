"""
Author: Lynn Ye
Created on: 2026/4/7
Brief: python impl of Typescript heuristic clustering-based hand separator on the web
"""

TREBLE = 0
BASS = 1


class NaiveHandSeparator:
    def __init__(self, alpha=0.3):
        self.left_centroid = 50.0  # ~D3
        self.right_centroid = 62.0  # ~D4
        self.alpha = alpha
        self.HARD_BASS_CEILING = 84
        self.HARD_TREBLE_FLOOR = 36

    def classify(self, pitch: int) -> str:
        # 1. Hard limits
        if pitch > self.HARD_BASS_CEILING: return TREBLE
        if pitch < self.HARD_TREBLE_FLOOR: return BASS

        # 2. Distance check
        dist_to_left = abs(pitch - self.left_centroid)
        dist_to_right = abs(pitch - self.right_centroid)

        # 3. Assign and Update
        if dist_to_left <= dist_to_right:
            self.left_centroid = self.left_centroid * (1 - self.alpha) + pitch * self.alpha
            # Constraint: Keep hands separated
            if self.left_centroid >= self.right_centroid:
                self.left_centroid = self.right_centroid - 1
            return BASS
        else:
            self.right_centroid = self.right_centroid * (1 - self.alpha) + pitch * self.alpha
            if self.right_centroid <= self.left_centroid:
                self.right_centroid = self.left_centroid + 1
            return TREBLE


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
