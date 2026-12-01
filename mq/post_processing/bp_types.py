"""
Author: Lynn Ye
Created on: 2026/4/9
Brief: 
"""
from dataclasses import dataclass

SEARCH_WINDOW = 0.05
TACTUS_MAX_GAP_LIMIT = 2.0  # 2000ms to support consecutive whole notes
TACTUS_MIN_GAP_LIMIT = .2  # assume min 200ms between tactus


@dataclass
class BeatPoint:
    pitch: int
    timestamp: float
    duration: float
    velocity: int
    tactus: int
    tatum: int
    is_anchor: bool

    # Auxiliary info
    _duration_tactus: float
    _hand: int
    meter: int # -1 if unknown


@dataclass
class BeatPointPlus:
    pitch: int
    timestamp: float
    velocity: int
    tactus: int
    tatum: int

    duration: float  # In units of tactus
    meter: int
    key: int
    staff: int
    voice: int


@dataclass
class BpPos:
    tactus: int
    tatum: int
    beatpoints: list[BeatPoint]
    timestamp: float
    is_anchor: bool


@dataclass
class BpPosPlus:
    tactus: int
    tatum: int
    beatpoints: list[BeatPointPlus]
    timestamp: float
    meter: int



@dataclass
class BpMeasure:
    bp_positions: list[BpPos]
    meter: list[int]
    n_tactus: int


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
