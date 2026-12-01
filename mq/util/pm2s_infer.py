"""
Author: Lynn Ye
Created on: 2026/4/10
Brief: Most of the code are copied from https://github.com/cheriell/PM2S for evaluation
"""

import numpy as np
import torch
import torch.nn as nn
import os
import pretty_midi
import torch.nn.functional as F
from tqdm import tqdm
from urllib.request import urlretrieve

model_state_dict_paths = {
    'beat': {
        'state_dict_path': os.path.join(os.path.dirname(__file__), '_model_state_dicts/beat/RNNJointBeatModel.pth'),
        'zenodo_path': 'https://zenodo.org/records/10520196/files/RNNJointBeatModel.pth?download=1',
    },
    'quantisation': {
        'state_dict_path': os.path.join(os.path.dirname(__file__),
                                        '_model_state_dicts/quantisation/RNNJointQuantisationModel.pth'),
        'zenodo_path': 'https://zenodo.org/records/10520196/files/RNNJointQuantisationModel.pth?download=1',
    },
    'hand_part': {
        'state_dict_path': os.path.join(os.path.dirname(__file__), '_model_state_dicts/hand_part/RNNHandPartModel.pth'),
        'zenodo_path': 'https://zenodo.org/records/10520196/files/RNNHandPartModel.pth?download=1',
    },
    'key_signature': {
        'state_dict_path': os.path.join(os.path.dirname(__file__),
                                        '_model_state_dicts/key_signature/RNNKeySignatureModel.pth'),
        'zenodo_path': 'https://zenodo.org/records/10520196/files/RNNKeySignatureModel.pth?download=1',
    },
    'time_signature': {
        'state_dict_path': os.path.join(os.path.dirname(__file__),
                                        '_model_state_dicts/time_signature/CNNTimeSignatureModel.pth'),
        'zenodo_path': 'https://zenodo.org/records/10520196/files/CNNTimeSignatureModel.pth?download=1',
    },
}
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


def encode_note_sequence(note_seq):
    """
    Encode note sequence.

    Parameters
    ----------
    note_seq: (torch.Tensor)
        Note sequence tensor.

    Returns
    -------
    feature: (torch.Tensor)
        Encoded note sequence tensor.
    """
    x_pitch = note_seq[:, :, 0]
    x_onset = note_seq[:, :, 1]
    x_duration = note_seq[:, :, 2]
    x_velocity = note_seq[:, :, 3]

    # pitch
    pitch_onehot = F.one_hot(x_pitch.long(), 128).float()

    # onset
    onset_shift = x_onset[:, 1:] - x_onset[:, :-1] if x_onset.shape[-1] > 1 else torch.zeros(1, 1)
    onset_shift = torch.cat([torch.zeros_like(onset_shift[:, 0:1]), onset_shift], dim=1) if x_onset.shape[
                                                                                                -1] > 1 else onset_shift
    # max onset shift to 4s
    onset_shift = torch.clamp(onset_shift, 0, 4)
    # to one hot encoding
    onset_shift_onehot = F.one_hot(torch.round((onset_shift / resolution)).long(), int(4 / resolution + 1)).float()

    # duration
    duration_raw = x_duration.float().unsqueeze(2)

    # velocity
    velocity_norm = x_velocity.float().unsqueeze(2) / 127.0

    feature = torch.cat([pitch_onehot, onset_shift_onehot, duration_raw, velocity_norm], dim=2)

    return feature


def get_in_features():
    """Return the number of input features for the proposed model"""

    features_pitch = 128
    features_onset = int(4.0 / resolution) + 1  # maximum 4s for onset shift
    features_duration = 1  # 1 for duration in raw value
    features_velocity = 1  # 1 for velocity in raw value and normalised to 0-1

    in_features = features_pitch + features_onset + features_duration + features_velocity

    return in_features


class ConvBlock(nn.Module):
    def __init__(self, in_features, hidden_size=512, kernel_size=9, dropout=0.15):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=hidden_size // 4,
                kernel_size=(kernel_size, in_features),
                padding=(kernel_size // 2, 0),
            ),
            nn.BatchNorm2d(hidden_size // 4),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(
                in_channels=hidden_size // 4,
                out_channels=hidden_size // 2,
                kernel_size=(kernel_size, 1),
                padding=(kernel_size // 2, 0),
            ),
            nn.BatchNorm2d(hidden_size // 2),
            nn.ELU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(
                in_channels=hidden_size // 2,
                out_channels=hidden_size,
                kernel_size=(kernel_size, 1),
                padding=(kernel_size // 2, 0),
            ),
            nn.BatchNorm2d(hidden_size),
            nn.ELU(),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        # x: (batch_size, sequence_length, in_features)
        x = x.unsqueeze(1)  # (batch_size, 1, sequence_length, in_features)
        x = self.conv(x)  # (batch_size, hidden_size, sequence_length, 1)
        x = x.squeeze(3).transpose(1, 2)  # (batch_size, sequence_length, hidden_size)
        return x


class GRUBlock(nn.Module):
    def __init__(self, in_features, hidden_size=512, gru_layers=2, dropout=0.15):
        super().__init__()

        self.grus_beat = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.linear = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x):
        # x: (batch_size, sequence_length, hidden_size)

        x, _ = self.grus_beat(x)  # (batch_size, sequence_length, hidden_size*2)
        x = self.linear(x)  # (batch_size, sequence_length, hidden_size)

        return x


class LinearOutput(nn.Module):
    def __init__(self, in_features, out_features, activation_type='sigmoid', dropout=0.15):
        super().__init__()

        self.activation_type = activation_type

        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(in_features, out_features)

        if activation_type == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation_type == 'softmax':
            self.activation = nn.LogSoftmax(dim=2)
        elif activation_type == 'softplus':
            self.activation = nn.Softplus()

    def forward(self, x):
        # x: (batch_size, sequence_length, in_features)

        x = self.dropout(x)  # (batch_size, sequence_length, in_features)
        x = self.linear(x)  # (batch_size, sequence_length, out_features)
        x = self.activation(x)  # (batch_size, sequence_length, out_features)

        return x


def read_note_sequence(midi_file, start_time=0., end_time=None):
    """
    Load MIDI file into note sequence.

    Parameters
    ----------
    midi_file : str
        Path to MIDI file.

    Returns
    -------
    note_seq: (numpy.array) in the shape of (n, 4), where n is the number of notes, and 4 is the number of features including (pitch, onset, offset, velocity). The note sequence is sorted by onset time.
    """
    midi_data = pretty_midi.PrettyMIDI(midi_file)

    notes = []
    for instrument in midi_data.instruments:
        notes.extend(instrument.notes)
    notes = sorted(notes, key=lambda x: x.start)
    note_seq = np.array([[note.pitch, note.start, note.end - note.start, note.velocity] for note in notes])

    # Filter out notes that are out of the specified time range
    if end_time is None:
        end_time = midi_data.get_end_time() + 1
    note_seq = note_seq[note_seq[:, 1] >= start_time, :]
    note_seq = note_seq[note_seq[:, 1] + note_seq[:, 2] < end_time, :]

    return note_seq


class MIDIProcessor(object):
    """
    Abstract base class for processing MIDI data.
    """

    def __init__(self, state_dict_path=None):
        """
        Initialize the processor.

        Parameters
        ----------
        state_dict_path : str
            Path to model checkpoint file.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def load(self, state_dict_path, zenodo_path):
        """Load the processor from a model checkpoint file.
        """
        if not os.path.exists(state_dict_path):
            print('Downloading model_state_dict from Zenodo...')
            if not os.path.exists(os.path.dirname(state_dict_path)):
                os.makedirs(os.path.dirname(state_dict_path))
            urlretrieve(zenodo_path, state_dict_path)

        self._model.load_state_dict(torch.load(state_dict_path))

        self._model.eval()

    def process(self, midi_file, **kwargs):
        # Set model to evaluation mode
        self._model.eval()
        # Read MIDI file into note sequence
        note_seq = read_note_sequence(midi_file)

        return self.process_note_seq(note_seq)

    def process_note_seq(self, midi_file, **kwargs):
        """
        Process the input MIDI file.

        Parameters
        ----------
        midi_file : str

        Returns
        -------
        Depends on the processor.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def __call__(self, midi_file, **kwargs):
        """
        Process the input MIDI file.

        Parameters
        ----------
        midi_file : str

        Returns
        -------
        Depends on the processor.
        """
        return self.process(midi_file, **kwargs)


class RNNJointBeatModel(nn.Module):

    def __init__(self, hidden_size=512):
        super().__init__()

        in_features = get_in_features()

        self.convs = ConvBlock(in_features=in_features)

        self.gru_beat = GRUBlock(in_features=hidden_size)
        self.gru_downbeat = GRUBlock(in_features=hidden_size)
        self.gru_tempo = GRUBlock(in_features=hidden_size)

        self.out_beat = LinearOutput(in_features=hidden_size, out_features=1, activation_type='sigmoid')
        self.out_downbeat = LinearOutput(in_features=hidden_size, out_features=1, activation_type='sigmoid')
        self.out_tempo = LinearOutput(in_features=hidden_size, out_features=ibiVocab, activation_type='softmax')

    def forward(self, x):
        # x: (batch_size, seq_len, len(features)==4)
        x = encode_note_sequence(x)

        x = self.convs(x)  # (batch_size, seq_len, hidden_size)

        x_gru_beat = self.gru_beat(x)  # (batch_size, seq_len, hidden_size)
        x_gru_downbeat = self.gru_downbeat(x_gru_beat)  # (batch_size, seq_len, hidden_size)
        x_gru_tempo = self.gru_tempo(x_gru_downbeat)  # (batch_size, seq_len, hidden_size)

        y_beat = self.out_beat(x_gru_beat)  # (batch_size, seq_len, 1)
        y_downbeat = self.out_downbeat(x_gru_downbeat)  # (batch_size, seq_len, 1)
        y_tempo = self.out_tempo(x_gru_tempo)  # (batch_size, seq_len, ibiVocab)

        # squeeze and transpose
        y_beat = y_beat.squeeze(2)  # (batch_size, seq_len)
        y_downbeat = y_downbeat.squeeze(2)  # (batch_size, seq_len)
        y_tempo = y_tempo.transpose(1, 2)  # (batch_size, ibiVocab, seq_len)

        return y_beat, y_downbeat, y_tempo


class RNNJointBeatProcessor(MIDIProcessor):

    def __init__(self, state_dict_path=None):
        if state_dict_path is None:
            state_dict_path = model_state_dict_paths['beat']['state_dict_path']
        zenodo_path = model_state_dict_paths['beat']['zenodo_path']

        self._model = RNNJointBeatModel()
        self.load(state_dict_path=state_dict_path, zenodo_path=zenodo_path)

    def read_noteseq(self, midi_path):
        note_seq = read_note_sequence(midi_path)
        return note_seq

    def process_note_seq(self,
                         note_seq,
                         pps_args={
                             'prob_thresh': 0.5,
                             'penalty': 1.0,
                             'merge_downbeats': True,
                             'method': 'dp',
                         },
                         ):
        # Process note sequence

        x = torch.tensor(note_seq).unsqueeze(0)

        # Forward pass
        beat_probs, downbeat_probs, _ = self._model(x)

        # Post-processing
        beat_probs = beat_probs.squeeze(0).detach().numpy()
        downbeat_probs = downbeat_probs.squeeze(0).detach().numpy()
        onsets = note_seq[:, 1]

        beats, downbeats = self.pps(beat_probs, downbeat_probs, onsets, **pps_args)

        return beats, downbeats

    def get_beats_prob(self, note_seq):
        self._model.eval()
        x = torch.tensor(note_seq).unsqueeze(0)

        # Forward pass
        with torch.no_grad():
            beat_probs, downbeat_probs, _ = self._model(x)
            if len(beat_probs.shape) < 3:
                beat_probs = beat_probs.unsqueeze(-1)
                downbeat_probs = downbeat_probs.unsqueeze(-1)
        return beat_probs, downbeat_probs

    @staticmethod
    def pps(
            beat_probs,
            downbeat_probs,
            onsets,
            prob_thresh=0.5,
            penalty=1.0,
            merge_downbeats=True,
            method='dp'
    ):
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

        # ========= Remove in-note-beats that are too close to each other =========
        beats = beats.cpu().numpy()
        downbeats = downbeats.cpu().numpy()
        beats_min = beats[np.concatenate([[True], np.abs(np.diff(beats)) > tolerance * 2])]
        beats_max = beats[::-1][np.concatenate([[True], np.abs(np.diff(beats[::-1])) > tolerance * 2])][::-1]
        beats = np.mean([beats_min, beats_max], axis=0)
        downbeats_min = downbeats[np.concatenate([[True], np.abs(np.diff(downbeats)) > tolerance * 2])]
        downbeats_max = downbeats[::-1][np.concatenate([[True], np.abs(np.diff(downbeats[::-1])) > tolerance * 2])][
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
            beats = RNNJointBeatProcessor.beat_complement_dp(beats, penalty)
        elif method == None:
            pass

        return beats, downbeats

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
                beats_dp_new[x] = beats_dp[x_prev_best] + [beats[i - 1] + ibi * k for k in range(1, x + 1)] + [beats[i]]
                obj_dp_new[x] = objs[x_prev_best]

            beats_dp = beats_dp_new
            obj_dp = obj_dp_new

        x_best = np.argmin(obj_dp)
        beats = beats_dp[x_best]
        return np.array(beats)

    @staticmethod
    def kmeans_beat_filter(beats, n_clusters):
        pass


def pm2s_infer_all(processor: RNNJointBeatProcessor, noteseqs):
    results = {}
    for path, seq in tqdm(noteseqs, desc="Processing Batches", total=len(noteseqs)):
        beat_probs, downbeat_probs = processor.get_beats_prob(seq)
        results[path] = (beat_probs.squeeze().cpu().tolist(), downbeat_probs.squeeze().cpu().tolist())

    return results


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
