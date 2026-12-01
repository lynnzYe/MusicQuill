"""
Author: Lynn Ye
Created on: 2026/3/24
Brief: Tokenizer for seq2seq beat phase prediction transformer model
"""
import abc

import numpy as np
import torch
import yaml

from mq.config import MAX_PIANO_PITCH, MIN_PIANO_PITCH, ROOT, OUT_DIR
from mq.data_prep.lstm.bp_rules import PLS_TACTUS, PLS_TATUM, PLS_DUR_TACTUS, PLS_DUR_TATUM, PLS_METER_IDX, \
    PLS_KEY_IDX, PLS_STAFF_IDX, PLS_VOICE_IDX, METER_TO_TACTUS_PLUS
from mq.util.logger import cllog
from mq.util.midi import midi_to_note_seq, note_seq_to_midi

tokenizer_config = yaml.safe_load(open(f'{ROOT}/mq/data/token_config.yaml'))
VOCAB_SIZE_MAP = {
    'pitch': MAX_PIANO_PITCH - MIN_PIANO_PITCH + 1,  # 88 keys
    'abs_time': None,  # Depends on the time resolution and max time
    'dt_time': None,  # Depends on the delta time encoding method
    'log_ioi_ratio': None,  # Depends on the config
    'duration': None,  # Depends
    'dbt_guide': 3,  # 0 for no beat, 1 for beat, 2 for no guidance (null in CFG)
    'velocity': 32,  # default to PerformanceRNN's
    'ts_guide': 24,  # Refer to ts_to_n_tactus for supported meters
    'tactus': 5,  # at most 5 pulses per measure
    'tatum': 24,  # beat subdivision (24 bins)
    'tactum': 120,  # tactus x tatum => 5 * 24 = 120 vocab
    'tacmeter': None,  # Computed in init for safety

    'dur_tactus': 8,  # at most 5 pulses per measure
    'dur_tatum': 24,  # beat subdivision (24 bins)
    'dur_tactum': 192,  # tactus x tatum => 8 * 24 = 192 vocab

    'pad': 1,
    'bos': 1,  # Signal start of beat prediction
    'eos': 1,  # Though during inference we never use it, it tells the model the end of beat label prediction task
    'mask': 1,

    'meter': 10,  # 0～8 common meters, 9: keep
    'key': 12,
    'staff': 2,
    'voice': 4,

    ## Auxiliary vocab for mutli-task learning setup. Must start with aux_
    'aux_meter': 9,
    'aux_key': 12,
}

TOKEN_TYPE_TO_COL_ID = {
    # Encoder (noteseq)
    'pitch': 0,
    'abs_time': 1,
    'dt_time': 1,
    'log_ioi_ratio': 1,
    'duration': 2,
    'velocity': 3,
    'dbt_guide': 4,  # pending impl.
    'meter_guide': 5,  # pending impl.

    # Decoder (label)
    'tactus': PLS_TACTUS,
    'tatum': PLS_TATUM,
    'tacmeter': None,  # special, requires two columns
    'dur_tactus': PLS_DUR_TACTUS,
    'dur_tatum': PLS_DUR_TATUM,
    'tactum': None,
    'dur_tactum': None,

    'meter': PLS_METER_IDX,
    'key': PLS_KEY_IDX,
    'staff': PLS_STAFF_IDX,
    'voice': PLS_VOICE_IDX,

    'aux_meter': PLS_METER_IDX,
}


class BPTokenizer(abc.ABC):
    def __init__(self):
        self.vocab_size_map = {}
        self.token_offset_map = {}
        self.vocab_size = 0

        self.max_enc_length = 0
        self.max_dec_length = 0

    @abc.abstractmethod
    def tokenize_encoder(self, notes, length=None):
        pass

    @abc.abstractmethod
    def tokenize_decoder(self, labels):
        pass


class MultBPTokenizer(BPTokenizer):
    """
    Encoder-decoder seq2seq. Tokenize both encoder input and decoder input
    """

    def __init__(self, config_name):
        super().__init__()
        self.config_name = config_name
        self.tokenize_enc_func = {
            'abs_token': self.tokenize_abs,
            'delta_token': self.tokenize_dt,
            'abs_tactum': self.tokenize_abs,
            'delta_tactum': self.tokenize_dt,
            'delta_tacmeter': self.tokenize_dt,

            ## Experiments
            'abs_mask_token': self.tokenize_abs,
            'abs_token_bert': self.tokenize_abs,
            'delta_mlm_token': self.tokenize_dt,
        }
        self.tokenize_dec_func = {
            # Others by default use tokenize_decoder_seq2seq
            'abs_tactum': self.tokenize_decoder_tactum,
            'delta_tactum': self.tokenize_decoder_tactum,
            'delta_tacmeter': self.tokenize_decoder_tacmeter_tatum,

            'delta_mlm_token': self.tokenize_decoder_dummy,
        }
        self.decode_func = {
            'abs_token': self.decode_abs,
            'delta_token': self.decode_dt,
            'abs_tactum': self.decode_dt_tactum,
            'delta_tactum': self.decode_dt_tactum,
            'delta_tacmeter': self.decode_dt_tacmeter,
            'abs_mask_token': self.decode_abs,
            'delta_mlm_token': self.decode_dt,
        }

        assert self.config_name in self.tokenize_enc_func.keys()
        self._load_config()

    def _load_config(self):
        self.config = tokenizer_config[self.config_name]
        token_type_list = self.config['token_type_list']
        self.token_type_list = token_type_list
        self.vocab_size_map = {k: VOCAB_SIZE_MAP[k] for k in token_type_list}

        if 'abs_time' in token_type_list:
            # Ignore midi notes with onset time out of vocab
            self.vocab_size_map['abs_time'] = int(round(self.config['max_time'] / self.config['time_res']))
        if 'dt_time' in token_type_list:
            self.vocab_size_map['dt_time'] = self.config['dt_n_bins'] + 1  # for > max time token
        if 'tacmeter' in token_type_list:
            self.tacmeter_offsets = np.zeros(9, dtype=int)
            curr_offset = 0
            for i in range(9):
                self.tacmeter_offsets[i] = curr_offset
                curr_offset += METER_TO_TACTUS_PLUS[i]

            self.vocab_size_map['tacmeter'] = curr_offset

        current_offset = 0
        self.token_offset_map = {}

        for k in token_type_list:
            self.token_offset_map[k] = current_offset
            current_offset += self.vocab_size_map[k]

        self.vocab_size = current_offset
        self.max_enc_length = self.config['max_enc_length']
        self.max_dec_length = self.max_enc_length + 2  # considering BOS and EOS token (eos helps learning mapping maybe)
        if 'tactum' in token_type_list:
            assert 'tacmeter' not in token_type_list
            self.max_dec_length = self.max_enc_length // 2 + 2

        self.max_notes = self.max_enc_length // 2
        assert self.config

    def __len__(self):
        return self.vocab_size

    def get_tactus_vocab_range(self):
        return self.token_offset_map['tactus'], self.token_offset_map['tatum']

    def get_tatum_vocab_range(self):
        return self.token_offset_map['tatum'], self.token_offset_map['tatum'] + 24

    def get_tactum_vocab_range(self):
        assert 'tactum' in self.token_type_list
        return self.token_offset_map['tactum'], self.token_offset_map['tactum'] + self.vocab_size_map['tactum']

    def get_tacmeter_vocab_range(self):
        assert 'tacmeter' in self.token_type_list
        return self.token_offset_map['tacmeter'], self.token_offset_map['tacmeter'] + self.vocab_size_map['tacmeter']

    def tokenize_encoder(self, noteseq, length=None):
        if length is None:
            length = self.max_notes
        return self.tokenize_enc_func[self.config_name](noteseq, length)

    def tokenize_decoder(self, labels):
        return self.tokenize_dec_func.get(self.config_name, self.tokenize_decoder_seq2seq)(labels)

    def tokenize_abs(self, noteseq, note_count):
        """
        :param noteseq: [pitch, onset, duration, velocity]
        """
        n_tokens = note_count * 2
        if len(noteseq) == 0:
            return np.full(n_tokens, self.token_offset_map['pad'], dtype=int)
        elif len(noteseq) > self.max_notes and n_tokens == self.max_enc_length:
            raise NotImplementedError(
                "Received long noteseq (outside max supported notes, yet length == self.max_enc_length")

        # 1. Shift time so first note starts at 0
        pitches = noteseq[:, 0].astype(int)
        # Shift all onsets relative to the first note in this window
        relative_onsets = noteseq[:, 1] - noteseq[0, 1]

        res = self.config['time_res']
        nbin = self.vocab_size_map['abs_time']

        # 2. Quantize and Clip
        assert relative_onsets[-1] < self.config['max_time']
        # clip for safety
        time_indices = np.clip(np.round(relative_onsets / res).astype(int), 0, nbin - 1)

        # 3. Apply Offsets
        pitch_tokens = pitches + self.token_offset_map['pitch'] - MIN_PIANO_PITCH  # ...
        time_tokens = time_indices + self.token_offset_map['abs_time']

        # 4. Interleave and Pad
        tokens = np.full(n_tokens, self.token_offset_map['pad'], dtype=int)
        num_tokens = 2 * len(noteseq)

        tokens[0:num_tokens:2] = pitch_tokens
        tokens[1:num_tokens:2] = time_tokens

        assert np.max(pitch_tokens) < self.token_offset_map['pitch'] + self.vocab_size_map['pitch']
        assert np.min(pitch_tokens) >= self.token_offset_map['pitch']

        assert np.max(time_tokens) < self.token_offset_map['abs_time'] + self.vocab_size_map['abs_time']
        assert np.min(time_tokens) >= self.token_offset_map['abs_time']

        return tokens

    def tokenize_dt(self, noteseq, note_count):
        """
        Apply log1p with 0.5 multiplier for delta-time based tokenization - for time 0~10, else replace with one token
        [0, 6ms, 12.1ms, 18.2ms (6.2ms) ... 9750ms, 9875ms (±124ms), >10]
        :param noteseq:
        :param note_count: number of notes
        :return:
        """
        n_tokens = note_count * 2
        if len(noteseq) == 0:
            return np.full(n_tokens, self.token_offset_map['pad'], dtype=int)
        elif len(noteseq) > self.max_notes and n_tokens == self.max_enc_length:
            raise NotImplementedError(
                "Received long noteseq (outside max supported notes, yet length == self.max_enc_length")

        pitches = noteseq[:, 0].astype(int)
        onsets = noteseq[:, 1]
        deltas = np.diff(onsets, prepend=onsets[0])  # diff + prepend, always results in dt=0 for the first note

        # 1. Config for log1p (0-10s range)
        n_log_bins = self.config['dt_n_bins']
        end_t = self.config['max_time']
        multiplier = self.config['multiplier']  # As per our resolution check

        # We use log1p(end_t / multiplier) to find the range in log space
        internal_end = end_t / multiplier
        inv_delta_log = n_log_bins / np.log1p(internal_end)

        # 2. Map deltas to bin indices
        scaled_deltas = deltas / multiplier
        # np.log1p is numerically stable for values near zero
        log_vals = np.log1p(np.maximum(0, scaled_deltas))
        dt_indices = (log_vals * inv_delta_log).astype(int)

        dt_indices = np.where(deltas >= end_t, n_log_bins, dt_indices)
        dt_indices = np.clip(dt_indices, 0, n_log_bins)

        # 3. Apply Offsets and Interleave
        pitch_tokens = pitches + self.token_offset_map['pitch'] - MIN_PIANO_PITCH  # ...
        dt_tokens = dt_indices + self.token_offset_map['dt_time']

        tokens = np.full(n_tokens, self.token_offset_map['pad'], dtype=int)
        num_notes = len(noteseq)

        # Interleave pitches and dt tokens
        tokens[0: 2 * num_notes: 2] = pitch_tokens
        tokens[1: 2 * num_notes: 2] = dt_tokens

        assert np.max(pitch_tokens) < self.token_offset_map['pitch'] + self.vocab_size_map['pitch']
        assert np.min(pitch_tokens) >= self.token_offset_map['pitch']

        assert np.max(dt_tokens) < self.token_offset_map['dt_time'] + self.vocab_size_map['dt_time']
        assert np.min(dt_tokens) >= self.token_offset_map['dt_time']

        return tokens

    def tokenize_decoder_seq2seq(self, label):
        """
        Tokenizes beat labels [N, 2] into a 1D interleaved sequence.
        Format: [BOS, Tactus0, Tatum0, Tactus1, Tatum1, ..., EOS, PAD...]
        """
        # 1. Calculate capacity
        # Reserve 2 slots for BOS and EOS
        assert self.max_dec_length >= self.max_enc_length + 2, \
            ("Assuming 2 tokens per performed note, decoder length should ≥ encoder length + <BOS> <EOS>"
             "since two beat tokens are produced for one note")
        # Each beat is a pair (tactus, tatum), so 2 tokens per beat
        max_available_slots = self.max_dec_length
        max_beats = (max_available_slots - 2) // 2

        # Truncate label if it exceeds the capacity
        if __debug__:
            if len(label) > max_available_slots:
                cllog.warn("Tokenizer received more beat labels than anticipated!")
        label = label[:max_beats]

        # 2. Extract and Offset
        tactus_tokens = label[:, 0].astype(int) + self.token_offset_map['tactus']
        tatum_tokens = label[:, 1].astype(int) + self.token_offset_map['tatum']

        # 3. Initialize with PAD
        pad_val = self.token_offset_map['pad']
        tokens = np.full(self.max_dec_length, pad_val, dtype=int)

        # 4. Set BOS
        tokens[0] = self.token_offset_map['bos']

        # 5. Interleave Tactus and Tatum
        # We start at index 1 to leave room for BOS
        num_beat_tokens = 2 * len(label)
        tokens[1: 1 + num_beat_tokens: 2] = tactus_tokens
        tokens[2: 1 + num_beat_tokens: 2] = tatum_tokens

        # 6. Set EOS
        # Place EOS immediately after the last tatum
        eos_idx = 1 + num_beat_tokens
        assert eos_idx < self.max_dec_length
        tokens[eos_idx] = self.token_offset_map['eos']
        # if __debug__:
        # print("min token:", tokens.min().item())
        # print("max token:", tokens.max().item())
        assert tokens.max().item() <= self.token_offset_map['eos']
        return tokens

    def tokenize_decoder_tactum(self, label):
        """
        Tokenizes beat labels [N, 2] into a 1D seq of length = len(labels).
        Format: [BOS, tactum0, tactum1,...EOS, PAD...], tactus and tatum combined
        """
        total_len = self.max_notes + 2
        full_tokens = np.full(total_len, self.token_offset_map['pad'], dtype=int)
        if len(label) == 0:
            return full_tokens

        # 1. Extract raw labels from the input matrix
        # Assuming Tactus is col 0 and Tatum is col 1
        tactus_labels = label[:self.max_notes, PLS_TACTUS].astype(int)
        tatum_labels = label[:self.max_notes, PLS_TATUM].astype(int)

        # 2. Combine them into a single joint label
        # Max Tatum value is 23 (size 24), so we use 24 as the multiplier
        tatum_vocab_size = 24
        joint_labels = (tactus_labels * tatum_vocab_size) + tatum_labels

        # 3. Shift for Special Tokens
        # 0: PAD, 1: BOS, 2: EOS. Joint data starts at 3.

        # 4. Standard Alignment
        full_tokens[0] = self.token_offset_map['bos']

        num_to_fill = min(len(label), total_len - 2)
        full_tokens[1: 1 + num_to_fill] = joint_labels[:num_to_fill] + self.token_offset_map['tactum']

        # Place EOS
        eos_idx = 1 + num_to_fill
        if eos_idx < total_len:
            full_tokens[eos_idx] = self.token_offset_map['eos']

        if __debug__:
            assert np.max(full_tokens) < self.vocab_size
            assert self.token_offset_map['tactum'] <= np.min(full_tokens)
        return full_tokens

    def tokenize_decoder_tacmeter_tatum(self, label):
        """
        Combines Tactus and meter into tacmeter!
        Obtain n tactus from METER_TO_TACTUS_PLUS, then compute integer tactus percentage

        [NOTICE] this does not work the same way as Fused model's

        vocab size = sum([METER_TO_TACTUS_PLUS[k] for k in range(8)]
        1/4, 2/4, 3/4.... with respective offset = 0, len(1/4), len(1/4) + len(3/4)
        """
        assert 'tacmeter' in self.token_type_list
        assert ('tactum' not in self.token_type_list
                and 'tactus' not in self.token_type_list
                and 'tatum' in self.token_type_list), 'only accept this setting for now'
        assert label.shape[1] > PLS_METER_IDX, 'require meter label to proceed'

        max_available_slots = self.max_dec_length
        max_beats = (max_available_slots - 2) // 2
        label = label[:max_beats]

        # 1. Initialize with PAD
        pad_val = self.token_offset_map['pad']
        ret_tokens = np.full(max_available_slots, pad_val, dtype=int)

        ret_tokens[0] = self.token_offset_map['bos']

        # 2. obtain tatum tokens
        tatum_tokens = label[:, 1].astype(int) + self.token_offset_map['tatum']

        # 3. convert tactus to tacmeter
        tactus_raw = label[:, 0].astype(int)
        meter_type = label[:max_beats, PLS_METER_IDX].astype(int)
        tacmeter_tokens = self.tacmeter_offsets[meter_type] + tactus_raw + self.token_offset_map['tacmeter']

        # 4. interleave tacmeter and tatum
        num_beat_tokens = 2 * len(label)
        ret_tokens[1: 1 + num_beat_tokens: 2] = tacmeter_tokens
        ret_tokens[2: 1 + num_beat_tokens: 2] = tatum_tokens

        eos_idx = 1 + num_beat_tokens
        assert eos_idx < self.max_dec_length
        ret_tokens[eos_idx] = self.token_offset_map['eos']

        assert np.max(tacmeter_tokens) < self.token_offset_map['tacmeter'] + self.vocab_size_map['tacmeter']
        assert np.min(tacmeter_tokens) >= self.token_offset_map['tacmeter']

        return ret_tokens

    def tokenize_decoder_dummy(self, label):
        return [0]

    def decode(self, tokens):
        return self.decode_func[self.config_name](tokens)

    def decode_beat(self, tokens):
        """
        Inverts beat tokenization: returns [N, 2] (Tactus, Tatum) indices.
        """
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)
        # 1. Filter out structural tokens
        valid_mask = np.logical_and(tokens != self.token_offset_map.get('bos'),
                                    tokens != self.token_offset_map.get('eos'),
                                    tokens != self.token_offset_map.get('pad'))
        valid_tokens = tokens[valid_mask]

        if len(valid_tokens) == 0:
            return np.array([])

        # Ensure pairs
        if len(valid_tokens) % 2 != 0:
            valid_tokens = valid_tokens[:-1]

        tactus_offset = self.token_offset_map.get('tactus', -1)
        tatum_offset = self.token_offset_map.get('tatum', -1)

        # Convert to indices
        valid_tokens = np.array(valid_tokens)
        tactus = valid_tokens[0::2] - tactus_offset
        tatum = valid_tokens[1::2] - tatum_offset

        # Validation/Clamping
        tactus = np.where(tactus < 0, -1, tactus)
        tatum = np.where(tatum < 0, -1, tatum)

        return np.stack([tactus, tatum], axis=1)

    def decode_tactum(self, tokens):
        """
        Inverts beat tokenization: returns [N, 2] (Tactus, Tatum) indices.
        """
        assert 'tactum' in self.token_type_list
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)
        # 1. Filter out structural tokens
        valid_mask = np.logical_and(tokens != self.token_offset_map.get('bos'),
                                    tokens != self.token_offset_map.get('eos'),
                                    tokens != self.token_offset_map.get('pad'))
        valid_tokens = tokens[valid_mask]

        if len(valid_tokens) == 0:
            return np.array([])

        tactum_offset = self.token_offset_map.get('tactum', -1)
        tactums = valid_tokens - tactum_offset

        tatum_size = 24
        decoded = np.stack([tactums // tatum_size, tactums % tatum_size], axis=1)

        # Convert to indices
        decoded = np.array(decoded)

        assert np.all(decoded[:, 0] < VOCAB_SIZE_MAP['tactus'])
        assert np.all(decoded[:, 1] < VOCAB_SIZE_MAP['tatum'])
        return decoded

    def decode_dt_tacmeter(self, tokens):
        """
        Inverts tacmeter tokens to recover [Meter_Type, Tactus_Relative_Index]
        """
        decoded_results = {}
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)

        def get_content_tokens(tokens):
            """Removes BOS, EOS, and PAD."""
            if isinstance(tokens, torch.Tensor):
                tokens = tokens.detach().cpu().numpy()
            tokens = tokens.flatten()
            mask = (tokens != self.token_offset_map['pad']) & \
                   (tokens != self.token_offset_map['bos']) & \
                   (tokens != self.token_offset_map['eos'])
            return tokens[mask]

        valid = get_content_tokens(tokens)

        # Slicing the interleaved sequence: [tacmeter, tatum, tacmeter, tatum...]
        tacmeter_tokens = valid[0::2]
        tatum_tokens = valid[1::2]

        raw_tacmeter = tacmeter_tokens - self.token_offset_map['tacmeter']
        meter_indices = np.digitize(raw_tacmeter, self.tacmeter_offsets) - 1
        tactus_indices = raw_tacmeter - self.tacmeter_offsets[meter_indices]

        # Invert tatum
        tatum_indices = tatum_tokens - self.token_offset_map['tatum']

        decoded_results['beat'] = np.stack([tactus_indices, tatum_indices], axis=1)
        decoded_results['meter'] = meter_indices
        return decoded_results

    def decode_notes_dt(self, tokens):
        """
        Inverts DT note tokenization: returns [N, 2] (Pitch, Absolute Onset).
        """
        # 1. Filter structural tokens
        valid_tokens = [t for t in tokens if t not in [
            self.token_offset_map.get('bos'),
            self.token_offset_map.get('eos'),
            self.token_offset_map.get('pad')
        ]]

        if not valid_tokens:
            return np.array([])

        if len(valid_tokens) % 2 != 0:
            valid_tokens = valid_tokens[:-1]

        valid_tokens = np.array(valid_tokens)

        # 2. Extract Indices
        pitch_offset = self.token_offset_map.get('pitch')
        dt_offset = self.token_offset_map.get('dt_time')

        pitches = valid_tokens[0::2] - pitch_offset
        dt_indices = valid_tokens[1::2] - dt_offset

        # 3. Log1p Inversion Setup
        n_log_bins = self.config['dt_n_bins']
        real_end_t = self.config['max_time']
        multiplier = self.config['multiplier']

        # Precompute the log step size
        internal_end = real_end_t / multiplier
        delta_log = np.log1p(internal_end) / n_log_bins

        # 4. Math: Bin Indices -> Delta Seconds
        # t = (exp(idx * delta_log) - 1) * multiplier
        t_starts = (np.exp(dt_indices * delta_log) - 1) * multiplier
        t_ends = (np.exp((dt_indices + 1) * delta_log) - 1) * multiplier

        # Use midpoint for reconstruction accuracy
        deltas = (t_starts + t_ends) / 2.0

        # Handle overflow (Long Rest) bin
        deltas = np.where(dt_indices >= n_log_bins, real_end_t, deltas)

        # 5. Delta -> Absolute Time
        onsets = np.cumsum(deltas)

        return np.stack([pitches, onsets], axis=1)

    def decode_abs(self, tokens):
        """
        Inverts the tokenization: converts a 1D sequence of tokens back into
        meaningful data arrays.

        If it's a Decoder sequence, returns [N, 2] (Tactus, Tatum).
        If it's an Encoder sequence, returns [N, 2] (Pitch, Absolute Time).
        """
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)

        # Identify offsets
        pitch_offset = self.token_offset_map.get('pitch', -1)
        time_offset = self.token_offset_map.get('abs_time', -1)
        tactus_offset = self.token_offset_map.get('tactus', -1)
        tatum_offset = self.token_offset_map.get('tatum', -1)
        bos_id = self.token_offset_map.get('bos')
        eos_id = self.token_offset_map.get('eos')
        pad_id = self.token_offset_map.get('pad')

        # Filter out special tokens
        mask = (tokens != bos_id) & (tokens != eos_id) & (tokens != pad_id)
        valid_tokens = tokens[mask]

        if len(valid_tokens) == 0:
            return np.array([])

        # --- CASE 1: Decoding Beat Labels (Decoder Output) ---
        # Look for tokens in the tactus/tatum range
        if valid_tokens[0] >= tactus_offset:
            return self.decode_beat(tokens)

        # --- CASE 2: Decoding Performance Data (Encoder Input) ---
        elif valid_tokens[0] < tactus_offset:
            # Every 2 tokens are one note: [Pitch, Time]
            if len(valid_tokens) % 2 != 0:
                valid_tokens = valid_tokens[:-1]

            pitches = valid_tokens[0::2] - pitch_offset
            # Convert quantized time back to seconds/ms
            time_indices = valid_tokens[1::2] - time_offset
            times = time_indices * self.config['time_res']

            return np.stack([pitches, times], axis=1)

        return np.array([])

    def decode_dt(self, tokens):
        """
        Inverts the DT tokenization: converts 1D interleaved tokens back into
        Pitch and Absolute Onset time using log1p inversion.
        """
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)

        bos_id = self.token_offset_map.get('bos')
        eos_id = self.token_offset_map.get('eos')
        pad_id = self.token_offset_map.get('pad')

        # Filter special tokens
        mask = (tokens != bos_id) & (tokens != eos_id) & (tokens != pad_id)
        valid_tokens = tokens[mask]

        if len(valid_tokens) == 0:
            return np.array([])

        # Ensure we have pairs
        if len(valid_tokens) % 2 != 0:
            valid_tokens = valid_tokens[:-1]

        tactus_offset = self.token_offset_map.get('tactus', -1)
        tatum_offset = self.token_offset_map.get('tatum', -1)
        if valid_tokens[0] >= tactus_offset:
            return self.decode_beat(valid_tokens)
        else:
            return self.decode_notes_dt(valid_tokens)

    def decode_dt_tactum(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
        elif isinstance(tokens, list):
            tokens = np.array(tokens)
        bos_id = self.token_offset_map.get('bos')
        eos_id = self.token_offset_map.get('eos')
        pad_id = self.token_offset_map.get('pad')

        # Filter special tokens
        mask = (tokens != bos_id) & (tokens != eos_id) & (tokens != pad_id)
        valid_tokens = tokens[mask]

        if len(valid_tokens) == 0:
            return np.array([])

        tactum_offset = self.token_offset_map.get('tactum', -1)
        if valid_tokens[0] >= tactum_offset:
            return self.decode_tactum(valid_tokens)
        else:
            if len(valid_tokens) % 2 != 0:
                valid_tokens = valid_tokens[:-1]
            return self.decode_notes_dt(valid_tokens)
