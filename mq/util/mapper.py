"""Configuration names for the retained training pipelines."""
from mq.data.lstm_data import LSTMBeatDataset
from mq.data.seq2seq_data import AbsMultBPTokenDataset, DtMultBPTokenDataset
from mq.model.onlinembt import MidiBeatSS
from mq.model.seq2seq import BeatPhaseTransformer

DATA_CLS_MAP = {
    'LSTMBeatDataset': LSTMBeatDataset,
    'AbsMultBPTokenDataset': AbsMultBPTokenDataset,
    'DtMultBPTokenDataset': DtMultBPTokenDataset,
}
MODEL_CLS_MAP = {'MidiBeatSS': MidiBeatSS, 'BeatPhaseTransformer': BeatPhaseTransformer}
