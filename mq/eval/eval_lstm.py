import argparse
from pathlib import Path

import numpy as np
import torch

from mq.data.lstm_data import LSTMBeatDataset, TOLERANCE
from mq.model.onlinembt import MidiBeatSS


def _state_dict(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    return {key.removeprefix('model.'): value for key, value in state.items()}


def _beat_times(beat_probs, downbeat_probs, onsets, threshold=0.5, min_bpm=40):
    count = len(beat_probs)
    beat_thresholds = np.ones(count) * threshold
    downbeat_thresholds = np.ones(count) * threshold
    left_b = right_b = left_db = right_db = 0
    for i, onset in enumerate(onsets):
        while onsets[left_b] < onset - (60 / min_bpm * 4) / 2: left_b += 1
        while right_b < count and onsets[right_b] < onset + (60 / min_bpm * 4) / 2: right_b += 1
        while onsets[left_db] < onset - (60 / min_bpm * 8) / 2: left_db += 1
        while right_db < count and onsets[right_db] < onset + (60 / min_bpm * 8) / 2: right_db += 1
        beat_thresholds[i] = np.max(beat_probs[left_b:right_b]) * threshold
        downbeat_thresholds[i] = np.max(downbeat_probs[left_db:right_db]) * threshold
    beats = onsets[np.asarray(beat_probs) > beat_thresholds]
    downbeats = onsets[np.asarray(downbeat_probs) > downbeat_thresholds]
    beats = np.mean([beats[np.r_[True, np.abs(np.diff(beats)) > TOLERANCE * 2]],
                     beats[::-1][np.r_[True, np.abs(np.diff(beats[::-1])) > TOLERANCE * 2]][::-1]], axis=0)
    if len(downbeats):
        downbeats = np.mean([downbeats[np.r_[True, np.abs(np.diff(downbeats)) > TOLERANCE * 2]],
                             downbeats[::-1][np.r_[True, np.abs(np.diff(downbeats[::-1])) > TOLERANCE * 2]][::-1]], axis=0)
    missing = [value for value in downbeats if np.min(np.abs(beats - value)) > TOLERANCE * 2]
    return np.sort(np.concatenate([beats, missing])), downbeats


def _counts(predictions, truth):
    true_positive = sum(np.any(np.abs(np.asarray(truth) - value) <= TOLERANCE) for value in predictions)
    return np.array([true_positive, len(predictions) - true_positive, len(truth) - true_positive])


def _metrics(counts):
    tp, fp, fn = counts
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    return precision, recall, 2 * precision * recall / (precision + recall + 1e-10)


def evaluate(data_dir, checkpoint, downbeat_hints=0, device='cpu'):
    dataset = LSTMBeatDataset(data_dir, 'test')
    model = MidiBeatSS(use_velocity=False, use_scheduled_sampling=True, predict_downbeat=True,
                       use_layernorm=False, dropout=0.15, ignore_bt_guidance=True).to(device)
    model.load_state_dict(_state_dict(checkpoint, device), strict=True)
    model.eval()
    beat_counts = np.zeros(3); downbeat_counts = np.zeros(3)
    previous_beat = previous_downbeat = 0
    state = None
    with torch.no_grad():
        for features, labels, annotation in dataset:
            hints_left = downbeat_hints
            in_onset_group = False
            beat_probs, downbeat_probs = [], []
            for index in range(len(features)):
                feature = features[index].clone()
                if hints_left > 0 and index > 0 and labels[1][index - 1] == 1:
                    feature[3] = feature[4] = labels[1][index - 1]
                    in_onset_group = True
                else:
                    if in_onset_group:
                        hints_left -= 1; in_onset_group = False
                    if hints_left > 0:
                        # Before the requested hints arrive, the evaluator also knows
                        # that intervening events are not downbeats.
                        feature[3] = feature[4] = 0
                    else:
                        feature[3] = previous_beat; feature[4] = previous_downbeat
                beat_logit, downbeat_logit, state = model(feature[None, None].to(device), hx=state)
                beat_prob = torch.sigmoid(beat_logit.squeeze()).item()
                downbeat_prob = torch.sigmoid(downbeat_logit.squeeze()).item()
                beat_probs.append(beat_prob); downbeat_probs.append(downbeat_prob)
                previous_beat = int(beat_prob > 0.4)
                previous_downbeat = int(downbeat_prob > 0.5)
            onsets = np.cumsum(np.expm1(features[:, 1].numpy()))
            beats, downbeats = _beat_times(beat_probs, downbeat_probs, onsets)
            beat_counts += _counts(beats, annotation['beats'])
            downbeat_counts += _counts(downbeats, annotation['downbeats'])
    return {'beat': _metrics(beat_counts), 'downbeat': _metrics(downbeat_counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    for hints in (0, 4):
        result = evaluate(args.data_dir, args.checkpoint, hints, args.device)
        label = 'Ours' if hints == 0 else 'Ours (4 db hints)'
        values = (*result['beat'], *result['downbeat'])
        print(label, ' '.join(f'{100 * value:.1f}' for value in values))


if __name__ == '__main__':
    main()
