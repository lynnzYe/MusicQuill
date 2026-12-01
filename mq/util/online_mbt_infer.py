"""
Author: Lynn Ye
Created on: 2026/4/10
Brief: 
"""
import torch
import numpy as np
import pickle
from pathlib import Path
from mq.config import MIN_PIANO_PITCH, OUT_DIR, MAX_PIANO_PITCH
from mq.eval.util import load_online_mbt_model
from tqdm import tqdm
import os
import soundfile as sf
from mq.post_processing.bp_postproc import pm2s_refined
from mq.post_processing.bt_postproc import beat_probs_to_beat_time, beat_prob_to_note_matrix, refine_online_bp
from mq.util.midi import midi_to_note_seq, sonify_beats
from mq.util.model import get_dynamic_batches
import mido
import json


def online_predict_beats(model, midiseq: np.ndarray, device='cpu'):
    """
    Return timestamps for beat and downbeat.
    :param args:
    :return:
    """
    note_sequence = midiseq.copy()

    prev_onset_time = 0

    dum0_b, dum0_db, hx = model(torch.tensor([88, 0, 0, 0, 0], device=device).unsqueeze(0).unsqueeze(0))
    # hx = None

    prev_bt_label = 0
    prev_dbt_label = 0

    beats = []
    downbeat_mask = []

    beat_probs = []
    downbeat_probs = []
    with torch.no_grad():
        for i in tqdm(range(note_sequence.shape[0])):
            pitch, onset_time, duration, velocity = note_sequence[i]
            dt = np.log1p(onset_time - prev_onset_time)
            prev_onset_time = onset_time
            feat = torch.tensor([pitch - MIN_PIANO_PITCH, dt, velocity, prev_bt_label, prev_dbt_label],
                                device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            bt_lgt, dbt_lgt, hx = model(feat, hx=hx)

            beat_prob = torch.sigmoid(bt_lgt.squeeze())
            downbeat_prob = torch.sigmoid(dbt_lgt.squeeze())
            pred_bt = (beat_prob > 0.4).item()  # Heuristically tuned on val set
            pred_dbt = (downbeat_prob > 0.5).item() if dbt_lgt is not None else False
            if pred_bt:
                beats.append(onset_time)
                if pred_dbt:
                    downbeat_mask.append(0)
                else:
                    downbeat_mask.append(1)

            beat_probs.append(beat_prob)
            downbeat_probs.append(downbeat_prob)
            prev_bt_label = pred_bt
            prev_dbt_label = pred_dbt

    return beat_probs, downbeat_probs


def batch_online_predict_beats(model, noteseqs, batch_size=64, device='cpu'):
    """
    Batch version of online_predict_beats.
    :param midiseqs_dict: Dictionary mapping path -> np.ndarray note sequence
    :return: Dictionary mapping path -> {'beat_probs': [...], 'downbeat_probs': [...]}
    """
    # 1. Prepare and Sort Data
    noteseqs.sort(key=lambda x: -len(x[1]))
    batches = get_dynamic_batches(noteseqs, max_batch_size=batch_size)
    results = {}

    model.to(device)
    model.eval()

    # 2. Process in Batches
    for batch_items in tqdm(batches, desc="Processing Batches"):
        batch_paths = [x[0] for x in batch_items]
        # Convert to tensors immediately for GPU efficiency
        batch_seqs = [torch.from_numpy(x[1]).float().to(device) for x in batch_items]

        curr_batch_size = len(batch_paths)
        max_len = len(batch_seqs[0])  # First is the longest due to get_dynamic_batches sorting

        # Initialize containers and states
        batch_beat_probs = [[] for _ in range(curr_batch_size)]
        batch_downbeat_probs = [[] for _ in range(curr_batch_size)]

        prev_onset_times = torch.zeros(curr_batch_size, device=device)
        prev_bt_label = torch.zeros(curr_batch_size, device=device)
        prev_dbt_label = torch.zeros(curr_batch_size, device=device)

        # Initial dummy hidden state (matching your online_predict_beats logic)
        dummy_feat = torch.tensor([88, 0, 0, 0, 0], device=device).float().repeat(curr_batch_size, 1, 1)
        _, _, hx = model(dummy_feat)

        with torch.no_grad():
            for step in range(max_len):
                # Mask to handle sequences shorter than the longest in this specific batch
                active_mask = torch.tensor([step < len(s) for s in batch_seqs], device=device)

                # Collect attributes for the current note across the batch
                # We use 88 as pad for inactive sequences
                pitches = torch.full((curr_batch_size,), MAX_PIANO_PITCH + 1, device=device)
                onsets = torch.zeros(curr_batch_size, device=device)
                velocities = torch.zeros(curr_batch_size, device=device)

                for b_idx in range(curr_batch_size):
                    if active_mask[b_idx]:
                        # batch_seqs[b_idx] shape is [N, 4] -> (pitch, onset, dur, vel)
                        note = batch_seqs[b_idx][step]
                        pitches[b_idx], onsets[b_idx], _, velocities[b_idx] = note

                # Calculate delta time (log scale)
                dt = torch.log1p(onsets - prev_onset_times)

                # Build feature: [pitch_rel, dt, velocity, prev_bt, prev_dbt]
                # Shape: [Batch, 1, 5]
                feat = torch.stack([
                    pitches - MIN_PIANO_PITCH,
                    dt,
                    velocities,
                    prev_bt_label,
                    prev_dbt_label
                ], dim=-1).unsqueeze(1)

                # RNN/Transformer Forward Pass
                bt_lgt, dbt_lgt, hx = model(feat, hx=hx)

                # Squeeze to [Batch]
                bt_prob = torch.sigmoid(bt_lgt.squeeze())
                dbt_prob = torch.sigmoid(dbt_lgt.squeeze()) if dbt_lgt is not None else torch.zeros_like(bt_prob)

                # Thresholding for next-step feedback
                pred_bt = (bt_prob > 0.4).float()
                pred_dbt = (dbt_prob > 0.5).float()

                # Record results only for active sequences
                for b_idx in range(curr_batch_size):
                    if active_mask[b_idx]:
                        batch_beat_probs[b_idx].append(bt_prob[b_idx].item())
                        batch_downbeat_probs[b_idx].append(dbt_prob[b_idx].item())

                # Update autoregressive state
                prev_onset_times = onsets
                prev_bt_label = pred_bt
                prev_dbt_label = pred_dbt

        # Store batch results into final dictionary
        for b_idx, path in enumerate(batch_paths):
            results[path] = (batch_beat_probs[b_idx], batch_downbeat_probs[b_idx])

    return results


def bt_prediction_to_score_midi(bt_path, noteseqs, out_dir=OUT_DIR + "/eval/smid", reset_cache=False):
    Path(out_dir).mkdir(exist_ok=True, parents=True)
    bt_data = pickle.load(open(bt_path, 'rb'))
    midi_paths = list(bt_data.keys())
    path_dict = {}
    noteseq_dict = {k[0]: k[1] for k in noteseqs}
    for i, mid_path in tqdm(enumerate(midi_paths), total=len(midi_paths)):
        mid_name = mid_path.rsplit('/data/')[-1].split('/', 1)[-1].replace('/', '_')
        out_path = os.path.join(out_dir, mid_name)
        path_dict[mid_path] = {'smid': out_path}
        if not reset_cache and os.path.exists(out_path): continue
        noteseq = noteseq_dict[mid_path]
        beat_probs, downbeat_probs = bt_data[mid_path]
        assert len(beat_probs) == len(noteseq)
        note_mat = beat_prob_to_note_matrix(midiseq=noteseq, beat_probs=beat_probs, downbeat_probs=downbeat_probs)
        mid = pm2s_refined(note_mat)
        mid.save(out_path)
    json.dump(path_dict, open(out_dir + '/paths.json', 'w'))


def debug_gen_smid():
    config_name = 'beat_ss_db'
    ckpt_path = '/Users/kurono/Desktop/CMU/15798/final/mbt/trdata/beat_ckpt/beatss/beatss_db_512.ckpt'
    # midi_path = '/Users/kurono/Documents/code/data/asap-dataset/Beethoven/Piano_Sonatas/1-1/KimG01.mid'
    midi_path = '/Users/kurono/Documents/code/data/nasap_bp/Chopin/Etudes_op_10/12/ZhangYunling02M.mid'
    model = load_online_mbt_model(config_name, ckpt_path)
    noteseq = midi_to_note_seq(midi_path)
    beat_probs, downbeat_probs = online_predict_beats(model, noteseq)
    beats, is_downbeat = beat_probs_to_beat_time(beat_probs, downbeat_probs, noteseq[:, 1])

    note_mat = beat_prob_to_note_matrix(noteseq, beat_probs, downbeat_probs)
    note_mat = refine_online_bp(note_mat)

    mid = pm2s_refined(note_mat)
    audio = sonify_beats(beats, 44100, phase=~is_downbeat)

    mid.save(os.path.join(OUT_DIR, 'gen_midi', 'online.mid'))
    sf.write(os.path.join(OUT_DIR, 'gen_midi', 'online_sonify.wav'), audio, 44100)


def debug_main():
    debug_gen_smid()


def main():
    print("Hello, world!")


if __name__ == "__main__":
    # main()
    debug_main()
