"""
Author: Lynn Ye
Created on: 2026/4/6
Brief: 
"""
import json
import os.path
import pickle
import time
from pathlib import Path
import shutil
from music21 import converter
import subprocess
from mq.config import parse_config_field, model_config, OUT_DIR, MIN_PIANO_PITCH
from mq.data.multbp_tokenizer import MultBPTokenizer
from mq.eval.util import load_bp_model
from mq.post_processing.bp_types import BeatPoint
from mq.util.logger import cllog
from mq.util.model import get_state_dict, get_state_dict_p, get_dynamic_batches
from mq.model.seq2seq import BeatPhaseTransformer
from mq.util.midi import midi_to_note_seq
import torch
from tqdm.auto import tqdm
import numpy as np

from mq.util.model import parse_config_param
from mq.post_processing.bp_postproc import pm2s_refined

# Simulate online environment
LOOKAHEAD_NOTES = 16
CONTEXT_LEN = 64
SHIFT_ENCODER_NOTES = 64  # Simulates when to trigger offline prediction (e.g. 60 notes accumulated till latest event)


def find_musescore():
    configured = os.getenv('MUSESCORE_PATH')
    if configured and Path(configured).is_file():
        return configured
    candidates = ('mscore', 'musescore', 'MuseScore4')
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable:
            return executable
    raise FileNotFoundError(
        'MuseScore 4 is required for score evaluation. Add it to PATH or set MUSESCORE_PATH.'
    )


def tokenize_encoder_batch(tokenizer, batch_note_seq, max_batch_notes, device='cpu'):
    token_lists = []
    for seq in batch_note_seq:
        # seq[:, 0] -= MIN_PIANO_PITCH
        token_lists.append(tokenizer.tokenize_encoder(seq, max_batch_notes))

    return torch.from_numpy(np.array(token_lists)).to(device)


def batch_infer_streaming(model: BeatPhaseTransformer, noteseqs, batch_size=64, temperature=0,
                          lookhead_notes=LOOKAHEAD_NOTES, context_len=CONTEXT_LEN,
                          shift_encoder_notes=SHIFT_ENCODER_NOTES):
    """
    New version of batch infer streaming,
    """

    # Sort descending (longest first)
    noteseqs.sort(key=lambda x: -len(x[1]))
    batches = get_dynamic_batches(noteseqs, max_batch_size=batch_size)

    # Simulate online setup: how many notes we "commit" to each hop
    effective_note_step = shift_encoder_notes - lookhead_notes
    results = {}

    # NEW: Determine if we are in tactum mode to set the token multiplier
    is_tactum = 'tactum' in model.tokenizer.token_type_list
    t_mul = 1 if is_tactum else 2

    pred_func = model.predict_tactum if is_tactum else model.predict

    for batch_items in tqdm(batches, desc="Processing Batches", position=0, leave=True, ncols=100):
        batch_paths = [x[0] for x in batch_items]
        batch_seqs = [x[1] for x in batch_items]
        max_batch_notes = len(batch_seqs[0])

        # Encoder tokens ALWAYS use 2 tokens per note (Pitch, Time)
        midi_tokens = tokenize_encoder_batch(model.tokenizer, batch_seqs, max_batch_notes=max_batch_notes)

        # NEW: Allocation uses t_mul (1 for tactum, 2 for seq2seq)
        all_pred_beat_tokens = torch.zeros((len(batch_seqs), max_batch_notes * t_mul), dtype=torch.long)
        actual_note_lengths = torch.tensor([len(s) for s in batch_seqs])

        pbar_notes = tqdm(
            total=max_batch_notes,
            desc="  └ Streaming Notes",
            position=1,
            leave=False,
            ncols=100,
            mininterval=0.1
        )

        curr_note_idx = 0
        while curr_note_idx < max_batch_notes:
            # --- WINDOW LIMITS (Encoder) ---
            i_enc_note_start = max(0, curr_note_idx - context_len)
            i_enc_note_end = min(max_batch_notes, curr_note_idx + shift_encoder_notes)

            # Encoder is always interleaved Pitch/Time (* 2)
            enc_tokens = midi_tokens[:, i_enc_note_start * 2: i_enc_note_end * 2]

            # --- DECODER CONTEXT ---
            # NEW: History uses t_mul
            i_dec_nctx_start = i_enc_note_start
            i_dec_nctx_end = curr_note_idx
            prev_beat_context = all_pred_beat_tokens[:, i_dec_nctx_start * t_mul: i_dec_nctx_end * t_mul]

            # --- PREDICTION RANGE ---
            is_last_chunk = (curr_note_idx + shift_encoder_notes >= max_batch_notes)
            notes_to_predict = (max_batch_notes - curr_note_idx) if is_last_chunk else effective_note_step

            # 1. Obtain token prediction results
            new_beat_tokens = pred_func(
                encoder_input=enc_tokens,
                prev_beat_tokens=prev_beat_context,
                pred_n_notes=notes_to_predict,
                temperature=temperature,
            )

            # 2. Filter predictions and commit
            notes_remaining = (actual_note_lengths - curr_note_idx).clamp(min=0)
            notes_to_commit = torch.clamp(notes_remaining, max=notes_to_predict)

            # NEW: mask creation uses t_mul
            token_indices = torch.arange(notes_to_predict * t_mul, device=new_beat_tokens.device)
            commit_mask = token_indices.unsqueeze(0) < (notes_to_commit.to(new_beat_tokens.device) * t_mul).unsqueeze(1)

            t_start = curr_note_idx * t_mul
            t_end = t_start + (notes_to_predict * t_mul)

            # Mask and commit
            all_pred_beat_tokens[:, t_start:t_end] = torch.where(
                commit_mask,
                new_beat_tokens,
                torch.zeros_like(new_beat_tokens)
            )

            # 3. Advance the window
            curr_note_idx += notes_to_predict
            pbar_notes.update(notes_to_predict)

        pbar_notes.close()

        # 4. Cleanup
        for idx, path in enumerate(batch_paths):
            # NEW: Slicing output uses t_mul
            v_len = actual_note_lengths[idx] * t_mul
            results[path] = all_pred_beat_tokens[idx, :v_len].tolist()

    return results


def abs_single_infer_streaming(model, noteseq, temperature=0,
                               lookhead_notes=LOOKAHEAD_NOTES, context_len=CONTEXT_LEN,
                               shift_encoder_notes=SHIFT_ENCODER_NOTES,
                               device='cpu'):
    path, seq = noteseq
    num_notes = len(seq)
    is_tactum = 'tactum' in model.tokenizer.token_type_list
    t_mul = 1 if is_tactum else 2
    pred_func = model.predict_tactum if is_tactum else model.predict

    all_pred_beat_tokens = torch.zeros(num_notes * t_mul, dtype=torch.long)

    curr_note_idx = 0
    while curr_note_idx < num_notes:
        # --- 1. DYNAMIC FUTURE BOUNDARY ---
        t_now = seq[curr_note_idx, 1]

        # Search for notes within the 10s window
        t_limit_idx = np.searchsorted(seq[:, 1], t_now + 9.9, side='left')

        # Determine the end of our encoder window
        i_enc_end = min(num_notes, curr_note_idx + shift_encoder_notes, t_limit_idx)

        # SAFETY: Handle IOI > 10s
        # If no notes were found within 10s (t_limit_idx == curr_note_idx),
        # we must force-include the next note and clip its onset time later.
        if i_enc_end <= curr_note_idx:
            i_enc_end = min(num_notes, curr_note_idx + 1)
            cllog.warn(f"[{path}] IOI > 10s detected at note {curr_note_idx}. Forcing window advancement.")

        # --- 2. DYNAMIC BACKFILL (CONTEXT) ---
        t_end = seq[i_enc_end - 1, 1]
        t_min_allowed = t_end - 9.9
        t_past_limit_idx = np.searchsorted(seq[:, 1], t_min_allowed, side='left')
        i_enc_start = max(t_past_limit_idx, curr_note_idx - context_len)

        # --- 3. CHUNK PREPARATION & TEMPORAL CLIPPING ---
        chunk = seq[i_enc_start:i_enc_end].copy()
        t_offset = chunk[0, 1]
        chunk[:, 1] -= t_offset

        # FINAL SAFETY CLIP:
        # If the gap was so large that even after shifting the last note is > 10s
        if chunk[-1, 1] > 9.9:
            cllog.warn(f"[{path}] Encountered chunk > 10s ({chunk[-1, 1]:.2f}s). Performing onset clipping.")
            # Clip all onsets in this chunk to be within the valid range
            # This preserves order but caps the 'waiting time' at 9.9s
            chunk[:, 1] = np.clip(chunk[:, 1], 0, 9.9)

        # --- 4. TOKENIZE & INFER ---
        # chunk[:, 0] -= MIN_PIANO_PITCH  # Handled in tokenizer. I was wrong. Should use 128 instead of 88 class.....
        enc_tokens = model.tokenizer.tokenize_encoder(chunk, length=len(chunk))
        enc_tokens = torch.from_numpy(enc_tokens).long().unsqueeze(0).to(device)

        prev_beat_context = all_pred_beat_tokens[i_enc_start * t_mul: curr_note_idx * t_mul]
        prev_beat_context = prev_beat_context.unsqueeze(0).to(device)

        notes_in_window = i_enc_end - curr_note_idx

        new_tokens = pred_func(
            encoder_input=enc_tokens,
            prev_beat_tokens=prev_beat_context,
            pred_n_notes=notes_in_window,
            temperature=temperature,
        )

        # --- 5. DYNAMIC COMMITMENT ---
        is_last_chunk = i_enc_end == num_notes
        if is_last_chunk:
            notes_to_keep = notes_in_window
        else:
            # Shift while leaving the lookahead buffer for the next step
            notes_to_keep = max(1, notes_in_window - lookhead_notes)

        t_start = curr_note_idx * t_mul
        t_end_commit = t_start + (notes_to_keep * t_mul)
        all_pred_beat_tokens[t_start:t_end_commit] = new_tokens[0, :notes_to_keep * t_mul].detach().cpu()

        curr_note_idx += notes_to_keep

    return all_pred_beat_tokens.tolist()


def abs_sequential_infer_streaming(model, noteseqs, **kwargs):
    """
    Wrapper to process multiple sequences one by one.
    """
    results = {}
    for i, (path, seq) in tqdm(enumerate(noteseqs), total=len(noteseqs)):
        results[path] = abs_single_infer_streaming(model, (path, seq), **kwargs)
    return results


def bp_prediction_to_score_midi(tokenizer: MultBPTokenizer, bp_path, out_dir=OUT_DIR + "/eval/smid",
                                reset_cache=False):
    Path(out_dir).mkdir(exist_ok=True, parents=True)
    bp_data = pickle.load(open(bp_path, 'rb'))
    midi_paths = list(bp_data.keys())
    path_dict = {}
    for i, mid_path in tqdm(enumerate(midi_paths), total=len(midi_paths)):
        # 1. Check whether to skip due to caching
        mid_name = mid_path.rsplit('/data/')[-1].split('/', 1)[-1].replace('/', '_')
        out_path = os.path.join(out_dir, mid_name)
        path_dict[mid_path] = {'smid': out_path}
        if not reset_cache and os.path.exists(out_path): continue

        # 2. Decode beat phase tokens and apply online-simulated post-processing to generate score midi
        bphase = tokenizer.decode(bp_data[mid_path])
        if isinstance(bphase, dict):
            raise TypeError('Dictionary beat-phase output belongs to the removed fused-BP pipeline.')
        mid = bp_phase_to_score_midi(mid_path, bphase)
        mid.save(out_path)
    json.dump(path_dict, open(out_dir + '/paths.json', 'w'))


def copy_perf_midi(noteseqs: list, out_dir=OUT_DIR + "/eval/smid", reset_cache=False):
    Path(out_dir).mkdir(exist_ok=True, parents=True)

    path_dict = {}
    for i, (mid_path, _) in tqdm(enumerate(noteseqs), total=len(noteseqs)):
        # 1. Check whether to skip due to caching
        mid_name = mid_path.rsplit('/data/')[-1].split('/', 1)[-1].replace('/', '_')
        out_path = os.path.join(out_dir, mid_name)
        path_dict[mid_path] = {'smid': out_path}
        if not reset_cache and os.path.exists(out_path): continue
        shutil.copy(mid_path, out_path)

    json.dump(path_dict, open(out_dir + '/paths.json', 'w'))


def bp_phase_to_score_midi(mid_path: str, bphase: np.ndarray, length=None, start=0):
    mid_seq = midi_to_note_seq(mid_path)
    if length is None: length = len(mid_seq) - start
    mid_seq = mid_seq[start:start + length, :]
    assert len(mid_seq) == len(bphase)
    notemat = np.concatenate([mid_seq, bphase], axis=1)
    mid = pm2s_refined(notemat)
    return mid


def score_midi_to_mxl_music21(midi_dir, out_dir=OUT_DIR + "/eval/mxl", reset_cache=False):
    Path(out_dir).mkdir(exist_ok=True, parents=True)
    files = os.listdir(midi_dir)
    assert 'paths.json' in files
    path_dict = json.load(open(midi_dir + "/paths.json", 'r'))

    for key, paths in tqdm(path_dict.items(), total=len(path_dict)):
        # 1. Check whether to use cache
        name = paths['smid'].rsplit('/', 1)[-1].replace('.mid', '')
        out_path = os.path.join(out_dir, name + '.mxl')
        path_dict[key]['mxl'] = out_path
        if not reset_cache and os.path.exists(out_path): continue

        # 2. Convert score midi to mxl
        score = converter.parse(os.path.join(paths['smid']))
        score.write('musicxml', fp=out_path)
    json.dump(path_dict, open(out_dir + '/paths.json', 'w'))


def score_midi_to_mxl_mscore(midi_dir, out_dir, reset_cache=False):
    Path(out_dir).mkdir(exist_ok=True, parents=True)

    with open(os.path.join(midi_dir, 'paths.json'), 'r') as f:
        path_dict = json.load(f)

    for key, paths in tqdm(path_dict.items()):
        name = paths['smid'].split('/')[-1].replace('.mid', '')
        out_path = os.path.join(out_dir, f"{name}.mxl")

        # 1. Cache Check
        if not reset_cache and os.path.exists(out_path):
            path_dict[key]['mxl'] = out_path
            continue

        # 2. MuseScore CLI Conversion
        # Syntax: mscore -o "output.mxl" "input.mid"
        input_path = paths['smid']
        try:
            subprocess.run([
                find_musescore(),
                "-o", out_path,
                input_path
            ], check=True, capture_output=True)  # capture_output keeps the terminal clean
            path_dict[key]['mxl'] = out_path
        except subprocess.CalledProcessError as e:
            print(f"Error converting {input_path}: {e.stderr.decode()}")

    # 3. Update paths.json
    with open(os.path.join(out_dir, 'paths.json'), 'w') as f:
        json.dump(path_dict, f, indent=4)


def stream_infer_score(midi_path, model, out_dir=OUT_DIR + '/gen_midi', start=0, length=None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    noteseq = midi_to_note_seq(midi_path)
    if length is None: length = len(noteseq)
    length = min(len(noteseq) - start, length)
    noteseq = noteseq[start:start + length, :]
    results = batch_infer_streaming(model, [
        (midi_path, noteseq),
        # (path2, noteseq2)
    ], temperature=0.0)
    bp = model.tokenizer.decode(results[midi_path])
    mid = bp_phase_to_score_midi(midi_path, bp, length=length, start=start)
    name = midi_path.rsplit('/', 1)[-1].replace('.mid', '').replace('.midi', '') + '_score.mid'
    output_path = os.path.join(out_dir, name)
    mid.save(output_path)
    return output_path
