"""
Author: Lynn Ye
Created on: 2026/3/19
Brief: 
"""
import random

import mido
import numpy as np
import numpy.random
import torch

from mq.config import parse_config_field, model_config, MIN_PIANO_PITCH, OUT_DIR, RD_SEED
from mq.eval.util import load_bp_model
from mq.util.model import get_state_dict, get_state_dict_p
from mq.model.seq2seq import BeatPhaseTransformer
from mq.util.logger import cllog
from mq.util.mapper import DATA_CLS_MAP
from mq.util.midi import midi_to_note_seq
from mq.post_processing.bp_postproc import pm2s_refined
from mq.util.model import parse_config_param
from mq.util.stream_bpmodel import stream_infer_score

torch.manual_seed(RD_SEED)
numpy.random.seed(RD_SEED)
random.seed(RD_SEED)


def extract_feature(midi_path):
    noteseq = midi_to_note_seq(midi_path)
    noteseq = np.concatenate([noteseq, np.zeros((len(noteseq), 1))], axis=1)

    noteseq[:, 0] -= MIN_PIANO_PITCH

    # Obtain log1p time encoding
    noteseq[1:, 1] = noteseq[1:, 1] - noteseq[:-1, 1]
    noteseq[0, 1] = 0
    noteseq[:, 1:3] = np.log1p(noteseq[:, 1:3])

    feat = torch.tensor(noteseq, dtype=torch.float32)
    return feat


def infer_seq2seq_multbp_model(args, start=0, n_note=None):
    """"""
    assert parse_config_field(config_name=args.config_name, field='model') == 'BeatPhaseTransformer'
    filtered_config = parse_config_param(model_config[args.config_name], BeatPhaseTransformer)
    model = BeatPhaseTransformer(**filtered_config)
    model.load_state_dict(get_state_dict(args))
    model = model.to(args.device)
    model.eval()
    tokenizer = model.tokenizer
    perfseq = midi_to_note_seq(midi_path=args.midi_path)
    n_note = len(perfseq) if n_note is None else n_note
    perfseq = perfseq[start:start + n_note, :]
    perfseq[:, 1] -= perfseq[0, 1]
    if len(perfseq) > tokenizer.max_notes:
        cllog.warn(f"Perf seq longer than max notes not yet implemented. "
                   f"{len(perfseq)} trimmed to first {tokenizer.max_notes} notes")
        perfseq = perfseq[:tokenizer.max_notes, :]
    if 'abs' in tokenizer.config_name and perfseq[-1, 1] > tokenizer.config['max_time']:
        time_mask = perfseq[:, 1] < tokenizer.config['max_time']
        perfseq = perfseq[time_mask]
        cllog.warn("Input perfseq has time longer than max supported time. Cut short to:", np.sum(time_mask), 'notes')

    with torch.no_grad():
        enc_tokens = torch.tensor(tokenizer.tokenize_encoder(perfseq), device=args.device).unsqueeze(0)
        enc_mask = (enc_tokens != tokenizer.token_offset_map['pad'])

        pred_tokens = model.decode(enc_tokens, len(perfseq), enc_mask=enc_mask, temperature=args.temperature)
        if torch.any(pred_tokens == tokenizer.token_offset_map['eos']):
            cllog.warn("Predicted EOS token where it shouldn't")
            indices = torch.where(pred_tokens.squeeze(0) == tokenizer.token_offset_map['eos'])[0]
            even_indices_mask = (indices % 2 == 0)
            pred_tokens[:, indices[even_indices_mask]] = tokenizer.token_offset_map['tactus']
            pred_tokens[:, indices[~even_indices_mask]] = tokenizer.token_offset_map['tatum']

        beat_labels = tokenizer.decode(pred_tokens)

        # Final sanity check
        if len(beat_labels) != len(perfseq):
            cllog.warn("Predicted beat missing labels for some note. trimming perfset")
            perfseq = perfseq[:len(beat_labels), :]

        result = np.concatenate([perfseq, beat_labels], axis=-1)

    return result


def infer_tforce_seq2seq_multbp_model(args, use_kv_cache=False):
    """
    Perform teacher forcing inference for BeatPhaseTransformer
    """
    assert parse_config_field(config_name=args.config_name, field='model') == 'BeatPhaseTransformer'
    filtered_config = parse_config_param(model_config[args.config_name], BeatPhaseTransformer)
    model = BeatPhaseTransformer(**filtered_config)
    model.load_state_dict(get_state_dict(args))
    model = model.to(args.device)
    model.eval()

    tokenizer = model.tokenizer
    dataset_key = parse_config_field(config_name=args.config_name, field='dataset', strict=True)
    dataset_constr = DATA_CLS_MAP[dataset_key]
    filtered_config = parse_config_param(config_dict=model_config[args.config_name],
                                         constr=dataset_constr)
    data = dataset_constr(feature_folder=OUT_DIR + '/bp-acpas/multbp', split='validation', **filtered_config)

    feat, label = data[12]
    gt_pitches, gt_beats = tokenizer.decode(feat), tokenizer.decode(label)
    gt_result = np.concatenate([gt_pitches, gt_beats], axis=1)

    with torch.no_grad():
        enc_tokens = feat.to(args.device).unsqueeze(0)
        enc_mask = (enc_tokens != tokenizer.token_offset_map['pad'])
        label = label.to(args.device).unsqueeze(0)

        if not use_kv_cache:
            pred_tokens = model.decode_tf(enc_tokens, len(gt_pitches), gt_labels=label, enc_mask=enc_mask)
        else:
            pred_tokens = model.decode_tf_kv(enc_tokens, len(gt_pitches), gt_labels=label, enc_mask=enc_mask)

        if torch.any(pred_tokens == tokenizer.token_offset_map['eos']):
            cllog.warn("Predicted EOS token where it shouldn't")
            indices = torch.where(pred_tokens.squeeze(0) == tokenizer.token_offset_map['eos'])[0]
            even_indices_mask = (indices % 2 == 0)
            pred_tokens[:, indices[even_indices_mask]] = tokenizer.token_offset_map['tactus']
            pred_tokens[:, indices[~even_indices_mask]] = tokenizer.token_offset_map['tatum']

        beat_labels = tokenizer.decode(pred_tokens)

        result = np.concatenate([gt_pitches, beat_labels], axis=-1)

    print('Val acc:', (pred_tokens == label[..., 1:1 + pred_tokens.shape[-1]]).float().mean())  # Expect: tensor(0.9863)
    return result


def run_seq2seq_teacher_forcing_test(args):
    # result = infer_tforce_seq2seq_multbp_model(args, use_kv_cache=False)
    result = infer_tforce_seq2seq_multbp_model(args, use_kv_cache=True)
    return result


def run_seq2seq_inference(args):
    model = load_bp_model(args.config_name, args.model_state_dict_path)
    return stream_infer_score(args.midi_path, model, out_dir=args.out_dir,
                              start=args.start, length=args.length)
