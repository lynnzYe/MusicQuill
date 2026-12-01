"""
Author: Lynn Ye
Created on: 2026/4/6
Brief: 
"""
import argparse
import pathlib
import numpy as np
import pandas as pd
import pickle
from mq.config import dotenv_config, OUT_DIR
from tqdm import tqdm
import os
import json

from mq.eval.util import eval_score, load_bp_model, load_online_mbt_model
from mq.util.online_mbt_infer import batch_online_predict_beats, bt_prediction_to_score_midi
from mq.util.pm2s_infer import pm2s_infer_all, RNNJointBeatProcessor
from mq.util.stream_bpmodel import batch_infer_streaming, bp_prediction_to_score_midi, score_midi_to_mxl_music21, \
    score_midi_to_mxl_mscore, copy_perf_midi, LOOKAHEAD_NOTES, CONTEXT_LEN, SHIFT_ENCODER_NOTES, \
    abs_sequential_infer_streaming
from mq.model.seq2seq import BeatPhaseTransformer
from mq.util.logger import cllog
from mq.util.midi import midi_to_note_seq, extract_annot_note_seq


def save_test_note_seq(out_path=OUT_DIR + "/eval",
                       data_csv_path=None,
                       out_name='eval_noteseqs.pkl'):
    assert data_csv_path is not None
    data = pd.read_csv(data_csv_path)
    data['midi_path'] = data['midi_path'].str.replace('/nasap/', '/tim-asap-dataset/', regex=False)

    test_data = data[(data['split'] == 'test') & (data['source'] == 'nASAP')]
    perf_midi_paths = test_data['midi_path'].tolist()
    noteseqs = []
    for i, p in tqdm(enumerate(perf_midi_paths), total=len(perf_midi_paths)):
        noteseqs.append((p, midi_to_note_seq(p)))
    pickle.dump(noteseqs, open(os.path.join(out_path, out_name), 'wb'))


def eval_seq2seq_score(model: BeatPhaseTransformer, noteseq_path, out_dir=OUT_DIR + "/eval/default_seq2seq",
                       prefix='', reset_cache=False,
                       lookhead_notes=LOOKAHEAD_NOTES, context_len=CONTEXT_LEN,
                       shift_encoder_notes=SHIFT_ENCODER_NOTES):
    """
    :param model:
    :param noteseq_path: path to precomputed .pkl note sequences (save_test_note_seq)
    :param prefix: may add identifies before paths
    :param out_dir: for caching intermediary products
    :return:
    """
    cllog.info("============================")
    cllog.info("=  Evaluating offline mbt  =")
    cllog.info("============================")
    assert os.path.exists(noteseq_path), 'require precomputed noteseq path to proceed'
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    noteseqs = pickle.load(open(noteseq_path, 'rb'))
    # noteseqs = noteseqs[:2]  # debug

    # 1. Perform batch autoregressive inference (simulate online use case)
    bp_infer_result_path = os.path.join(out_dir, f"{prefix}bp_pred.pkl")
    if reset_cache or not os.path.exists(bp_infer_result_path):
        if 'abs' in model.tokenizer.config_name:
            results = abs_sequential_infer_streaming(model, noteseqs,
                                                     lookhead_notes=lookhead_notes,
                                                     context_len=context_len,
                                                     shift_encoder_notes=shift_encoder_notes,
                                                     )
        else:
            results = batch_infer_streaming(model, noteseqs,
                                            lookhead_notes=lookhead_notes,
                                            context_len=context_len,
                                            shift_encoder_notes=shift_encoder_notes,
                                            )
        pickle.dump(results, open(bp_infer_result_path, 'wb'))
    else:
        cllog.info("Using cached beat phase prediction result")

    # 2. Use bp label to obtain score midi
    cllog.info("Converting beat phase prediction to score midi")
    score_mid_dir = os.path.join(out_dir, f'{prefix}score_mid')
    bp_prediction_to_score_midi(model.tokenizer, bp_infer_result_path,
                                out_dir=score_mid_dir, reset_cache=reset_cache)

    # 3. Convert score midi to xml using music21/mscore
    cllog.info("Converting score midi to mxl")
    xml_dir = os.path.join(out_dir, f'{prefix}mxl')
    # score_midi_to_mxl_music21(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache) # music21 too much error
    score_midi_to_mxl_mscore(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache)

    # 4. Run muster evaluation (memory-intensive, time-consuming)
    cllog.info("Running Score evaluation")
    muster_dir = os.path.join(out_dir, f'{prefix}metrics')
    eval_score(xml_dir, out_dir=muster_dir, reset_cache=reset_cache)


def eval_online_score(model, noteseq_path, out_dir=OUT_DIR + "/eval/default_online",
                      prefix='', reset_cache=False):
    """
    :param model:
    :param noteseq_path: path to precomputed .pkl note sequences (save_test_note_seq)
    :param prefix: may add identifies before paths
    :param out_dir: for caching intermediary products
    :return:
    """
    cllog.info("===========================")
    cllog.info("=  Evaluating online mbt  =")
    cllog.info("===========================")
    assert os.path.exists(noteseq_path), 'require precomputed noteseq path to proceed'
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    noteseqs = pickle.load(open(noteseq_path, 'rb'))
    # noteseqs = noteseqs[:2]    # debug

    # 1. Perform online autoregressive inference (simulate online use case)
    bt_infer_result_path = os.path.join(out_dir, f"{prefix}bt_pred.pkl")

    if reset_cache or not os.path.exists(bt_infer_result_path):
        results = batch_online_predict_beats(model, noteseqs)
        pickle.dump(results, open(bt_infer_result_path, 'wb'))
    else:
        cllog.info("Using cached online beat prediction result")

    # 2. Use bp label to obtain score midi
    cllog.info("Converting beat prediction to score midi")
    score_mid_dir = os.path.join(out_dir, f'{prefix}score_mid')
    bt_prediction_to_score_midi(bt_infer_result_path, noteseqs=noteseqs,
                                out_dir=score_mid_dir, reset_cache=reset_cache)

    # 3. Convert score midi to xml using music21/mscore
    cllog.info("Converting score midi to mxl")
    xml_dir = os.path.join(out_dir, f'{prefix}mxl')
    # score_midi_to_mxl_music21(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache) # music21 too much error
    score_midi_to_mxl_mscore(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache)

    # 4. Run muster evaluation (memory-intensive, time-consuming)
    cllog.info("Running Score evaluation")
    muster_dir = os.path.join(out_dir, f'{prefix}metrics')
    eval_score(xml_dir, out_dir=muster_dir, reset_cache=reset_cache)


def eval_naive_perf_muster(noteseq_path, out_dir=OUT_DIR + "/eval/naive_mscore",
                           prefix='', reset_cache=False):
    """
    Directly convert performance MIDI to score using mscore, and check the MUSTER metric
    :param noteseq_path:
    :param out_dir:
    :param prefix:
    :param reset_cache:
    :return:
    """
    cllog.info("=====================")
    cllog.info("= Evaluating mscore =")
    cllog.info("=====================")
    assert os.path.exists(noteseq_path), 'require precomputed noteseq path to proceed'
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    noteseqs = pickle.load(open(noteseq_path, 'rb'))

    # 1. Copy perf midi
    cllog.info("Converting beat phase prediction to score midi")
    score_mid_dir = os.path.join(out_dir, f'{prefix}score_mid')
    copy_perf_midi(noteseqs, out_dir=score_mid_dir, reset_cache=reset_cache)

    # 2. Convert score midi to xml using music21/Musescore
    cllog.info("Converting score midi to mxl")
    xml_dir = os.path.join(out_dir, f'{prefix}mxl')
    # score_midi_to_mxl_music21(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache)  # music21 too much error
    score_midi_to_mxl_mscore(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache)

    # 3. Run muster evaluation (memory-intensive, time-consuming)
    cllog.info("Running Score evaluation")
    muster_dir = os.path.join(out_dir, f'{prefix}muster')
    eval_score(xml_dir, out_dir=muster_dir, reset_cache=reset_cache)


def eval_pm2s(noteseq_path, out_dir=OUT_DIR + "/eval/default_pm2s", prefix='', reset_cache=False,
              checkpoint=None):
    cllog.info("=====================")
    cllog.info("=  Evaluating PM2S  =")
    cllog.info("=====================")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    noteseqs = pickle.load(open(noteseq_path, 'rb'))

    prediction_path = out_dir / f'{prefix}bt_pred.pkl'
    if reset_cache or not prediction_path.exists():
        processor = RNNJointBeatProcessor(state_dict_path=checkpoint)
        results = pm2s_infer_all(processor, noteseqs)
        pickle.dump(results, open(prediction_path, 'wb'))

    score_mid_dir = out_dir / f'{prefix}score_mid'
    bt_prediction_to_score_midi(str(prediction_path), noteseqs, out_dir=str(score_mid_dir),
                                reset_cache=reset_cache)

    # 1. Convert score midi to xml using music21/Musescore
    cllog.info("Converting score midi to mxl")
    xml_dir = os.path.join(out_dir, f'{prefix}mxl')
    score_midi_to_mxl_mscore(score_mid_dir, out_dir=xml_dir, reset_cache=reset_cache)

    # 2. Run muster evaluation (memory-intensive, time-consuming)
    cllog.info("Running Score evaluation")
    metric_dir = os.path.join(out_dir, f'{prefix}metrics')
    eval_score(xml_dir, out_dir=metric_dir, reset_cache=reset_cache)


def run_bp_eval(args, m2s_noteseq_path, out_dir):
    model = load_bp_model(args.config_name, args.model_state_dict_path)
    eval_seq2seq_score(model,
                       noteseq_path=m2s_noteseq_path,
                       out_dir=out_dir,
                       shift_encoder_notes=args.shift_encoder_notes,
                       lookhead_notes=args.lookhead_notes,
                       context_len=args.context_len
                       )


def run_naive_mscore(args, m2s_noteseq_path, out_dir):
    eval_naive_perf_muster(noteseq_path=m2s_noteseq_path,
                           out_dir=out_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_name', type=str)
    parser.add_argument('--model_state_dict_path', type=str)
    parser.add_argument('--midi_path', type=str)
    parser.add_argument('--out_dir', type=str)
    parser.add_argument('--out_name', type=str)
    parser.add_argument('--noteseq_path', type=str, help='Path to precomputed test noteseq')
    parser.add_argument('--mode', type=str, default='unknown',
                        choices=['unknown', 'online', 'offline', 'guided', 'naive', 'pm2s'])
    parser.add_argument('--data_csv_path', type=str)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--temperature', type=float, default=0.0)  # default greedy

    parser.add_argument('--shift_encoder_notes', type=int, default=SHIFT_ENCODER_NOTES)
    parser.add_argument('--lookhead_notes', type=int, default=LOOKAHEAD_NOTES)
    parser.add_argument('--context_len', type=int, default=CONTEXT_LEN)

    args = parser.parse_args()
    return args


def run_eval(args):
    out_save_dir = os.path.join(args.out_dir, args.out_name)
    if args.mode == 'unknown':
        cllog.warn("Please provide a mode for evaluation")
    elif args.mode == 'offline':
        run_bp_eval(args, args.noteseq_path, out_dir=out_save_dir)
    elif args.mode == 'online':
        model = load_online_mbt_model(args.config_name, args.model_state_dict_path)
        eval_online_score(model, args.noteseq_path, out_dir=out_save_dir)
    elif args.mode == 'pm2s':
        eval_pm2s(args.noteseq_path, out_dir=out_save_dir,
                  checkpoint=args.model_state_dict_path)
    elif args.mode == 'naive':
        run_naive_mscore(args, args.noteseq_path, out_dir=out_save_dir)
    else:
        raise ValueError(f'Unsupported evaluation mode: {args.mode}')


def main():
    args = parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
