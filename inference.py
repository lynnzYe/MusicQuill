"""
Author: Lynn Ye
Created on: 2026/4/6
Brief: Inference script for LSTM and Transformer

Mode:
1. beat inference (applies only to the LSTM model)
2. score inference (produce the score MIDI ready to be converted to MusicXML)
"""
import argparse
from pathlib import Path


def _causal_beats(args):
    import numpy as np
    from mq.eval.util import load_online_mbt_model
    from mq.post_processing.bp_postproc import pm2s_refined
    from mq.post_processing.bt_postproc import beat_prob_to_note_matrix
    from mq.util.midi import midi_to_note_seq
    from mq.util.online_mbt_infer import online_predict_beats

    model = load_online_mbt_model(args.config_name, args.checkpoint)
    notes = midi_to_note_seq(args.midi)
    beat_probs, downbeat_probs = online_predict_beats(model, notes, device=args.device)
    beat_probs = np.asarray([float(value) for value in beat_probs])
    downbeat_probs = np.asarray([float(value) for value in downbeat_probs])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.output_kind == 'probabilities':
        np.savez(output, beat=beat_probs, downbeat=downbeat_probs, onsets=notes[:, 1])
    else:
        score_notes = beat_prob_to_note_matrix(notes, beat_probs, downbeat_probs)
        pm2s_refined(score_notes).save(output)
    return output


def _score(args):
    if args.model == 'bptransformer':
        from mq.inference import run_seq2seq_inference
        args.model_state_dict_path = args.checkpoint
        args.midi_path = args.midi
        args.out_dir = str(Path(args.output).parent)
        generated = Path(run_seq2seq_inference(args))
        requested = Path(args.output)
        if generated != requested:
            generated.replace(requested)
        return requested

    args.output_kind = 'score'
    return _causal_beats(args)


def create_parser():
    parser = argparse.ArgumentParser(description='Run MusicQuill inference.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    causal = subparsers.add_parser('causal-beats', help='Run causal LSTM beat/downbeat prediction.')
    causal.add_argument('--midi', required=True)
    causal.add_argument('--checkpoint', required=True)
    causal.add_argument('--config-name', default='beat_ss_db')
    causal.add_argument('--device', default='cpu')
    causal.add_argument('--output', required=True, help='Output .npz probabilities or score MIDI.')
    causal.add_argument('--output-kind', choices=['probabilities', 'score'], default='probabilities')
    causal.set_defaults(handler=_causal_beats)

    score = subparsers.add_parser('score', help='Generate score MIDI from either released model.')
    score.add_argument('--model', choices=['lstm', 'bptransformer'], required=True)
    score.add_argument('--midi', required=True)
    score.add_argument('--checkpoint', required=True)
    score.add_argument('--config-name', required=True)
    score.add_argument('--device', default='cpu')
    score.add_argument('--output', required=True)
    score.add_argument('--start', type=int, default=0)
    score.add_argument('--length', type=int)
    score.set_defaults(handler=_score)
    return parser


def main():
    args = create_parser().parse_args()
    output = args.handler(args)
    print(output)


if __name__ == '__main__':
    main()
