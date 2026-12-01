"""
Author: Lynn Ye
Created on: 2026/12/1
Brief: Entry script for running evaluation for Online Inference (LSTM) and Offline Refinement (BPTransformer)

Evaluation mode:
- Beat F1: using mir_eval, implemented only for LSTM
- MUSTER/ScoreSimilarity: PM2S eval, implemented for both LSTM and BPTransformer (converts score MIDI to xml)
"""
import argparse
import pickle
from pathlib import Path
from types import SimpleNamespace


def _lstm(args):
    from mq.eval.eval_lstm import evaluate
    hints = (0, 4) if args.downbeat_hints == 'both' else (int(args.downbeat_hints),)
    for count in hints:
        result = evaluate(args.data_dir, args.checkpoint, count, args.device)
        label = 'Ours' if count == 0 else f'Ours ({count} db hints)'
        values = (*result['beat'], *result['downbeat'])
        print(label, ' '.join(f'{100 * value:.1f}' for value in values))


def _prepare_score_dataset(dataset, cache_path):
    import pandas as pd
    from mq.util.midi import midi_to_note_seq

    dataset = Path(dataset)
    metadata_path = dataset if dataset.is_file() else dataset / 'metadata.csv'
    if not metadata_path.is_file():
        raise FileNotFoundError(f'Cannot find split metadata: {metadata_path}')
    metadata = pd.read_csv(metadata_path)
    required = {'split', 'midi_path'}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f'{metadata_path} is missing columns: {sorted(missing)}')

    test_data = metadata[metadata['split'] == 'test']
    if 'source' in test_data.columns:
        test_data = test_data[test_data['source'] == 'nASAP']
    if test_data.empty:
        raise ValueError(f'No nASAP test performances found in {metadata_path}')

    noteseqs = []
    for raw_path in test_data['midi_path']:
        midi_path = Path(raw_path)
        if not midi_path.is_absolute():
            midi_path = metadata_path.parent / midi_path
        if not midi_path.is_file():
            raise FileNotFoundError(f'Missing test MIDI: {midi_path}')
        ground_truth = midi_path.parent / 'xml_score.musicxml'
        if not ground_truth.is_file():
            raise FileNotFoundError(f'Missing score ground truth: {ground_truth}')
        noteseqs.append((str(midi_path.resolve()), midi_to_note_seq(midi_path)))

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open('wb') as handle:
        pickle.dump(noteseqs, handle)
    return cache_path


def _score(args):
    from mq.eval.eval_scoregen import run_eval
    evaluation_dir = Path(args.output_dir) / args.name
    noteseq_path = _prepare_score_dataset(args.dataset, evaluation_dir / 'eval_noteseqs.pkl')
    run_eval(SimpleNamespace(
        mode=args.system,
        config_name=args.config_name,
        model_state_dict_path=args.checkpoint,
        noteseq_path=str(noteseq_path),
        out_dir=args.output_dir,
        out_name=args.name,
        device=args.device,
        shift_encoder_notes=args.shift_encoder_notes,
        lookhead_notes=args.lookahead_notes,
        context_len=args.context_len,
    ))


def create_parser():
    parser = argparse.ArgumentParser(description='Evaluate MusicQuill models and baselines.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    lstm = subparsers.add_parser('lstm-beats', help='Reproduce the paper beat/downbeat table rows.')
    lstm.add_argument('--data-dir', required=True)
    lstm.add_argument('--checkpoint', required=True)
    lstm.add_argument('--device', default='cpu')
    lstm.add_argument('--downbeat-hints', choices=['0', '4', 'both'], default='both')
    lstm.set_defaults(handler=_lstm)

    score = subparsers.add_parser('score', help='Run score-generation evaluation.')
    score.add_argument('--system', choices=['offline', 'online', 'naive', 'pm2s'], required=True)
    score.add_argument('--dataset', required=True,
                       help='Split metadata CSV, or a directory containing metadata.csv.')
    score.add_argument('--checkpoint', help='Model checkpoint (optional for PM2S automatic retrieval).')
    score.add_argument('--config-name', help='Override the released configuration for this system.')
    score.add_argument('--output-dir', default='output/eval')
    score.add_argument('--name', help='Output subdirectory name; defaults to the system name.')
    score.add_argument('--device', default='cpu')
    score.add_argument('--shift-encoder-notes', type=int, default=64)
    score.add_argument('--lookahead-notes', type=int, default=16)
    score.add_argument('--context-len', type=int, default=64)
    score.set_defaults(handler=_score)
    return parser


def main():
    args = create_parser().parse_args()
    if args.command == 'score':
        args.name = args.name or args.system
        if args.system == 'offline':
            args.config_name = args.config_name or 'dt_lm_cross_rope_larger_plus'
        elif args.system == 'online':
            args.config_name = args.config_name or 'beat_ss_db'
        if args.system in ('offline', 'online') and not args.checkpoint:
            raise SystemExit('--checkpoint is required for offline and online evaluation')
    args.handler(args)


if __name__ == '__main__':
    main()
