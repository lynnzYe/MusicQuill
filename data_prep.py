"""
Author: Lynn Ye
Created on: 2026/12/1
Brief: Entry script for data preparation
Mode: LSTM (beat tracking) or Transformer (beat phase tracking)
"""
import argparse
from pathlib import Path


def _split_lstm(args):
    from mq.data_prep.lstm.legacy_split import create_legacy_metadata
    return create_legacy_metadata(args.acpas_dir, args.asap_dir, args.aligned_maps_dir,
                                  args.cpm_dir, args.output)


def _split_bptransformer(args):
    from mq.data_prep.acpas.create_midi2score_split import SplitMIDI2ScoreDATA
    from mq.data_prep.nasap.split_nasap import annot_json_to_path_dict

    paths = annot_json_to_path_dict(args.annotation_dir, args.nasap_dir,
                                    args.score_align_threshold, args.performance_align_threshold)
    splitter = SplitMIDI2ScoreDATA(args.acpas_dir, args.nasap_metadata,
                                   use_acpas=not args.nasap_only)
    metadata = splitter.prepare_meta(paths)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output, index=False)
    return metadata


def _generate(args):
    from mq.data_prep.lstm.data_preparation import FeaturePreparation
    feature = 'onlinembt' if args.model == 'lstm' else 'multbp'
    preparation = FeaturePreparation(args.metadata, feature, args.output_dir,
                                     workers=args.workers, include_path=args.include_path)
    preparation.prepare_features()


def create_parser():
    parser = argparse.ArgumentParser(description='Prepare MusicQuill datasets.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    split = subparsers.add_parser('split', help='Create train/validation/test metadata.')
    split.add_argument('--model', choices=['lstm', 'bptransformer'], required=True)
    split.add_argument('--acpas-dir', required=True)
    split.add_argument('--output', required=True)
    split.add_argument('--asap-dir', help='LSTM: ASAP dataset root.')
    split.add_argument('--aligned-maps-dir', help='LSTM: aligned MAPS root.')
    split.add_argument('--cpm-dir', help='LSTM: CPM root.')
    split.add_argument('--nasap-dir', help='Transformer: nASAP root.')
    split.add_argument('--nasap-metadata', help='Transformer: nASAP metadata CSV.')
    split.add_argument('--annotation-dir', help='Transformer: generated phase annotation directory.')
    split.add_argument('--score-align-threshold', type=float, default=0.8)
    split.add_argument('--performance-align-threshold', type=float, default=0.8)
    split.add_argument('--nasap-only', action='store_true')

    generate = subparsers.add_parser('generate', help='Serialize features used by training.')
    generate.add_argument('--model', choices=['lstm', 'bptransformer'], required=True)
    generate.add_argument('--metadata', required=True)
    generate.add_argument('--output-dir', required=True)
    generate.add_argument('--workers', type=int, default=1)
    generate.add_argument('--include-path', action='store_true')
    return parser


def main():
    args = create_parser().parse_args()
    if args.command == 'generate':
        _generate(args)
        return
    if args.model == 'lstm':
        required = ('asap_dir', 'aligned_maps_dir', 'cpm_dir')
        handler = _split_lstm
    else:
        required = ('nasap_dir', 'nasap_metadata', 'annotation_dir')
        handler = _split_bptransformer
    missing = [name.replace('_', '-') for name in required if not getattr(args, name)]
    if missing:
        raise SystemExit('missing required arguments for this model: ' + ', '.join('--' + name for name in missing))
    handler(args)


if __name__ == '__main__':
    main()
