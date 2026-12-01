"""Cross-repository reproducibility checks. This temporary folder may be deleted before release."""
import argparse
import inspect
import os
import pickle
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)


def state_cpu(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def assert_same(reference, actual, path='root', atol=1e-6, rtol=1e-5):
    if isinstance(reference, torch.Tensor):
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol, msg=lambda message: f'{path}: {message}')
    elif isinstance(reference, dict):
        assert reference.keys() == actual.keys(), f'{path}: key mismatch'
        for key in reference: assert_same(reference[key], actual[key], f'{path}.{key}', atol, rtol)
    elif isinstance(reference, (tuple, list)):
        assert len(reference) == len(actual), f'{path}: length mismatch'
        for index, value in enumerate(reference): assert_same(value, actual[index], f'{path}[{index}]', atol, rtol)
    else:
        assert reference == actual, f'{path}: {reference!r} != {actual!r}'


def local_lstm(data_dir, steps, value):
    from mq.data.lstm_data import LSTMBeatDataset
    from mq.model.onlinembt import MidiBeatSS
    dataset = LSTMBeatDataset(data_dir, 'train', max_length=512)
    items = []
    for index in range(steps):
        seed(value + index); features, labels = dataset[index]
        items.append((features.clone(), tuple(item.clone() for item in labels)))
    config = yaml.safe_load(open(ROOT / 'model_config.yaml'))['beat_ss_db']
    allowed = inspect.signature(MidiBeatSS.__init__).parameters
    seed(value); model = MidiBeatSS(**{key: item for key, item in config.items() if key in allowed}).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.8, .8), eps=1e-4)
    losses = []
    for features, labels in items:
        optimizer.zero_grad(); features = features[None]; labels = tuple(item[None] for item in labels)
        beat, downbeat, _ = model(features, schedule_p=1.0); mask = (features[..., 0] != 88).float()
        loss = sum((torch.nn.functional.binary_cross_entropy_with_logits(output, target, reduction='none') * mask).sum() / mask.sum()
                   for output, target in ((beat, labels[0]), (downbeat, labels[1])))
        loss.backward(); optimizer.step(); losses.append(loss.detach().cpu())
    return {'items': items, 'losses': torch.stack(losses), 'trained_state': state_cpu(model)}


def local_transformer(data_dir, checkpoint, steps, value):
    from mq.data.seq2seq_data import DtMultBPTokenDataset
    from mq.model.seq2seq import BeatPhaseTransformer
    config = yaml.safe_load(open(ROOT / 'model_config.yaml'))['dt_lm_cross_rope_larger_plus']
    allowed = inspect.signature(BeatPhaseTransformer.__init__).parameters
    kwargs = {key: item for key, item in config.items() if key in allowed}
    dataset = DtMultBPTokenDataset(data_dir, 'train', config['tokenizer_config_name'])
    items = []
    for index in range(steps):
        seed(value + index); items.append(tuple(item.clone() for item in dataset[index]))
    model = BeatPhaseTransformer(**kwargs)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({key.removeprefix('model.'): item for key, item in saved['state_dict'].items()}, strict=True)
    model.eval(); enc, labels = items[0]; enc = enc[None]; dec = labels[None, :-1]
    mask = (enc != model.tokenizer.token_offset_map['pad'])[:, None, None, :]
    with torch.no_grad():
        encoded, positions = model.enc_forward(enc, mask); logits = model(enc, dec, enc_mask=mask)
        decoded = model.decode(enc, int((enc != 0).sum().item() // 2), enc_mask=mask, temperature=0)
    seed(value); trained = BeatPhaseTransformer(**kwargs).train()
    optimizer = torch.optim.AdamW(trained.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.05)
    losses = []
    for enc, labels in items:
        optimizer.zero_grad(); enc = enc[None]; labels = labels[None]; target = labels[:, 1:]; dec = labels[:, :-1]
        mask = (enc != trained.tokenizer.token_offset_map['pad'])[:, None, None, :]
        output = trained(enc, dec, enc_mask=mask)
        raw = torch.nn.functional.cross_entropy(output.reshape(-1, output.shape[-1]), target.reshape(-1), ignore_index=0, reduction='none')
        shifted = torch.cat([target[:, :2], target[:, :-2]], dim=1)
        weights = torch.ones_like(target, dtype=torch.float); weights[target != shifted] = 1.0
        loss = (raw * weights.reshape(-1)).sum() / ((target != 0).sum() + 1e-8)
        loss.backward(); optimizer.step(); losses.append(loss.detach().cpu())
    return {'items': items, 'encoded': encoded.cpu(), 'positions': tuple(item.cpu() for item in positions),
            'logits': logits.cpu(), 'decoded': decoded.cpu(), 'losses': torch.stack(losses),
            'trained_state': state_cpu(trained)}


def local_postprocess():
    from mq.post_processing.bp_postproc import pm2s_refined
    notes = np.asarray([[60 + i % 8, i * .12, .10, 80, (i // 6) % 4, (i % 6) * 4] for i in range(24)], dtype=float)
    midi = pm2s_refined(notes)
    return [[(message.type, tuple(sorted(message.dict().items()))) for message in track] for track in midi.tracks]


def reference(probe, mode, output, args):
    command = [args.python, str(probe), mode, '--output', str(output), '--seed', str(args.seed), '--steps', str(args.steps)]
    if mode == 'lstm': command += ['--legacy-root', args.legacy_root, '--data', args.lstm_data]
    if mode == 'transformer': command += ['--root', args.mbt_root, '--data', args.transformer_data, '--checkpoint', args.checkpoint]
    subprocess.run(command, check=True, cwd=args.mbt_root, env={**os.environ, 'PYTHONPYCACHEPREFIX': '/tmp/musicquill-repro-pycache'})
    with open(output, 'rb') as handle: return pickle.load(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mbt-root', default='/Users/kurono/Documents/code/mbt+')
    parser.add_argument('--legacy-root', default='/Users/kurono/Desktop/CMU/Fall2025/15798/final/mbt')
    parser.add_argument('--lstm-data', default='/Users/kurono/Desktop/CMU/Fall2025/15798/final/mbt/trdata/features')
    parser.add_argument('--transformer-data', default='/Users/kurono/Documents/code/mbt+/output/bp-acpas/multbp')
    parser.add_argument('--checkpoint', default='/Users/kurono/Documents/code/mbt+/output/debug/beyer_split/dt_lm_cross_rope_larger_plus/last.ckpt')
    parser.add_argument('--python', default='/Users/kurono/anaconda3/envs/music/bin/python')
    parser.add_argument('--seed', type=int, default=52); parser.add_argument('--steps', type=int, default=3)
    args = parser.parse_args(); probe = Path(args.mbt_root) / 'test_op/reference_probe.py'
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        lstm_ref = reference(probe, 'lstm', directory / 'lstm.pkl', args)
        assert_same(lstm_ref, local_lstm(args.lstm_data, args.steps, args.seed), 'lstm')
        print('PASS LSTM dataset and early training steps')
        transformer_ref = reference(probe, 'transformer', directory / 'transformer.pkl', args)
        assert_same(transformer_ref, local_transformer(args.transformer_data, args.checkpoint, args.steps, args.seed), 'transformer')
        print('PASS transformer dataset, training, encoder states, logits, and decoding')
        post_ref = reference(probe, 'postprocess', directory / 'post.pkl', args)
        assert_same(post_ref, local_postprocess(), 'postprocess', atol=0, rtol=0)
        print('PASS post-processing MIDI messages')


if __name__ == '__main__': main()
