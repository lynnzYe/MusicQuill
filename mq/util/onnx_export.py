"""
Author: Lynn Ye
Created on: 2026/3/30
Brief: Fully KV-cache integrated export.
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np
from mq.config import model_config, parse_config_field, OUT_DIR
from mq.eval.util import load_bp_model
from mq.util.logger import cllog
from mq.util.model import get_state_dict
from mq.model.seq2seq import BeatPhaseTransformer
from mq.util.mapper import MODEL_CLS_MAP, DATA_CLS_MAP
from mq.util.model import parse_config_param


class EncoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # Pre-register constants for ONNX tracing
        self.register_buffer("pad_id", torch.tensor(model.tokenizer.token_offset_map['pad']))
        self.register_buffer("bos_id", torch.tensor(model.tokenizer.token_offset_map.get('bos', -1)))
        self.register_buffer("eos_id", torch.tensor(model.tokenizer.token_offset_map.get('eos', -1)))

    def forward(self, enc_input, enc_mask=None):
        x_enc = self.model.embeddings(enc_input)

        # Use a version of get_position_ids that uses the buffers
        enc_pos_ids = self.get_pos_ids_onnx(enc_input, is_encoder=True)
        sin, cos = self.model.rope(enc_pos_ids)

        for block in self.model.encoder_blocks:
            x_enc = block(x_enc, (sin, cos), mask=enc_mask)

        return x_enc, sin, cos  # Unpack tuple for ONNX compatibility

    def get_pos_ids_onnx(self, tokens, is_encoder):
        # uses registered buffers
        is_data = (tokens != self.pad_id) & (tokens != self.bos_id) & (tokens != self.eos_id)
        if self.model.rope_strategy == 'note':
            raise NotImplementedError("Note not any improvement, ignore")
        return torch.arange(tokens.size(1), device=tokens.device).expand(tokens.size(0), -1)


class InitialDecoderWrapper(nn.Module):
    """Handles the first pass (BOS + Context). Explicitly passes None for KV caches."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.n_layers = len(model.decoder_blocks)

    def forward(self, dec_input, enc_hidden, enc_sin, enc_cos, enc_mask, position_offset):
        x_dec = self.model.embeddings(dec_input)

        # Pos IDs for initial pass (starting from 0)
        dec_pos_ids = torch.arange(dec_input.size(1), device=dec_input.device).unsqueeze(0) + position_offset
        dec_sin, dec_cos = self.model.rope(dec_pos_ids)

        new_caches = []
        for i in range(self.n_layers):
            # Explicitly pass None to initialize the caches in the blocks
            x_dec, (pres_self, pres_cross) = self.model.decoder_blocks[i](
                x_dec, enc_hidden, (dec_sin, dec_cos), (enc_sin, enc_cos),
                self_mask=None, cross_mask=enc_mask, past_key_value=None
            )
            new_caches.extend([pres_self[0], pres_self[1], pres_cross[0], pres_cross[1]])

        # Return only the last logit for the next step prediction
        logits = self.model.head(self.model.ln_f(x_dec[:, -1:, :]))
        return (logits, *new_caches)


class IterativeDecoderWrapper(nn.Module):
    """Handles single-token steps using the existing KV caches. (Your exact logic)"""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.n_layers = len(model.decoder_blocks)
        self.n_heads = model.n_heads
        self.head_dim = model.d_model // model.n_heads

        self.register_buffer("pad_id", torch.tensor(model.tokenizer.token_offset_map['pad']))
        self.register_buffer("bos_id", torch.tensor(model.tokenizer.token_offset_map.get('bos', -1)))
        self.register_buffer("eos_id", torch.tensor(model.tokenizer.token_offset_map.get('eos', -1)))

    def forward(self, dec_input, enc_hidden, enc_sin, enc_cos, dec_mask, enc_mask, position_offset, kv_caches):
        x_dec = self.model.embeddings(dec_input)

        steps = torch.arange(dec_input.size(1), device=dec_input.device)
        dec_pos_ids = steps.unsqueeze(0) + position_offset.view(-1, 1)
        dec_sin, dec_cos = self.model.rope(dec_pos_ids)

        new_caches = []
        for i in range(self.n_layers):
            base_idx = i * 4
            # Access the tuple elements normally
            layer_past = (
                (kv_caches[base_idx], kv_caches[base_idx + 1]),
                (kv_caches[base_idx + 2], kv_caches[base_idx + 3])
            )

            x_dec, (pres_self, pres_cross) = self.model.decoder_blocks[i](
                x_dec, enc_hidden, (dec_sin, dec_cos), (enc_sin, enc_cos),
                self_mask=dec_mask, cross_mask=enc_mask, past_key_value=layer_past
            )

            new_caches.extend([pres_self[0], pres_self[1], pres_cross[0], pres_cross[1]])

        logits = self.model.head(self.model.ln_f(x_dec[:, -1:, :]))
        return (logits, *new_caches)


def export_encoder(model, save_dir):
    enc_model = EncoderWrapper(model)
    enc_model.eval()

    # Dummy inputs: [Batch, Seq]
    dummy_input = torch.randint(0, model.tokenizer.vocab_size, (1, 128)).long()
    dummy_mask = torch.ones((1, 1, 1, 128), dtype=torch.bool)  # Mask: [Batch, 1, 1, Seq] for SDPA

    torch.onnx.export(
        enc_model,
        (dummy_input, dummy_mask),
        os.path.join(save_dir, 'encoder.onnx'),
        input_names=['enc_input', 'enc_mask'],
        output_names=['enc_hidden', 'enc_sin', 'enc_cos'],
        dynamic_axes={
            'enc_input': {1: 'enc_seq'},
            'enc_mask': {3: 'enc_seq'},
            'enc_hidden': {1: 'enc_seq'},
            'enc_sin': {2: 'enc_seq'},
            'enc_cos': {2: 'enc_seq'},
        },
        opset_version=18,
        external_data=False,
    )
    print("Encoder exported.")


def export_decoder_init(model, save_dir):
    init_model = InitialDecoderWrapper(model).eval()
    n_layers = len(model.decoder_blocks)
    d = model.d_model // model.n_heads

    # Use unique dummy lengths to avoid dimension confusion
    enc_seq = 42
    dec_seq = 5

    dummy_dec = torch.randint(0, model.tokenizer.vocab_size, (1, dec_seq)).long()
    dummy_enc_h = torch.randn(1, enc_seq, model.d_model)
    dummy_enc_s = torch.randn(1, 1, enc_seq, d)
    dummy_enc_c = torch.randn(1, 1, enc_seq, d)
    dummy_enc_m = torch.ones((1, 1, 1, enc_seq), dtype=torch.bool)
    dummy_offset = torch.ones((1, 1), dtype=torch.int64)

    out_names = ['logits']
    for i in range(n_layers):
        out_names.extend([f"new_sk_{i}", f"new_sv_{i}", f"new_ck_{i}", f"new_cv_{i}"])

    dyn_axes = {
        'dec_input': {1: 'dec_seq'},
        'enc_hidden': {1: 'enc_seq'},
        'enc_sin': {2: 'enc_seq'},
        'enc_cos': {2: 'enc_seq'},
        'enc_mask': {3: 'enc_seq'},
        'position_offset': {0: 'batch'}
    }

    torch.onnx.export(
        init_model,
        (dummy_dec, dummy_enc_h, dummy_enc_s, dummy_enc_c, dummy_enc_m, dummy_offset),
        os.path.join(save_dir, 'decoder_init.onnx'),
        input_names=['dec_input', 'enc_hidden', 'enc_sin', 'enc_cos', 'enc_mask', 'position_offset'],
        output_names=out_names,
        dynamic_axes=dyn_axes,
        opset_version=18,
        external_data=False
    )
    print("Initial Decoder exported.")


def export_decoder_iter(model, save_dir):
    iter_model = IterativeDecoderWrapper(model).eval()
    n_layers = len(model.decoder_blocks)
    h, d = model.n_heads, model.d_model // model.n_heads

    enc_seq = 42
    cache_seq = 10

    dummy_dec = torch.randint(0, model.tokenizer.vocab_size, (1, 1)).long()
    dummy_enc_h = torch.randn(1, enc_seq, model.d_model)
    dummy_enc_s = torch.randn(1, 1, enc_seq, d)
    dummy_enc_c = torch.randn(1, 1, enc_seq, d)
    dummy_dec_m = torch.ones((1, 1, 1, 1), dtype=torch.bool)
    dummy_enc_m = torch.ones((1, 1, 1, enc_seq), dtype=torch.bool)
    dummy_pos = torch.zeros((1, 1), dtype=torch.int64)

    kv_caches = []
    in_names = ['dec_input', 'enc_hidden', 'enc_sin', 'enc_cos', 'dec_mask', 'enc_mask', 'position_offset']
    dyn_axes = {
        'dec_input': {1: 'dec_seq'},
        'enc_hidden': {1: 'enc_seq'},
        'enc_sin': {2: 'enc_seq'},
        'enc_cos': {2: 'enc_seq'},
        'dec_mask': {2: 'dec_seq', 3: 'total_seq'},
        'enc_mask': {3: 'enc_seq'},
        'position_offset': {0: 'batch'}
    }

    for i in range(n_layers):
        kv_caches.extend([
            torch.randn(1, h, cache_seq, d),  # self_k
            torch.randn(1, h, cache_seq, d),  # self_v
            torch.randn(1, h, enc_seq, d),  # cross_k
            torch.randn(1, h, enc_seq, d)  # cross_v
        ])

        sk_name, sv_name = f"past_sk_{i}", f"past_sv_{i}"
        ck_name, cv_name = f"past_ck_{i}", f"past_cv_{i}"
        in_names.extend([sk_name, sv_name, ck_name, cv_name])

        dyn_axes[sk_name] = {0: 'batch', 2: 'cache_seq'}
        dyn_axes[sv_name] = {0: 'batch', 2: 'cache_seq'}
        dyn_axes[ck_name] = {0: 'batch', 2: 'enc_seq'}
        dyn_axes[cv_name] = {0: 'batch', 2: 'enc_seq'}

    out_names = ['logits'] + [n.replace('past', 'new') for n in in_names[7:]]

    torch.onnx.export(
        iter_model,
        (dummy_dec, dummy_enc_h, dummy_enc_s, dummy_enc_c, dummy_dec_m, dummy_enc_m, dummy_pos, tuple(kv_caches)),
        os.path.join(save_dir, 'decoder_iter.onnx'),
        input_names=in_names,
        output_names=out_names,
        dynamic_axes=dyn_axes,
        opset_version=18,
        external_data=False
    )
    print("Iterative Decoder exported.")


def export_model(args):
    model_key = parse_config_field(config_name=args.config_name, field='model', strict=True)
    model_constr = MODEL_CLS_MAP[model_key]
    filtered_config = parse_config_param(config_dict=model_config[args.config_name],
                                         constr=model_constr)
    model = model_constr(**filtered_config)
    model.load_state_dict(get_state_dict(args))
    model.eval()
    export_encoder(model, args.save_dir)

    export_decoder_init(model, args.save_dir)
    export_decoder_iter(model, args.save_dir)
    generate_test(model, args)


def generate_test(model: BeatPhaseTransformer, args):
    tokenizer = model.tokenizer
    n_notes = 128
    dataset_key = parse_config_field(config_name=args.config_name, field='dataset', strict=True)
    dataset_constr = DATA_CLS_MAP[dataset_key]
    filtered_config = parse_config_param(config_dict=model_config[args.config_name], constr=dataset_constr)
    data = dataset_constr(feature_folder=OUT_DIR + '/bp-acpas/multbp', split='validation', **filtered_config)
    enc_token, dec_token = data[0]
    enc_token = enc_token[..., :n_notes * 2]
    dec_token = dec_token[..., :n_notes * 2 + 1]  # First is BOS

    enc_tokens = torch.tensor(enc_token, device=args.device).unsqueeze(0)
    dec_token = torch.tensor(dec_token, device=args.device).unsqueeze(0)

    enc_mask = (enc_tokens != tokenizer.token_offset_map['pad'])
    model.eval()
    with torch.no_grad():
        logits = model.decode_tf(enc_tokens, note_count=n_notes, gt_labels=dec_token, enc_mask=enc_mask,
                                 ret_logits=True)
    sample_data = {
        'input_enc': enc_tokens.tolist(),
        'input_dec': dec_token.tolist(),
        'logits': logits.tolist()
    }
    json.dump(sample_data, open(os.path.join(args.save_dir, 'sample.json'), 'w'))


def check_onnx_gen(encoder_path, decoder_init_path, decoder_iter_path, sample_path, model):
    # cllog.info("When no KV cache, Matrix-Matrix Multiplication (GEMM). When KV cache, Vector-Matrix Multiplication (GEMV)")
    # cllog.info("Hardware can handle GEMM and GEMV differently")

    # ---- Load sample ----
    sample = json.load(open(sample_path, "r"))
    enc_tokens = np.array(sample["input_enc"], dtype=np.int64)
    dec_tokens = np.array(sample["input_dec"], dtype=np.int64)
    torch_logits = np.array(sample["logits"], dtype=np.float32)

    enc_sess = ort.InferenceSession(encoder_path)
    init_sess = ort.InferenceSession(decoder_init_path)
    iter_sess = ort.InferenceSession(decoder_iter_path)

    # ---- 1. Run Encoder ----
    enc_mask = (enc_tokens != model.tokenizer.token_offset_map['pad']).astype(np.bool_)
    enc_mask = enc_mask[:, None, None, :]
    enc_hidden, enc_sin, enc_cos = enc_sess.run(None, {"enc_input": enc_tokens, "enc_mask": enc_mask})

    # ---- 2. Initialize with Decoder Init (Step 0) ----
    print("Running initial decoder pass...")
    current_dec_input = dec_tokens[:, 0:1]  # Usually BOS

    init_outputs = init_sess.run(None, {
        "dec_input": current_dec_input,
        "enc_hidden": enc_hidden,
        "enc_sin": enc_sin,
        "enc_cos": enc_cos,
        "enc_mask": enc_mask,
        "position_offset": np.array([[0]], dtype=np.int64),
    })

    # Extract Step 0 logits and initial KV caches
    step_logits = init_outputs[0]
    kv_state = {}
    n_layers = len(model.decoder_blocks)
    for i in range(n_layers):
        base_idx = 1 + (i * 4)
        kv_state[f"past_sk_{i}"] = init_outputs[base_idx]
        kv_state[f"past_sv_{i}"] = init_outputs[base_idx + 1]
        kv_state[f"past_ck_{i}"] = init_outputs[base_idx + 2]
        kv_state[f"past_cv_{i}"] = init_outputs[base_idx + 3]

    # Verify Step 0
    flat_step_logits_0 = step_logits.flatten()
    flat_target_logits_0 = torch_logits[:, 0:1, :].flatten()

    diff_max_0 = np.abs(flat_step_logits_0 - flat_target_logits_0).max()
    diff_l2_0 = np.linalg.norm(flat_step_logits_0 - flat_target_logits_0)
    print(f"Step 0 (Init) | Max diff: {diff_max_0:.8f} | L2 Norm: {diff_l2_0:.8f}")

    # ---- 3. Run Autoregressive steps with Decoder Iter ----
    # total_steps = dec_tokens.shape[1]  # Check the entire generation sequence
    total_steps = torch_logits.shape[1]  # dec token first is BOS
    iter_input_names = [inp.name for inp in iter_sess.get_inputs()]

    total_l2 = diff_l2_0
    max_diff_overall = diff_max_0

    for step in range(1, total_steps):
        # Current token to process
        current_dec_input = dec_tokens[:, step: step + 1]

        # Self-attention mask for the current token relative to the past
        current_dec_mask = np.ones((1, 1, 1, step + 1), dtype=bool)

        ort_inputs = {
            "dec_input": current_dec_input,
            "enc_hidden": enc_hidden,
            "enc_sin": enc_sin,
            "enc_cos": enc_cos,
            "dec_mask": current_dec_mask,
            "enc_mask": enc_mask,
            "position_offset": np.array([[step]], dtype=np.int64),
        }

        # 2. Map KV caches to required names (Handling the _orig suffix)
        for i in range(n_layers):
            for cache_type in ['sk', 'sv', 'ck', 'cv']:
                past_key = f"past_{cache_type}_{i}"
                new_key = f"new_{cache_type}_{i}"

                if past_key in iter_input_names:
                    ort_inputs[past_key] = kv_state[past_key]
                elif f"{new_key}_orig" in iter_input_names:
                    ort_inputs[f"{new_key}_orig"] = kv_state[past_key]
                elif new_key in iter_input_names:
                    ort_inputs[new_key] = kv_state[past_key]

        # 3. Run Session
        iter_outputs = iter_sess.run(None, ort_inputs)

        # 4. Extract Logits and Update KV State
        step_logits = iter_outputs[0]
        for i in range(n_layers):
            base_idx = 1 + (i * 4)
            kv_state[f"past_sk_{i}"] = iter_outputs[base_idx]
            kv_state[f"past_sv_{i}"] = iter_outputs[base_idx + 1]
            kv_state[f"past_ck_{i}"] = iter_outputs[base_idx + 2]
            kv_state[f"past_cv_{i}"] = iter_outputs[base_idx + 3]

        # 5. Compare with Ground Truth using both Max Diff and L2 Norm
        flat_step_logits = step_logits.flatten()
        flat_target_logits = torch_logits[0, step: step + 1, :].flatten()

        diff_max = np.abs(flat_step_logits - flat_target_logits).max()
        diff_l2 = np.linalg.norm(flat_step_logits - flat_target_logits)

        total_l2 += diff_l2
        max_diff_overall = max(max_diff_overall, diff_max)

        print(f"Step {step:03d} (Iter) | Max diff: {diff_max:.8f} | L2 Norm: {diff_l2:.8f}")

        # Relaxed early exit to allow checking long sequences with mild accumulation drift
        if diff_max > 1e-2:
            print(f"Warning: Noticeable mismatch at step {step}!")
            # Removed the `break` so we can inspect the full run

    print("\n" + "=" * 35)
    print("        FINAL EVALUATION SUMMARY")
    print("=" * 35)
    print(f"Checked total sequence length : {total_steps} steps")
    print(f"Absolute Maximum Difference   : {max_diff_overall:.8f}")
    print(f"Total L2 Norm                 : {total_l2:.8f}")
    print(f"Average L2 Norm per step      : {total_l2 / total_steps:.8f}")
    print("=" * 35)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_name', type=str)
    parser.add_argument('--model_state_dict_path', type=str)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--save_dir', type=str, default='.')
    args = parser.parse_args()
    return args


def debug_main():
    args = parse_args()
    args.model_state_dict_path = '/Users/kurono/Documents/code/mbt+/output/debug/dtlm_largerplus_fixed/last.ckpt'
    args.config_name = 'dt_lm_cross_rope_larger_plus'
    args.save_dir = os.path.join(OUT_DIR, 'onnx/dtlm_plus')

    export_model(args)


def main():
    args = parse_args()
    args.model_state_dict_path = '/Users/kurono/Documents/code/mbt+/output/debug/dtlm_largerplus_fixed/last.ckpt'
    args.config_name = 'dt_lm_cross_rope_larger_plus'
    args.save_dir = os.path.join(OUT_DIR, 'onnx/dtlm_plus')

    model = load_bp_model(args.config_name, args.model_state_dict_path)
    check_onnx_gen(args.save_dir + "/encoder.onnx",
                   args.save_dir + "/decoder_init.onnx", args.save_dir + "/decoder_iter.onnx",
                   args.save_dir + "/sample.json",
                   model)
    print("Hello, world!")


if __name__ == "__main__":
    main()
    # debug_main()
