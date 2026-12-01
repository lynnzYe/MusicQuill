"""
Author: Lynn Ye
Created on: 2026/3/30
Brief: Older version of onnx export - does not consider kv cache, proof of concept
"""
import argparse
import json
import os

import torch
import torch.nn as nn

from mq.config import model_config, parse_config_field, OUT_DIR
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
            data_counter = torch.cumsum(is_data.long(), dim=-1)
            note_ids = (data_counter + 1) // 2
            full_pos = note_ids * is_data.long()
            if not is_encoder:
                eos_mask = (tokens == self.eos_id)
                max_notes = full_pos.max(dim=-1, keepdim=True)[0]
                full_pos = torch.where(eos_mask, max_notes + 1, full_pos)
            return full_pos
        return torch.arange(tokens.size(1), device=tokens.device).expand(tokens.size(0), -1)


class DecoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("pad_id", torch.tensor(model.tokenizer.token_offset_map['pad']))
        self.register_buffer("bos_id", torch.tensor(model.tokenizer.token_offset_map.get('bos', -1)))
        self.register_buffer("eos_id", torch.tensor(model.tokenizer.token_offset_map.get('eos', -1)))

    def forward(self, dec_input, enc_hidden, enc_sin, enc_cos, dec_mask=None, enc_mask=None):
        if dec_mask is not None:
            dec_mask = dec_mask.to(torch.bool)
        if enc_mask is not None:
            enc_mask = enc_mask.to(torch.bool)

        x_dec = self.model.embeddings(dec_input)

        # Current Decoder RoPE
        dec_pos_ids = self.get_pos_ids_onnx(dec_input, is_encoder=False)
        dec_sin, dec_cos = self.model.rope(dec_pos_ids)

        # Reconstruct tuple for internal blocks
        enc_sin_cos = (enc_sin, enc_cos)
        dec_sin_cos = (dec_sin, dec_cos)

        for block in self.model.decoder_blocks:
            x_dec = block(x_dec, enc_hidden, dec_sin_cos, enc_sin_cos,
                          self_mask=dec_mask, cross_mask=enc_mask)

        # Logits for the last token (for autoregressive loop in JS)
        logits = self.model.head(self.model.ln_f(x_dec[:, -1:, :]))
        return logits

    def get_pos_ids_onnx(self, tokens, is_encoder):
        is_data = (tokens != self.pad_id) & (tokens != self.bos_id) & (tokens != self.eos_id)
        if self.model.rope_strategy == 'note':
            data_counter = torch.cumsum(is_data.long(), dim=-1)
            note_ids = (data_counter + 1) // 2
            full_pos = note_ids * is_data.long()
            if not is_encoder:
                eos_mask = (tokens == self.eos_id)
                max_notes = full_pos.max(dim=-1, keepdim=True)[0]
                full_pos = torch.where(eos_mask, max_notes + 1, full_pos)
            return full_pos
        return torch.arange(tokens.size(1), device=tokens.device).expand(tokens.size(0), -1)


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


def export_decoder(model, save_dir):
    dec_model = DecoderWrapper(model)
    dec_model.eval()

    # Setup dummy data for a single step
    seq_len_dec = 5
    seq_len_enc = 128

    dummy_dec_input = torch.randint(0, model.tokenizer.vocab_size, (1, 5)).long()  # Partial sequence
    dummy_enc_hidden = torch.randn(1, 128, model.d_model)
    dummy_sin = torch.randn(1, 1, 128, model.d_model // model.n_heads)
    dummy_cos = torch.randn(1, 1, 128, model.d_model // model.n_heads)
    dummy_dec_mask = torch.ones((1, 1, seq_len_dec, seq_len_dec), dtype=torch.bool)
    dummy_enc_mask = torch.ones((1, 1, 1, seq_len_enc), dtype=torch.bool)

    torch.onnx.export(
        dec_model,
        (dummy_dec_input, dummy_enc_hidden, dummy_sin, dummy_cos, dummy_dec_mask, dummy_enc_mask),
        os.path.join(save_dir, 'decoder.onnx'),
        input_names=['dec_input', 'enc_hidden', 'enc_sin', 'enc_cos', 'dec_mask', 'enc_mask'],
        output_names=['logits'],
        dynamic_axes={
            'dec_input': {1: 'dec_seq'},
            'enc_hidden': {1: 'enc_seq'},
            'enc_sin': {2: 'enc_seq'},
            'enc_cos': {2: 'enc_seq'},
            # Explicitly mark mask dimensions as dynamic
            'dec_mask': {2: 'dec_seq', 3: 'dec_seq'},
            'enc_mask': {3: 'enc_seq'}
        },
        opset_version=18,
        external_data=False,
    )
    print("Decoder exported.")


def export_model(args):
    model_key = parse_config_field(config_name=args.config_name, field='model', strict=True)
    model_constr = MODEL_CLS_MAP[model_key]
    filtered_config = parse_config_param(config_dict=model_config[args.config_name],
                                         constr=model_constr)
    model = model_constr(**filtered_config)
    model.load_state_dict(get_state_dict(args))
    model.eval()
    export_encoder(model, args.save_dir)
    export_decoder(model, args.save_dir)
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
    args.model_state_dict_path = '/Users/kurono/Documents/code/mbt+/output/debug/dt_lm_medium_vanilla/last_1500.ckpt'
    args.config_name = 'dt_lm_medium_vanilla'
    args.save_dir = os.path.join(OUT_DIR, 'onnx')

    export_model(args)


def main():
    print("Hello, world!")


if __name__ == "__main__":
    # main()
    debug_main()
