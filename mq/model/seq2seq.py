"""
Author: Lynn Ye
Created on: 2026/3/26
Brief: BeatPhaseTransformer (BPTransformer) implementation, with RoPE, Swish, Pre-layer-norm etc.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from mq.data.multbp_tokenizer import MultBPTokenizer
from mq.util.logger import cllog


class BeatPhaseTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, enc_layers=None, dec_layers=None, d_ff=340, dropout=0.1,
                 rope_strategy='token', tokenizer_config_name='abs_token', rope_at_cross_attn=False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.rope_strategy = rope_strategy

        self.tokenizer = MultBPTokenizer(tokenizer_config_name)
        self.embeddings = nn.Embedding(self.tokenizer.vocab_size, self.d_model)
        self.rope = RoPEHelper(self.d_model // n_heads)
        self.rope_at_cross_attn = rope_at_cross_attn

        enc_layers = n_layers if enc_layers is None else enc_layers
        dec_layers = n_layers if dec_layers is None else dec_layers

        self.encoder_blocks = nn.ModuleList(
            [EncoderBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(enc_layers)])
        self.decoder_blocks = nn.ModuleList(
            [DecoderBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout,
                          rope_at_cross_attn=rope_at_cross_attn) for _ in range(dec_layers)])

        self.ln_f = nn.RMSNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.tokenizer.vocab_size, bias=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith('w3.weight') or name.endswith('out_proj.weight'):
                p.data.mul_(1.0 / math.sqrt(2 * self.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Slightly smaller than default to prevent early-layer saturation
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_position_ids(self, tokens, strategy, is_encoder: bool):
        """
        tokens: [Batch, Seq] input tensor of token IDs
        """
        device = tokens.device
        batch_size, seq_len = tokens.size()

        if strategy == 'token':
            return torch.arange(seq_len, device=device).expand(batch_size, -1)

        # 1. Identify which tokens are actual "Note Data" (not BOS, EOS, or PAD)
        # Adjust these names/values to match your actual tokenizer constants
        pad_id = self.tokenizer.token_offset_map['pad']
        bos_id = self.tokenizer.token_offset_map.get('bos', -1)
        eos_id = self.tokenizer.token_offset_map.get('eos', -1)

        # Boolean mask: True for Pitch/Time/Tactus/Tatum, False for Special tokens
        is_data = (tokens != pad_id) & (tokens != bos_id) & (tokens != eos_id)

        if strategy == 'note':
            # 2. Use a cumulative sum to count pairs
            # Each data token gets a number: [1, 2, 3, 4, 5, 6...]
            # We use 'long' to ensure we can use it as indices later
            data_counter = torch.cumsum(is_data, dim=-1)
            assert torch.all(data_counter[:, -1] % 2 == 0), 'note token should be exactly 2 per note'

            # 3. Convert token-count to note-count: (count + 1) // 2
            # This turns [1, 2, 3, 4] into [1, 1, 2, 2]
            # We add 1 to ensure the first note starts at 1, leaving 0 for BOS.
            note_ids = (data_counter + 1) // 2

            # 4. Zero out the positions for non-data tokens initially
            full_pos = note_ids * is_data

            # 5. Handle BOS and EOS explicitly
            # BOS usually appears at index 0 of the decoder. It stays 0.
            # For EOS, we want it to be Note_N + 1
            if not is_encoder:
                eos_mask = (tokens == eos_id)
                # Find the max note ID in each row and add 1 for the EOS position
                max_notes = full_pos.max(dim=-1, keepdim=True)[0]
                full_pos = torch.where(eos_mask, max_notes + 1, full_pos)

            return full_pos.long()

        return torch.arange(seq_len, device=device).expand(batch_size, -1)

    def forward(self, enc_input, dec_input, enc_mask=None, dec_mask=None):
        x_enc = self.embeddings(enc_input)
        if __debug__:
            print('dec input:', enc_input.max().item())
            print('dec input:', dec_input.max().item())
            print("embedding size:", self.embeddings.num_embeddings)
        x_dec = self.embeddings(dec_input)

        # Strategy check from config
        strategy = self.rope_strategy
        enc_pos_ids = self.get_position_ids(enc_input, strategy, is_encoder=True)
        dec_pos_ids = self.get_position_ids(dec_input, strategy, is_encoder=False)

        enc_sin_cos = self.rope(enc_pos_ids)
        dec_sin_cos = self.rope(dec_pos_ids)

        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        for block in self.decoder_blocks:
            # Cross-attention uses enc_sin_cos to align Decoder Q with Encoder K
            x_dec, _ = block(x_dec, x_enc, dec_sin_cos, enc_sin_cos,
                             self_mask=dec_mask, cross_mask=enc_mask)

        return self.head(self.ln_f(x_dec))

    def enc_forward(self, enc_input, enc_mask=None): # debug only
        x_enc = self.embeddings(enc_input)
        if __debug__:
            print('dec input:', enc_input.max().item())
            print("embedding size:", self.embeddings.num_embeddings)
        # Strategy check from config
        strategy = self.rope_strategy
        enc_pos_ids = self.get_position_ids(enc_input, strategy, is_encoder=True)

        enc_sin_cos = self.rope(enc_pos_ids)

        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)
        return x_enc, enc_sin_cos

    def _forward_with_kv_cache(self, tokens, x_enc, enc_sin_cos, enc_mask, past_kvs, pos_offset=0):
        # Embed tokens
        x = self.embeddings(tokens)

        # Position IDs must account for history length
        # If strategy='token', it's just arange + pos_offset
        pos_ids = self.get_position_ids(tokens, self.rope_strategy, is_encoder=False) + pos_offset
        dec_sin_cos = self.rope(pos_ids)

        new_kvs = []
        for i, block in enumerate(self.decoder_blocks):
            x, kv = block(x, x_enc, dec_sin_cos, enc_sin_cos,
                          self_mask=None, cross_mask=enc_mask,
                          past_key_value=past_kvs[i])
            new_kvs.append(kv)

        logits = self.head(self.ln_f(x))
        return logits, new_kvs

    @staticmethod
    def _sample(logits, temperature, top_k, allowed_indices=None):
        if allowed_indices is not None:
            mask = torch.full_like(logits, float('-inf'))
            mask[:, :, allowed_indices] = 0
            logits = logits + mask

        if temperature == 0:
            return torch.argmax(logits, dim=-1)

        logits = logits / temperature
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, :, [-1]]] = float('-inf')

        probs = torch.softmax(logits, dim=-1).view(logits.size(0), -1)
        return torch.multinomial(probs + 1e-9, num_samples=1)

    @torch.no_grad()
    def decode(self, enc_input, note_count, enc_mask=None, temperature=0, top_k=30):
        """
        Decoding for the Beat Phase Transformer.
        - we only run note_count times for n input notes. produce beat labels of n * 2
        :param enc_input: encoder input token ids
        :param note_count: number of notes - hence number of inferences to run
        :param enc_mask: mask if applicable
        :param temperature: 0 for greedy decoding
        :param top_k: Optional integer to truncate the distribution to only the top K likely tokens.
        """
        self.eval()
        device = enc_input.device
        batch_size = enc_input.size(0)
        assert note_count <= enc_input.shape[-1] // 2 + 1, \
            'assuming 2 token per note, then note count should not exceed // 2'
        seq_len = note_count * 2
        # 1. Pre-compute Encoder states (One-time)
        x_enc = self.embeddings(enc_input)
        enc_pos_ids = self.get_position_ids(enc_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)

        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # 2. Initialize Decoder input with BOS token
        bos_id = self.tokenizer.token_offset_map.get('bos')
        eos_id = self.tokenizer.token_offset_map.get('eos')
        # Starting sequence: [BOS]
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)

        # 3. Autoregressive Loop
        for _ in tqdm(range(seq_len)):
            # We need to get position IDs for the current length of 'generated'
            dec_pos_ids = self.get_position_ids(generated, self.rope_strategy, is_encoder=False)
            dec_sin_cos = self.rope(dec_pos_ids)

            # Embed current sequence
            x_dec = self.embeddings(generated)

            # Pass through Decoder Blocks, SDPA with is_causal=True
            temp_dec = x_dec
            for block in self.decoder_blocks:
                temp_dec, _ = block(temp_dec, x_enc, dec_sin_cos, enc_sin_cos,
                                    self_mask=None, cross_mask=enc_mask)

            # Get logits for the LAST token only
            logits = self.head(self.ln_f(temp_dec[:, -1:, :]))  # [B, 1, Vocab]

            if temperature == 0:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1)
            else:
                # Scale logits by temperature
                logits = logits / temperature

                # Optional: Top-K filtering to prevent "long tail" nonsense
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')

                # Sample from the distribution
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]

            # Append to the sequence
            generated = torch.cat([generated, next_token], dim=1)

            # If all sequences in batch hit EOS, stop early
            if (generated == eos_id).any(dim=-1).all():
                break

        return generated

    @torch.no_grad()
    def decode_tf(self, enc_input, note_count, gt_labels, enc_mask=None, ret_logits=False):
        """
        Simulate autoregressive decoding with teacher-forced labels
        - we only run note_count times for n input notes. produce beat labels of n * 2
        :param enc_input: encoder input token ids
        :param note_count: number of notes - hence number of inferences to run
        :param gt_labels: entire label from dataset (assume first is BOS
        :param enc_mask: mask if applicable
        :param ret_logits:
        """
        assert torch.all(gt_labels[..., 0] == self.tokenizer.token_offset_map['bos'])
        self.eval()
        device = enc_input.device
        batch_size = enc_input.size(0)
        assert note_count <= enc_input.shape[-1] // 2 + 1, \
            'assuming 2 token per note, then note count should not exceed // 2'
        seq_len = note_count * 2
        # 1. Pre-compute Encoder states (One-time)
        x_enc = self.embeddings(enc_input)
        enc_pos_ids = self.get_position_ids(enc_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)

        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # 2. Initialize Decoder input with BOS token
        bos_id = self.tokenizer.token_offset_map.get('bos')
        eos_id = self.tokenizer.token_offset_map.get('eos')
        # Starting sequence: [BOS]
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)

        # 3. Autoregressive Loop
        all_logits = []
        for i in tqdm(range(seq_len)):
            # We need to get position IDs for the current length of 'generated'
            dec_pos_ids = self.get_position_ids(generated, self.rope_strategy, is_encoder=False)
            dec_sin_cos = self.rope(dec_pos_ids)
            x_dec = self.embeddings(generated)

            # Pass through Decoder Blocks, SDPA with is_causal=True
            temp_dec = x_dec
            for block in self.decoder_blocks:
                temp_dec, _ = block(temp_dec, x_enc, dec_sin_cos, enc_sin_cos,
                                    self_mask=None, cross_mask=enc_mask)

            # Get logits for the LAST token only
            logits = self.head(self.ln_f(temp_dec[:, -1:, :]))  # [B, 1, Vocab]
            all_logits.append(logits)

            # --- TEACHER FORCING STEP ---
            # Instead of argmaxing logits, we take the NEXT token from ground truth
            next_gt_token = gt_labels[:, i + 1: i + 2]  # Shift by 1 to ignore bos token
            generated = torch.cat([generated, next_gt_token], dim=1)

            # If all sequences in batch hit EOS, stop early
            if (generated == eos_id).any(dim=-1).all():
                break
        full_logits = torch.cat(all_logits, dim=1)  # [B, Max_Steps, Vocab]
        preds = torch.argmax(full_logits, dim=-1)

        if ret_logits:
            return full_logits
        return preds

    @torch.no_grad()
    def decode_tf_kv(self, enc_input, note_count, gt_labels, enc_mask=None, ret_logits=False):
        """
        Teacher-forced decoding using the optimized tuple-based KV caching.
        """
        self.eval()
        device = enc_input.device
        batch_size = enc_input.size(0)
        seq_len = note_count * 2

        # 1. Encoder Pre-compute (Static for the whole loop)
        x_enc = self.embeddings(enc_input)
        enc_pos_ids = self.get_position_ids(enc_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)
        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # 2. Setup for KV Caching
        # Now stores [(self_kv, cross_kv), ...] for each layer
        past_key_values = [None] * len(self.decoder_blocks)
        all_logits = []

        for i in tqdm(range(seq_len)):
            current_token = gt_labels[:, i: i + 1]

            # Calculate Position IDs
            if self.rope_strategy == 'token':  # make sure RoPE incremental (processing at new step)
                pos_ids = torch.full((batch_size, 1), i, device=device, dtype=torch.long)
            else:
                # Slicing the GT labels to compute relative positions for 'note' strategy
                pos_ids = self.get_position_ids(gt_labels[:, :i + 1], self.rope_strategy, is_encoder=False)[:, -1:]

            dec_sin_cos = self.rope(pos_ids)
            x_dec = self.embeddings(current_token)

            new_kvs = []
            for j, block in enumerate(self.decoder_blocks):
                # The block now returns x and a tuple (self_kv, cross_kv)
                x_dec, layer_kv_tuple = block(
                    x_dec, x_enc, dec_sin_cos, enc_sin_cos,
                    self_mask=None,
                    cross_mask=enc_mask,
                    past_key_value=past_key_values[j]
                )
                new_kvs.append(layer_kv_tuple)

            past_key_values = new_kvs
            logits = self.head(self.ln_f(x_dec))
            all_logits.append(logits)

        full_logits = torch.cat(all_logits, dim=1)
        return full_logits if ret_logits else torch.argmax(full_logits, dim=-1)

    @torch.no_grad()
    def predict(self, encoder_input, prev_beat_tokens=None, pred_n_notes=0, temperature=0, top_k=30):
        self.eval()
        device = encoder_input.device
        batch_size = encoder_input.size(0)
        pad_id = self.tokenizer.token_offset_map.get('pad', -1)

        # --- PHASE 1: ENCODER PRE-COMPUTE ---
        enc_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(2)
        x_enc = self.embeddings(encoder_input)
        enc_pos_ids = self.get_position_ids(encoder_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)
        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # --- PHASE 2: INITIALIZE DECODER & CACHE ---
        bos_id = self.tokenizer.token_offset_map.get('bos')
        current_tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        if prev_beat_tokens is not None:
            current_tokens = torch.cat([current_tokens, prev_beat_tokens], dim=1)

        if 'tactus' in self.tokenizer.token_type_list:
            tactus_indices = torch.arange(*self.tokenizer.get_tactus_vocab_range(), device=device)
        else:
            assert 'tacmeter' in self.tokenizer.token_type_list, 'predict can only either be tactus+tatum or tacmeter+tactum'
            # Override tactus. Tacmeter is similar to tactus except it encodes more information
            tactus_indices = torch.arange(*self.tokenizer.get_tacmeter_vocab_range())

        tatum_indices = torch.arange(*self.tokenizer.get_tatum_vocab_range(), device=device)

        # Each layer cache is now (self_kv, cross_kv)
        past_key_values = [None] * len(self.decoder_blocks)

        # PREFILL
        # We pass the entire prefix (BOS + Context) to fill the cache
        logits, past_key_values = self._forward_with_kv_cache(
            current_tokens, x_enc, enc_sin_cos, enc_mask, past_key_values
        )

        # Sample the first new token (Tactus)
        next_token = self._sample(logits[:, -1:, :], temperature, top_k, allowed_indices=tactus_indices)
        new_tokens = [next_token]

        # --- PHASE 3: ITERATIVE GENERATION ---
        for _ in range((pred_n_notes * 2) - 1):
            is_tatum_step = (len(new_tokens) % 2 != 0)
            target_indices = tatum_indices if is_tatum_step else tactus_indices

            # Pass ONLY the single newest token. pos_offset is crucial for RoPE index.
            logits, past_key_values = self._forward_with_kv_cache(
                next_token, x_enc, enc_sin_cos, enc_mask, past_key_values,
                pos_offset=current_tokens.shape[1] + len(new_tokens) - 1
            )

            next_token = self._sample(logits, temperature, top_k, allowed_indices=target_indices)
            new_tokens.append(next_token)

        return torch.cat(new_tokens, dim=1)

    @torch.no_grad()
    def predict_tactum(self, encoder_input, prev_beat_tokens=None, pred_n_notes=0, temperature=0, top_k=30):
        """
        Produce one single beat token per timestep.
        """
        self.eval()
        device = encoder_input.device
        batch_size = encoder_input.size(0)
        pad_id = self.tokenizer.token_offset_map.get('pad', -1)

        # Encoder logic stays the same as self.predict(..
        enc_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(2)
        x_enc = self.embeddings(encoder_input)
        enc_pos_ids = self.get_position_ids(encoder_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)
        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # We now do one beat token per timestep
        bos_id = self.tokenizer.token_offset_map.get('bos')
        current_tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        if prev_beat_tokens is not None:
            current_tokens = torch.cat([current_tokens, prev_beat_tokens], dim=1)

        tactum_indices = torch.arange(*self.tokenizer.get_tactum_vocab_range(), device=device)

        past_key_values = [None] * len(self.decoder_blocks)

        # PREFILL
        logits, past_key_values = self._forward_with_kv_cache(
            current_tokens, x_enc, enc_sin_cos, enc_mask, past_key_values
        )

        # Sample the first new token (Tactum now)
        next_token = self._sample(logits[:, -1:, :], temperature, top_k, allowed_indices=tactum_indices)
        new_tokens = [next_token]

        # --- ITERATIVE GENERATION ---
        for _ in range(pred_n_notes - 1):
            # Pass ONLY the single newest token. pos_offset is crucial for RoPE index.
            logits, past_key_values = self._forward_with_kv_cache(
                next_token, x_enc, enc_sin_cos, enc_mask, past_key_values,
                pos_offset=current_tokens.shape[1] + len(new_tokens) - 1
            )

            next_token = self._sample(logits, temperature, top_k, allowed_indices=tactum_indices)
            new_tokens.append(next_token)

        return torch.cat(new_tokens, dim=1)

    @torch.no_grad()
    def predict_guided(self, encoder_input, guide_labels, prev_beat_tokens=None, pred_n_notes=0, temperature=0,
                       top_k=30):
        """
        Guided prediction with downbeat hints
        :param guide_labels: torch.LongTensor of shape (batch_size, enc_input_len // 2)
            -1 or 0 label for each note, whether it is on downbeat or not.
        """
        if 'tactum' in self.tokenizer.token_type_list:
            cllog.warn("tactum with guide signal not yet implemented")
            return None
        assert guide_labels is not None and guide_labels.shape[-1] == pred_n_notes
        self.eval()
        device = encoder_input.device
        batch_size = encoder_input.size(0)
        pad_id = self.tokenizer.token_offset_map.get('pad', -1)

        # --- PHASE 1: ENCODER PRE-COMPUTE ---
        enc_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(2)
        x_enc = self.embeddings(encoder_input)
        enc_pos_ids = self.get_position_ids(encoder_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)
        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # --- PHASE 2: INITIALIZE DECODER & CACHE ---
        bos_id = self.tokenizer.token_offset_map.get('bos')
        current_tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        if prev_beat_tokens is not None:
            current_tokens = torch.cat([current_tokens, prev_beat_tokens], dim=1)

        tactus_indices = torch.arange(*self.tokenizer.get_tactus_vocab_range(), device=device)
        tatum_indices = torch.arange(*self.tokenizer.get_tatum_vocab_range(), device=device)

        # Each layer cache is now (self_kv, cross_kv)
        past_key_values = [None] * len(self.decoder_blocks)

        # PREFILL
        # We pass the entire prefix (BOS + Context) to fill the cache
        logits, past_key_values = self._forward_with_kv_cache(
            current_tokens, x_enc, enc_sin_cos, enc_mask, past_key_values
        )

        raw_next_token = self._sample(logits[:, -1:, :], temperature, top_k, allowed_indices=tactus_indices)
        tactus_offset = self.tokenizer.token_offset_map['tactus']
        is_curr_downbeat = (guide_labels[:, 0] == 1).unsqueeze(1)  # Notice: 2 for PAD
        next_token = torch.where(is_curr_downbeat, tactus_offset, raw_next_token)
        new_tokens = [next_token]

        # --- PHASE 3: ITERATIVE GENERATION ---
        for i_token in range(1, pred_n_notes * 2):
            assert i_token == len(new_tokens)
            # 1. Forward pass with the token from the PREVIOUS step
            # (This token was either sampled or forced by guidance)
            logits, past_key_values = self._forward_with_kv_cache(
                next_token, x_enc, enc_sin_cos, enc_mask, past_key_values,
                pos_offset=current_tokens.shape[1] + i_token - 1
            )

            # 2. Decide the next token based on guidance vs. sampling
            curr_note = i_token // 2
            is_tactus = (i_token % 2 == 0)

            target_indices = tactus_indices if is_tactus else tatum_indices
            sampled_token = self._sample(logits, temperature, top_k, allowed_indices=target_indices)
            offset_key = 'tactus' if is_tactus else 'tatum'
            forced_val = self.tokenizer.token_offset_map[offset_key]
            is_curr_downbeat = (guide_labels[:, curr_note] == 1).unsqueeze(1)
            next_token = torch.where(is_curr_downbeat, forced_val, sampled_token)
            # Debug teacher forcing
            # if i_token == 4:
            #     next_token = torch.full((batch_size, 1), forced_val).long()
            # if i_token == 5:
            #     next_token = torch.full((batch_size, 1), forced_val + 12).long()

            new_tokens.append(next_token)

        return torch.cat(new_tokens, dim=1)

    @torch.no_grad()
    def predict_meter_guided(self, encoder_input, initial_meter, prev_beat_tokens=None, pred_n_notes=0, temperature=0,
                             top_k=30):
        """
        Guided prediction with downbeat hints
        :param guide_labels: torch.LongTensor of shape (batch_size, enc_input_len // 2)
            -1 or 0 label for each note, whether it is on downbeat or not.
        """
        assert 'tacmeter' in self.tokenizer.token_type_list
        assert initial_meter is not None and initial_meter.shape[-1] == 1
        self.eval()
        device = encoder_input.device
        batch_size = encoder_input.size(0)
        pad_id = self.tokenizer.token_offset_map.get('pad', -1)

        # --- PHASE 1: ENCODER PRE-COMPUTE ---
        enc_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(2)
        x_enc = self.embeddings(encoder_input)
        enc_pos_ids = self.get_position_ids(encoder_input, self.rope_strategy, is_encoder=True)
        enc_sin_cos = self.rope(enc_pos_ids)
        for block in self.encoder_blocks:
            x_enc = block(x_enc, enc_sin_cos, mask=enc_mask)

        # --- PHASE 2: INITIALIZE DECODER & CACHE ---
        bos_id = self.tokenizer.token_offset_map.get('bos')
        current_tokens = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
        if prev_beat_tokens is not None:
            current_tokens = torch.cat([current_tokens, prev_beat_tokens], dim=1)

        tacmeter_indices = torch.arange(*self.tokenizer.get_tacmeter_vocab_range(), device=device)
        tatum_indices = torch.arange(*self.tokenizer.get_tatum_vocab_range(), device=device)

        # Each layer cache is now (self_kv, cross_kv)
        past_key_values = [None] * len(self.decoder_blocks)

        # PREFILL We pass the entire prefix (BOS + Context) to fill the cache
        logits, past_key_values = self._forward_with_kv_cache(
            current_tokens, x_enc, enc_sin_cos, enc_mask, past_key_values
        )

        # --- PHASE 3: GUIDED FIRST STEP ---
        raw_next_token = self._sample(logits[:, -1:, :], temperature, top_k, allowed_indices=tacmeter_indices)

        tm_offsets = torch.from_numpy(self.tokenizer.tacmeter_offsets).to(device)
        tacmeter_base = self.tokenizer.token_offset_map['tacmeter']

        is_first_step = (prev_beat_tokens is None) or (prev_beat_tokens.shape[1] == 0)
        # Calculate the guided version anyway
        raw_idx = raw_next_token - tacmeter_base
        pred_meter_idx = torch.bucketize(raw_idx, tm_offsets, right=True) - 1
        rel_tactus = raw_idx - tm_offsets[
            pred_meter_idx]  # Use the relative tactus predicted in the first step 0 most cases, can have pick-ups
        guided_token = tacmeter_base + tm_offsets[initial_meter] + rel_tactus

        # Use where to select
        next_token = torch.where(torch.tensor(is_first_step, device=device), guided_token, raw_next_token)

        new_tokens = [next_token]
        # --- PHASE 4: ITERATIVE GENERATION ---
        # We need (pred_n_notes * 2) tokens total. i=0 was the first tacmeter.
        # We loop for the remaining (pred_n_notes * 2 - 1) tokens.
        total_to_gen = pred_n_notes * 2

        for i in range(1, total_to_gen):
            # Forward pass using the token generated in the previous step
            logits, past_key_values = self._forward_with_kv_cache(
                next_token, x_enc, enc_sin_cos, enc_mask, past_key_values,
                pos_offset=current_tokens.shape[1] + i - 1  # crucial that i starts from 1, for RoPE calc.
            )
            is_tactus = (i % 2 == 0)  # and also here
            target_indices = tacmeter_indices if is_tactus else tatum_indices

            # Sample freely (the model should naturally follow the meter we established in step 0)
            next_token = self._sample(logits, temperature, top_k, allowed_indices=target_indices)
            new_tokens.append(next_token)

        return torch.cat(new_tokens, dim=1)


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model, d_ff):
        """

        :param d_model:
        :param d_ff: ~ 8/3 * d_model
        """
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        x12 = self.w12(x)
        x, gate = x12.chunk(2, dim=-1)
        return self.w3(F.silu(gate) * x)


class RoPEHelper(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim) + 1e-7)  # note strategy may run into nan
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids):
        # position_ids: [Batch, Seq]
        # inv_freq: [D/2] -> angles: [Batch, Seq, D/2]
        angles = position_ids.unsqueeze(-1).float() * self.inv_freq.view(1, 1, -1)

        # RoFormer expects [Batch, 1, Seq, Dim]
        # repeat_interleave ensures [theta, theta, phi, phi...]
        angles = torch.repeat_interleave(angles, 2, dim=-1)

        # We return a tuple to be consistent with CustomRoFormerSelfAttention
        return torch.sin(angles).unsqueeze(1), torch.cos(angles).unsqueeze(1)


class CustomRoFormerSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, is_cross_attention=False, is_decoder=False, rotary_value=False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_cross_attention = is_cross_attention
        self.is_decoder = is_decoder
        self.rotary_value = rotary_value
        self.dropout_p = dropout

        if not self.is_cross_attention:
            self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        else:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        batch_size, seq_len, _ = x.size()
        return x.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def apply_rope(x, sin, cos):
        # x: [B, H, S, D], sin/cos: [B, 1, S, D]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        x_rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)

        # Use slicing to support KV caching / different Q and K lengths
        s_len = x.size(2)
        return (x * cos[:, :, :s_len, :]) + (x_rotated * sin[:, :, :s_len, :])

    def forward(self, hidden_states, sinusoidal_pos=None, attention_mask=None,
                encoder_hidden_states=None, past_key_value=None):
        batch_size, seq_len, _ = hidden_states.size()

        if not self.is_cross_attention:
            # --- SELF-ATTENTION ---
            q, k, v = self.qkv_proj(hidden_states).chunk(3, dim=-1)
            q, k, v = map(self.split_heads, (q, k, v))

            if sinusoidal_pos is not None:
                q = self.apply_rope(q, *sinusoidal_pos)
                k = self.apply_rope(k, *sinusoidal_pos)
                if self.rotary_value:
                    v = self.apply_rope(v, *sinusoidal_pos)

            if self.is_decoder and past_key_value is not None:
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)

            present_key_value = (k, v) if self.is_decoder else None
            is_causal = self.is_decoder and past_key_value is None
        else:
            # --- CROSS-ATTENTION ---
            q = self.split_heads(self.q_proj(hidden_states))
            if past_key_value is not None:
                k, v = past_key_value
            else:
                k, v = self.kv_proj(encoder_hidden_states).chunk(2, dim=-1)
                k, v = map(self.split_heads, (k, v))
                if (sinusoidal_pos is not None and isinstance(sinusoidal_pos, tuple)
                        and isinstance(sinusoidal_pos[0], tuple)):
                    _, enc_pos = sinusoidal_pos
                    k = self.apply_rope(k, *enc_pos)
                    if self.rotary_value: v = self.apply_rope(v, *enc_pos)

            if sinusoidal_pos is not None:
                # Use dec_pos if tuple-of-tuples, else use sinusoidal_pos directly
                rope_q = sinusoidal_pos[0] if isinstance(sinusoidal_pos[0], tuple) else sinusoidal_pos
                q = self.apply_rope(q, *rope_q)

            present_key_value = (k, v)
            is_causal = False

        if attention_mask is not None and attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(torch.bool)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if is_causal else attention_mask,
            dropout_p=self.dropout_p if self.training else 0.0, is_causal=is_causal
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(out), present_key_value


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = CustomRoFormerSelfAttention(d_model, n_heads, dropout=dropout)
        self.ln2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff)

    def forward(self, x, sin_cos, mask=None):
        res = x
        x, _ = self.attn(self.ln1(x), sinusoidal_pos=sin_cos, attention_mask=mask)
        x = x + res
        x = x + self.mlp(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, rope_at_cross_attn=False):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.self_attn = CustomRoFormerSelfAttention(d_model, n_heads, dropout=dropout,
                                                     is_decoder=True)
        self.ln2 = nn.RMSNorm(d_model)
        self.cross_attn = CustomRoFormerSelfAttention(d_model, n_heads, dropout=dropout,
                                                      is_cross_attention=True)
        self.ln3 = nn.RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff)
        self.rope_at_cross_attn = rope_at_cross_attn

    def forward(self, x, enc_out, self_sin_cos, cross_sin_cos=None, self_mask=None, cross_mask=None,
                past_key_value=None):
        """
        :param x:
        :param enc_out:
        :param self_sin_cos: RoPE position vector
        :param cross_sin_cos: whether to apply RoPE at cross attn (you want this!)
        :param self_mask:
        :param cross_mask:
        :param past_key_value: for kv caching
        :return:
        """
        # 1. Causal Self-Attention (Keep RoPE here)
        past_self_kv, past_cross_kv = past_key_value if past_key_value is not None else (None, None)
        attn_out, present_self_kv = self.self_attn(self.ln1(x), sinusoidal_pos=self_sin_cos, attention_mask=self_mask,
                                                   past_key_value=past_self_kv
                                                   )
        x = x + attn_out

        # 2. Cross-Attention
        rope_input = (self_sin_cos, cross_sin_cos) if self.rope_at_cross_attn else None
        attn_output, present_cross_kv = self.cross_attn(
            self.ln2(x), encoder_hidden_states=enc_out,
            sinusoidal_pos=rope_input, attention_mask=cross_mask,
            past_key_value=past_cross_kv  # Reuses encoder projection
        )
        x = x + attn_output

        # 3. Feed-Forward
        x = x + self.mlp(self.ln3(x))
        return x, (present_self_kv, present_cross_kv)
