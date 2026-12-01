<div align="center">

# Music Quill: A Real-time Score Engraving System for Live MIDI Performances

### [Lynn Ye](https://openreview.net/profile?id=~Lynn_Ye1) · [Roger Dannenberg](https://openreview.net/profile?id=~Roger_Dannenberg1) · [Chris Donahue](https://openreview.net/profile?id=~Chris_Donahue1)

**NeurIPS Creative AI Track 2026**

[Paper](https://openreview.net/forum?id=O9ZOnF0ABH) · [Demo](https://gclef-cmu.org/musicquill/) · [Interactive Demo](https://lynnzye.github.io/MusicQuillWeb/) · [Model Weights](https://huggingface.co/Kuronos/MusicQuill)

</div>

![Music Quill system overview](assets/fig1.png)

## Overview

Music Quill turns live MIDI piano performances into readable music notation, a task known as Performance-MIDI-to-Score
(PM2S). The system combines two complementary models:

- **MidiBeatSS** performs causal beat tracking for instantaneous PM2S
- **BeatPhaseTransformer** provides faithful offline PM2S given more context.

Both paths share the same score post-processing pipeline. Check out the [video demo](https://gclef-cmu.org/musicquill/)
or the [web inferface](https://lynnzye.github.io/MusicQuillWeb/)!

## Model weights

| Model                | Use                                                | Checkpoint                                                                                   |
|----------------------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| MidiBeatSS           | Causal beat and downbeat tracking                  | [lstm.ckpt](https://huggingface.co/Kuronos/MusicQuill/blob/main/lstm.ckpt)                   |
| BeatPhaseTransformer | Offline beat-phase refinement and score generation | [bptransformer.ckpt](https://huggingface.co/Kuronos/MusicQuill/blob/main/bptransformer.ckpt) |

## Setup

```bash
git clone https://github.com/Kuronos/MusicQuill.git
cd MusicQuill

conda create -n musicquill python=3.11
conda activate musicquill
pip install -r requirements.txt
```

MuseScore 4 must be available on `PATH` for score evaluation. Alternatively, set `MUSESCORE_PATH` to its executable.

## Inference

### Causal beat prediction

Run MidiBeatSS and save beat/downbeat probabilities:

```bash
python inference.py causal-beats \
  --midi performance.mid \
  --checkpoint lstm.ckpt \
  --output beats.npz
```

### Score generation

Generate score MIDI with either released model:

```bash
python inference.py score \
  --model lstm \
  --config-name beat_ss_db \
  --midi performance.mid \
  --checkpoint lstm.ckpt \
  --output score.mid
```

```bash
python inference.py score \
  --model bptransformer \
  --config-name dt_lm_cross_rope_larger_plus \
  --midi performance.mid \
  --checkpoint bptransformer.ckpt \
  --output score.mid
```

## Data preparation and training

Create the published split, then serialize the features for training:

```bash
python data_prep.py split --model lstm ... --output metadata.csv
python data_prep.py generate \
  --model lstm \
  --metadata metadata.csv \
  --output-dir prepared
```

Train from a configuration in `model_config.yaml`:

```bash
python train.py \
  --config_name beat_ss_db \
  --data_dir prepared/onlinembt \
  --train_dir runs/beat_ss_db \
  --no-use_wandb
```

## Evaluation

Beat/downbeat tracking evaluation:
```bash
python eval.py lstm-beats \
  --data-dir prepared/onlinembt \
  --checkpoint lstm.ckpt
```

End-to-end PM2S evaluation:

```bash
python eval.py score \
  --system offline \
  --dataset prepared/metadata.csv \
  --checkpoint bptransformer.ckpt

python eval.py score \
  --system online \
  --dataset prepared/metadata.csv \
  --checkpoint lstm.ckpt

python eval.py score --system naive --dataset prepared/metadata.csv
python eval.py score --system pm2s --dataset prepared/metadata.csv
```

The score dataset must retain nASAP's `xml_score.musicxml` beside each test MIDI. PM2S downloads its released weights
when no checkpoint is supplied.

## Citation

```bibtex
@inproceedings{
ye2026music,
title={Music Quill: A Real-time Score Engraving System for Live {MIDI} Performances},
author={Lynn Ye and Roger Dannenberg and Chris Donahue},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Creative AI Track: Agency},
year={2026},
url={https://openreview.net/forum?id=O9ZOnF0ABH}
}
```