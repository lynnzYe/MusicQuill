# MusicQuill

MusicQuill contains the released training, inference, and evaluation code for two models:

- `MidiBeatSS`, a causal LSTM beat/downbeat tracker.
- `BeatPhaseTransformer`, an offline beat-phase model for score generation.

The repository-level scripts are the supported command-line interface. Run any command with `--help` for its complete argument list.

## Prepare data

Create the published split, then serialize the features consumed by training:

```bash
python data_prep.py split --model lstm ... --output metadata.csv
python data_prep.py generate --model lstm --metadata metadata.csv --output-dir prepared
```

Use `--model bptransformer` for the transformer pipeline. The LSTM split reproduces the released ACPAS/MAPS setup, including exclusion of pieces represented in Beyer's test set. The transformer split uses the retained Beyer MIDI-to-score split.

## Train

```bash
python train.py \
  --config_name beat_ss_db \
  --data_dir prepared/onlinembt \
  --train_dir runs/beat_ss_db \
  --no-use_wandb
```

For the released transformer, use its configuration name and the generated `multbp` feature directory.

## Inference

Predict causal beat/downbeat probabilities with the LSTM:

```bash
python inference.py causal-beats \
  --midi performance.mid \
  --checkpoint model.ckpt \
  --output beats.npz
```

Generate score MIDI with either model:

```bash
python inference.py score --model lstm ... --output score.mid
python inference.py score --model bptransformer ... --output score.mid
```

Both score modes use the same retained post-processing path.

## Evaluate

Reproduce the LSTM beat/downbeat table rows, including the four-downbeat-hint condition:

```bash
python eval.py lstm-beats --data-dir prepared/onlinembt --checkpoint model.ckpt
```

Run score-generation evaluation for the offline transformer, online LSTM, naive MuseScore baseline, or precomputed PM2S output:

```bash
python eval.py score --system offline --dataset prepared/metadata.csv --checkpoint transformer.ckpt
python eval.py score --system online --dataset prepared/metadata.csv --checkpoint lstm.ckpt
python eval.py score --system naive --dataset prepared/metadata.csv
python eval.py score --system pm2s --dataset prepared/metadata.csv
```

The score evaluator creates its note-sequence cache automatically. The dataset must use the generated split metadata and retain nASAP's `xml_score.musicxml` beside each test MIDI. MuseScore 4 must be available on `PATH` (or through `MUSESCORE_PATH`) for MIDI-to-MusicXML conversion. PM2S downloads its released weights when no checkpoint is supplied.

Local paths may optionally be placed in `mq/.env`; none of the public scripts require paths embedded in source code.
