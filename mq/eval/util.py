"""
Author: Lynn Ye
Created on: 2026/4/7
Brief: 
"""
import os
import pandas as pd
import torch
from muster import muster
from score_transformer import score_similarity
import warnings
import json
import numpy as np
import pickle
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
from tqdm import tqdm

from mq.config import OUT_DIR, parse_config_field, model_config
from mq.model.onlinembt import MidiBeatSS
from mq.model.seq2seq import BeatPhaseTransformer
from mq.util.model import parse_config_param, get_state_dict_p


def score_similarity_normalized(est, gt, full=False):
    if est is None or gt is None:
        return {
            "Clef": None,
            "KeySignature": None,
            "TimeSignature": None,
            "NoteDeletion": None,
            "NoteInsertion": None,
            "NoteSpelling": None,
            "NoteDuration": None,
            "StemDirection": None,
            "Beams": None,
            "Tie": None,
            "StaffAssignment": None,
            "Voice": None,
        }
    sim = score_similarity(est, gt, full=full)
    new_sim = {}
    for k, v in sim.items():
        if v is None:
            new_sim[k] = None
        elif k == "n_Note" or any(key in k for key in ["F1", "Rec", "Prec", "TP", "FP", "FN", "TN"]):
            new_sim[k] = v
        else:
            new_sim[k] = v / sim["n_Note"]
    return new_sim


def eval(gen_mxl_path, gt_mxl_path: str) -> dict[str, dict[str, float] | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = {
            "mxl <-> gt_mxl": score_similarity_normalized(gen_mxl_path, gt_mxl_path, full=True),
            "muster": muster(gen_mxl_path, gt_mxl_path),
        }
    return sim


def load_bp_model(config_name, ckpt_path):
    assert parse_config_field(config_name=config_name, field='model') == 'BeatPhaseTransformer'
    filtered_config = parse_config_param(model_config[config_name], BeatPhaseTransformer)
    model = BeatPhaseTransformer(**filtered_config)
    model.load_state_dict(get_state_dict_p(ckpt_path))
    model = model.to('cpu')
    model.eval()
    model = torch.compile(model)
    return model


def load_online_mbt_model(config_name, ckpt_path):
    assert parse_config_field(config_name=config_name, field='model') == 'MidiBeatSS'
    filtered_config = parse_config_param(model_config[config_name], MidiBeatSS)
    model = MidiBeatSS(**filtered_config)
    model.load_state_dict(get_state_dict_p(ckpt_path))
    model = model.to('cpu')
    model.eval()
    model = torch.compile(model)
    return model


def eval_wrapper(pair):
    return eval(*pair)


def process_chunk(chunk_pairs, chunk_idx, out_dir=OUT_DIR + "/eval/chunk_results", workers=3, maxtasks=3):
    """
    Process a chunk of path pairs and save intermediate scores to disk.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    scores = defaultdict(list)

    with Pool(processes=workers, maxtasksperchild=maxtasks) as pool:
        for d in tqdm(pool.imap_unordered(eval_wrapper, chunk_pairs), total=len(chunk_pairs),
                      desc=f"Chunk {chunk_idx}"):
            for key, val in d.items():
                if val is not None:
                    scores[key].append(val)

    # save chunk result
    with open(out_dir / f"scores_chunk_{chunk_idx}.pkl", "wb") as f:
        pickle.dump(scores, f)

    return True


def aggregate_chunks(num_chunks, out_dir="chunk_results"):
    """
    Load all chunk pickles and combine them into a single scores dictionary.
    """
    final_scores = defaultdict(list)
    out_dir = Path(out_dir)

    for idx in range(num_chunks):
        chunk_file = out_dir / f"scores_chunk_{idx}.pkl"
        if not chunk_file.exists():
            print(f"Warning: missing chunk {idx}")
            continue

        with open(chunk_file, "rb") as f:
            chunk_scores = pickle.load(f)
            for k, v in chunk_scores.items():
                final_scores[k].extend(v)

    return final_scores


def compute_aggregate_metrics(scores):
    score_aggregate = {}
    for k, v in scores.items():
        if not v:
            continue
        df = pd.DataFrame(v)
        # remove None values
        df = df.dropna(how="all")
        if any(x in k for x in ["TP", "FP", "FN", "TN"]):
            agg = df.sum()
        else:
            agg = df.mean()
        score_aggregate[k] = agg.to_dict()

    return score_aggregate


def get_annotations_from_annot_file(annot_file):
    """
    Get beat downbeat annotations from annotation file in ASAP dataset.
    """
    annot_data = pd.read_csv(str(Path(annot_file)), header=None, sep='\t')

    beats, downbeats, = [], []
    for i, row in annot_data.iterrows():
        a = row[2].split(',')
        # beats
        beats.append(row[0])
        # downbeats
        if a[0] == 'db':
            downbeats.append(row[0])

    # save as annotation dict
    annotations = {
        'beats': np.array(beats),
        'downbeats': np.array(downbeats),
    }
    return annotations


def eval_score(pred_mxl_dir, out_dir, chunk_size=15, workers=4, maxtasks=3, reset_cache=False):
    """
    Calculate muster score for given pred mxl files
    :param pred_mxl_dir: dir to all precomputed musicxml files
    :param out_dir:
    :param chunk_size: calculate muster in chunks/batches to save progress / avoid memory issues
    :param workers:
    :param maxtasks:
    :return:
    """
    assert 'paths.json' in os.listdir(pred_mxl_dir)
    path_dict = json.load(open(f'{pred_mxl_dir}/paths.json', 'r'))

    # assumes ASAP dir structure
    path_pairs = [(v['mxl'], k.rsplit('/', 1)[0] + '/xml_score.musicxml') for k, v in path_dict.items()]

    # split into chunks
    chunks = [path_pairs[i:i + chunk_size] for i in range(0, len(path_pairs), chunk_size)]
    print(f"Processing {len(path_pairs)} pairs in {len(chunks)} chunks...")

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    # process each chunk
    for idx, chunk in enumerate(chunks):
        chunk_file = out_dir / f"scores_chunk_{idx}.pkl"
        if chunk_file.exists() and not reset_cache:
            print(f"Skipping chunk {idx} (already processed)")
            continue

        print(f"Processing chunk {idx + 1}/{len(chunks)}...")
        process_chunk(chunk, idx, out_dir=out_dir, workers=workers, maxtasks=maxtasks)

    # aggregate all chunks
    scores = aggregate_chunks(len(chunks), out_dir=out_dir)

    # compute aggregate metrics
    score_aggregate = compute_aggregate_metrics(scores)
    scores["aggregate"] = score_aggregate
    pickle.dump(scores, open(os.path.join(out_dir, 'scores.pkl'), 'wb'))

    print("Aggregate counts:", {k: len([s for s in scores[k] if s is not None]) for k in scores if k != "aggregate"})

    keys = ["PitchER", "MissRate", "ExtraRate", "OnsetER", "OffsetER", "MeanER"]
    row = {k: score_aggregate["muster"][k] for k in keys}
    df = pd.DataFrame([row], index=["Ours"])
    print(df.round(2))

    keys = ["StaffAssignment", 'KeySignature', 'TimeSignature',
            'NoteDeletion', 'NoteInsertion', 'NoteDuration'
            # , "StemDirection", "NoteSpelling",
            # "GraceF1", "StaccatoF1", "TrillF1",
            ]
    df = pd.DataFrame(
        [score_aggregate["mxl <-> gt_mxl"]],
        index=["Ours"]
    )[keys] * 100

    print("\nTable 4:")
    print("SOTA Estaff 6.86 26.74  9.69   -     -     -")
    print(df.round(2))

    return scores


    # check_debug_eval()

