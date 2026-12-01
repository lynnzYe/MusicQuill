"""Recreate the ACPAS/MAPS split used by the published MidiBeatSS model."""
from pathlib import Path
from collections import defaultdict
import itertools

import pandas as pd
import pretty_midi


def _notes(path):
    midi = pretty_midi.PrettyMIDI(path)
    first = min(note.start for instrument in midi.instruments for note in instrument.notes)
    seen, notes = set(), []
    for instrument in midi.instruments:
        for note in instrument.notes:
            key = (note.pitch, round(note.start - first, 5))
            if key not in seen:
                seen.add(key)
                notes.append((note.pitch, note.start - first, note.end - first, note.velocity))
    return sorted(notes, key=lambda note: (note[1], note[0]))


def _duplicate_pairs(paths, threshold=100):
    pairs = []
    for left, right in itertools.combinations(paths, 2):
        a, b = _notes(left), _notes(right)
        if len(a) != len(b) or [n[0] for n in a] != [n[0] for n in b]:
            continue
        difference = sum(abs(x[i] - y[i]) for x, y in zip(a, b) for i in (1, 2, 3))
        if difference < threshold:
            pairs.append((left, right))
    return pairs


def _duplicates_to_remove(pairs):
    adjacency = defaultdict(set)
    for left, right in pairs:
        adjacency[left].add(right); adjacency[right].add(left)
    remaining = set(adjacency); removed = []
    while any(adjacency[path] & remaining for path in remaining):
        path = max(remaining, key=lambda item: len(adjacency[item] & remaining))
        removed.append(path); remaining.remove(path)
    return removed


def create_legacy_metadata(acpas_dir, asap_dir, aligned_maps_dir, cpm_dir, output_csv):
    """Build metadata while excluding every piece represented in Beyer's MAPS test set."""
    acpas_dir = Path(acpas_dir)
    metadata = pd.concat([
        pd.read_csv(acpas_dir / 'metadata_R.csv'),
        pd.read_csv(acpas_dir / 'metadata_S.csv'),
    ], ignore_index=True)

    roots = {'ASAP': str(asap_dir), 'A_MAPS': str(aligned_maps_dir), 'CPM': str(cpm_dir)}

    def resolve(path):
        return str(path).format(**roots)

    beyer_test_pieces = set()
    for _, row in metadata.iterrows():
        external = str(row['performance_MIDI_external'])
        if str(row['performance_id']).startswith('R') and row['source'] == 'MAPS':
            if external[:-4].split('_')[-1] == 'ENSTDkCl':
                beyer_test_pieces.add(row['piece_id'])

    rows = []
    for _, row in metadata.iterrows():
        performance_id = str(row['performance_id'])
        piece_id = row['piece_id']
        external = str(row['performance_MIDI_external'])
        is_test = (performance_id.startswith('R') and row['source'] == 'MAPS'
                   and external[:-4].split('_')[-1] == 'ENSTDkCl')
        if is_test:
            split = 'test'
        elif piece_id in beyer_test_pieces:
            continue
        elif piece_id % 10 == 0:
            split = 'valid'
        else:
            split = 'train'

        midi_path = resolve(row['performance_MIDI_external'])
        if row['source'] == 'ASAP':
            annot_path = resolve(row['performance_annotation_external'])
        else:
            annot_path = midi_path
        rows.append({'performance_id': performance_id, 'piece_id': piece_id,
                     'source': row['source'], 'split': split,
                     'midi_perfm': midi_path, 'annot_file': annot_path,
                     'performance_MIDI_external': row['performance_MIDI_external']})

    result = pd.DataFrame(rows)
    non_asap = result[result.source != 'ASAP']
    counts = non_asap.groupby('piece_id').performance_id.count()
    repeated = set(counts[counts > 1].index)
    remove = []
    for _, group in non_asap[non_asap.piece_id.isin(repeated)].groupby('piece_id'):
        remove.extend(_duplicates_to_remove(_duplicate_pairs(group.midi_perfm.tolist())))
    result = result[~result.midi_perfm.isin(remove)]
    test_ids = set(result.loc[result.split == 'test', 'piece_id'])
    assert test_ids.isdisjoint(set(result.loc[result.split == 'train', 'piece_id']))
    assert test_ids.isdisjoint(set(result.loc[result.split == 'valid', 'piece_id']))
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
