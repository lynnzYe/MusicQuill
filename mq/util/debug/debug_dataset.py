"""
Author: Lynn Ye
Created on: 2026/4/22
Brief: 
"""
import pickle
import numpy as np


def check_data():
    for split in ['train', 'valid', 'test']:
        mbtplus_prep = pickle.load(
            open(f'/Users/kurono/Documents/code/mbt+/output/beat-og-data-debug/onlinembt/{split}.pkl', 'rb'))
        mbtold_prep = pickle.load(open(f'/Users/kurono/Desktop/CMU/15798/final/mbt/trdata/features/{split}.pkl', 'rb'))
        mbtplus_prep = sorted(mbtplus_prep, key=lambda x: x[1]['path'])
        mbtold_prep = sorted(mbtold_prep, key=lambda x: x[1]['path'])
        assert len(mbtplus_prep) == len(mbtold_prep)

        plus_all_paths = [x[1]['path'] for x in mbtplus_prep]
        old_all_paths = [x[1]['path'] for x in mbtold_prep]

        for i in range(len(mbtplus_prep)):
            plus = mbtplus_prep[i]
            old = mbtold_prep[i]
            pluspath = plus[1]['path']
            oldpath = old[1]['path']
            assert pluspath == oldpath, 'paths should match after sorting'
            assert np.all(plus[0] == old[0]), 'feat should match exactly'
            assert np.all(plus[1]['beats'] == old[1]['beats']), 'beat label should match'
            assert np.all(plus[1]['downbeats'] == old[1]['downbeats']), 'dbt label should match'

            pass


def check_path_pairs():
    for split in ['train', 'valid', 'test']:
        mbtplus_prep = pickle.load(
            open(f'/Users/kurono/Documents/code/mbt+/output/beat-og-data-debug/onlinembt/{split}.pkl', 'rb'))
        mbtold_prep = pickle.load(open(f'/Users/kurono/Desktop/CMU/15798/final/mbt/trdata/features/{split}.pkl', 'rb'))

        # Convert to dictionaries for easy path-based lookup
        plus_dict = {x[1]['path']: x for x in mbtplus_prep}
        old_dict = {x[1]['path']: x for x in mbtold_prep}

        # Find the intersection of paths (the "mask")
        common_paths = set(plus_dict.keys()).intersection(set(old_dict.keys()))

        print(f"Split [{split}]: Plus count: {len(plus_dict)}, Old count: {len(old_dict)}, Common: {len(common_paths)}")

        for path in common_paths:
            plus = plus_dict[path]
            old = old_dict[path]

            # Features: plus[0] vs old[0]
            assert np.all(plus[0] == old[0]), f'Feat mismatch for {path}'

            # Labels: plus[1] vs old[1]
            assert np.all(plus[1]['beats'] == old[1]['beats']), f'Beat label mismatch for {path}'
            assert np.all(plus[1]['downbeats'] == old[1]['downbeats']), f'Dbt label mismatch for {path}'

        # Optional: warn if there's a significant mismatch in sizes
        if len(common_paths) == 0:
            print(f"Warning: No overlapping paths found in {split} split.")


def main():
    # check_data()
    check_path_pairs()


if __name__ == "__main__":
    main()
