"""
Author: Lynn Ye
Created on: 2026/3/11
Brief: 
"""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi as pm
from tqdm import tqdm

from mq.data_prep.lstm.beat_feature_extraction import asap_beat_extractor, beat_bp_extractor, onlinembt_extractor
from mq.data_prep.lstm.bp_feature_extraction import multilevel_bp_extractor, quantized_bp_extractor, \
    multbp_acpas_extractor, quantized_acpas_extractor
from mq.data_prep.lstm.bp_plus_feature_extraction import multbp_acpas_extractor_plus
from mq.util.logger import cllog

feature_extractor_map = {
    'multilevelbp': multilevel_bp_extractor,
    'multbp': multbp_acpas_extractor,
    'multbp_plus': multbp_acpas_extractor_plus,
    'quanbp': quantized_acpas_extractor,
    'quantizedbp': quantized_bp_extractor,
    'bpbeat': beat_bp_extractor,
    'onlinembt': onlinembt_extractor,
    'asap': asap_beat_extractor
}


class FeaturePreparation:
    def __init__(self, metacsv, feature_key, save_dir, workers=1, include_path=False, keep_one_per_piece=False):
        """
        :param metacsv: should already contain train val test split information
        """
        self.metadata = pd.read_csv(metacsv)
        self.save_dir = Path(save_dir + '/' + feature_key)
        self.save_dir.mkdir(exist_ok=True, parents=True)
        self.feature = feature_key
        self.workers = workers
        self.include_path = include_path
        self.keep_one_per_piece = keep_one_per_piece  # Keep only one performance for each piece id.
        # Used only in RTF factor comparison, Do not use this for training!
        if keep_one_per_piece:
            cllog.warn("Test RTF feature prep only!!")
        assert feature_key in feature_extractor_map.keys()

    def print_statistics(self):
        # Reference: PM2S github
        cllog.info('Printing dataset statistics')

        # =========== number of performances ===========
        cllog.debug('Get number of performances')

        n_perfms_train = len(self.metadata[self.metadata['split'] == 'train'])
        n_perfms_valid = len(self.metadata[self.metadata['split'] == 'validation'])
        n_perfms_test = len(self.metadata[self.metadata['split'] == 'test'])
        n_perfms = n_perfms_train + n_perfms_valid + n_perfms_test

        # ========== duration & number of notes ==========
        cllog.debug('Get duration & number of notes')

        flawed_rows_pid = []

        def cache_duration_n_notes(row):
            midi_data = pm.PrettyMIDI(row['midi_path'])
            if len(midi_data.instruments) == 0:
                cllog.error("Empty midi path", row['midi_path'])
                # flawed_rows_pid.append(row['pid'])
            duration = midi_data.get_end_time()
            n_notes = np.sum([len(midi_data.instruments[i].notes) for i in range(len(midi_data.instruments))])

            cache_file = Path(self.save_dir, 'temp', row['piece_title'] + row['performer'] + '.pkl')
            pickle.dump((duration, n_notes), open(str(cache_file), 'wb'))

        Path(self.save_dir, 'temp').mkdir(parents=True, exist_ok=True)
        rows = [row for _, row in self.metadata.iterrows()]
        for rw in tqdm(rows):
            cache_duration_n_notes(rw)
        # pool = Pool(processes=self.workers)
        # pool.map(cache_duration_n_notes, rows)

        duration_train, duration_valid, duration_test = 0, 0, 0
        n_notes_train, n_notes_valid, n_notes_test = 0, 0, 0

        for _, row in tqdm(self.metadata.iterrows(), total=len(self.metadata)):
            cache_file = Path(self.save_dir, 'temp', row['piece_title'] + row['performer'] + '.pkl')
            duration, n_notes = pickle.load(open(str(cache_file), 'rb'))

            if row['split'] == 'train':
                duration_train += duration
                n_notes_train += n_notes
            elif row['split'] == 'validation':
                duration_valid += duration
                n_notes_valid += n_notes
            elif row['split'] == 'test':
                duration_test += duration
                n_notes_test += n_notes

        shutil.rmtree(str(Path(self.save_dir, 'temp')))

        # if len(flawed_rows_pid) > 0:
        #     self.metadata = self.metadata[~self.metadata['pid'].isin(flawed_rows_pid)]

        duration_all = duration_train + duration_valid + duration_test
        n_notes_all = n_notes_train + n_notes_valid + n_notes_test

        # ======== print dataset statistics ==========
        print('\n\t=================== Dataset Statistics ====================')
        print('\t\t\t\t\tTrain\t\tValid\t\tTest\t\tAll')
        print('\tn_perfms:\t\t{}\t\t{}\t\t\t{}\t\t\t{}'.format(n_perfms_train, n_perfms_valid, n_perfms_test, n_perfms))
        print('\tduration (h):\t{:.1f}\t\t{:.1f}\t\t{:.1f}\t\t{:.1f}'.format(duration_train / 3600,
                                                                             duration_valid / 3600,
                                                                             duration_test / 3600, duration_all / 3600))
        print('\tn_notes (k):\t{:.1f}\t\t{:.1f}\t\t{:.1f}\t\t{:.1f}\n'.format(n_notes_train / 1000,
                                                                              n_notes_valid / 1000, n_notes_test / 1000,
                                                                              n_notes_all / 1000))

    def prepare_features(self):
        cllog.info("prepare features")

        def prepare_one_midi(row_data):
            # Row data corresponds to one MIDI performance + annotation
            tmp_data = []
            feat, label = feature_extractor_map[self.feature](row_data)
            if feat is None:
                return None
            if isinstance(feat, np.ndarray):
                tmp_data.append((feat, label))
            elif isinstance(feat, list):
                result = list(map(lambda x: (x[0], x[1]), zip(feat, label)))
                tmp_data.extend(result)
            else:
                raise Exception("Unknown data type")
            if self.include_path:
                label['path'] = row_data['midi_perfm'] if 'midi_perfm' in row_data.keys() else 'midi_path'
            return tmp_data

        def prepare_split(split):
            meta = self.metadata[self.metadata['split'] == split]
            data = []
            piece_ids = set()
            for _, row in tqdm(meta.iterrows(), total=len(meta)):
                if self.keep_one_per_piece and row['piece_id'] in piece_ids:
                    continue
                piece_ids.add(row['piece_id'])
                fdata = prepare_one_midi(row)
                if fdata is None:
                    continue
                assert isinstance(fdata, list)
                data.extend(fdata)

            pickle.dump(data, open(f'{self.save_dir}/{split}.pkl', 'wb'))

        if 'validation' in self.metadata['split'].values:
            prepare_split('validation')
        else:
            assert 'valid' in self.metadata['split']
            prepare_split('valid')
        prepare_split('train')
        prepare_split('test')

        cllog.info("\x1B[34m[Info]\033[0m saved all feature")


def main():
    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-data/metadata.csv',
    #     feature_key='multilevelbp',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-data'
    # )
    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-data/metadata.csv',
    #     feature_key='bpbeat',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-data'
    # )
    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/asap-based/metadata.csv',
    #     feature_key='asap',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/asap-based'
    # )
    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-acpas/metadata.csv',
    #     feature_key='multbp',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-acpas'
    # )

    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-acpas/metadata.csv',
    #     feature_key='quanbp',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-acpas'
    # )

    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-pm2s/metadata.csv',
    #     feature_key='multbp',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-pm2s'
    # )

    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-pm2s-asap-only/metadata.csv',
    #     feature_key='multbp',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-pm2s-asap-only'
    # )

    # prep = FeaturePreparation(
    #     metacsv='/Users/kurono/Documents/code/mbt+/output/bp-pm2s-plus/metadata.csv',
    #     feature_key='multbp_plus',
    #     save_dir='/Users/kurono/Documents/code/mbt+/output/bp-pm2s-plus'
    # )

    prep = FeaturePreparation(
        # metacsv='/Users/kurono/Documents/code/mbt+/output/beat-acpas/metadata.csv',
        # metacsv='/Users/kurono/Desktop/CMU/15798/final/mbt/trdata/features/metadata.csv',
        metacsv='/Users/kurono/Documents/code/mbt+/output/beat-pm2s/metadata.csv',
        feature_key='onlinembt',
        # save_dir='/Users/kurono/Documents/code/mbt+/output/beat-acpas'
        # save_dir='/Users/kurono/Documents/code/mbt+/output/beat-og-data-debug',
        save_dir='/Users/kurono/Documents/code/mbt+/output/beat-pm2s-checkrtf',
        include_path=True,
        keep_one_per_piece=True,
    )

    # prep.print_statistics()
    prep.prepare_features()


if __name__ == "__main__":
    main()
