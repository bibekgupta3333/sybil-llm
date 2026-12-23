"""Recompute plot inputs from the local experiment workspace. No training or writes to data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


OUT = Path(__file__).resolve().parents[1] / 'data'
ATTACKS = ['GridSybil', 'DataReplay', 'DoSRandom', 'DoSDisruptive']


def save(frame, name):
    frame.to_csv(OUT / (name + '.csv'), index=False, float_format='%.15g')


def auc(neg, pos):
    return roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])


def matched(neg, pos, x, y):
    """Weight each supported stratum by its number of attack windows."""
    values, counts = [], []
    for k in np.unique(y):
        if np.any(x == k):
            values.append(auc(neg[x == k], pos[y == k]))
            counts.append(np.sum(y == k))
    return np.average(values, weights=counts)


class Study:
    def __init__(self, repo):
        self.repo = repo.resolve()
        self.paper = self.repo / 'baselinepaper/08-flairs'
        self.analysis = self.paper / 'analysis'
        self.cells = json.loads((self.paper.parent / 'slides-src/new-results/values_baselines.json').read_text())['cells']
        self.scores = self.repo / 'src/runs/evaluation/all/T32_benign'

    def lengths(self):
        cdf, points = [], []
        for seed in range(4):
            file = self.analysis / f'oneclass_rescore/T32/seed{seed}/scores.npz'
            with np.load(file) as data:
                split, count, start, score = (data[k] for k in ['split','n_messages','link_window_index','reconstruction'])
                first = start == 0
                if seed == 0:
                    identity = data['id']
                    for name, check in zip(['Benign']+ATTACKS, [(5.2,13.9),(8.4,20.4),(70.2,94.9),(88.8,99.7),(88.8,99.7)]):
                        key = 'test' if name == 'Benign' else 'test_'+name.lower()
                        n = count[split == key.encode()]
                        mask = np.load(self.repo/f'src/data/cache/all/T32_benign/{key}/mask.npy', mmap_mode='r')
                        np.testing.assert_array_equal(n, mask.sum(1))
                        assert n.min() == 1 and n.max() <= 32
                        assert tuple(round(100*np.mean(n<=k),1) for k in [1,3]) == check
                        for k in range(1,33):
                            cdf.append((name,k,len(n),int(np.sum(n==k)),int(np.sum(n<=k)),np.mean(n<=k)))
                else:
                    np.testing.assert_array_equal(identity, data['id'])
                b = split == b'test'
                for name in ATTACKS[1:]:
                    a = split == ('test_'+name.lower()).encode()
                    args = score[b], score[a]
                    strata = count*2+first
                    points.append((name,seed,auc(-count[b],-count[a]),auc(*args),
                                   matched(*args,count[b],count[a]),matched(*args,strata[b],strata[a])))
        save(pd.DataFrame(cdf,columns=['population','n','windows','at_n','through_n','ecdf']),'03_lengths')
        rows = pd.DataFrame(points,columns=['attack','seed','length_only','raw','matched','matched_start'])
        means = rows.groupby('attack',sort=False).mean().iloc[:,1:]
        assert np.array_equal(means.round(3).values,[[.952,.387,.509,.500],[.967,.967,.988,.992],[.967,.598,.716,.717]]),means
        save(rows,'03_conditional')
        return means

    def banks(self):
        df = pd.read_csv(self.analysis/'revision5/banks.csv')
        rows = []
        for attack in ATTACKS:
            table = df[df.attack == attack.lower()].set_index('name')
            diff = table.loc['mixed/clean minus mixed/mixed']
            for key in ('mean','seed1','seed2'):
                assert np.isclose(table.loc['mixed/clean',key]-table.loc['mixed/mixed',key],diff[key])
            rows.append([attack,*[table.loc[k,'mean'] for k in ('clean/clean','clean/mixed','mixed/clean','mixed/mixed')],
                         *diff[['mean','lo','hi','seed1','seed2']]])
        df = pd.DataFrame(rows,columns=['attack','clean_clean','clean_mixed','mixed_clean','mixed_mixed','gain','lo','hi','seed1_gain','seed2_gain'])
        print(df.round(4).to_string(index=False))
        results = pd.read_csv(self.analysis/'single_message/banks.csv')
        mixed = results[results.encoder == 'mixed']
        paired = mixed.pivot(index=['attack','seed'], columns='bank', values='matched')
        assert len(paired) == 8 and paired.notna().all().all()
        gains = (paired.clean - paired.mixed).groupby(level=0).mean()
        df['matched_gain'] = df.attack.str.lower().map(gains)
        assert df.matched_gain.notna().all()
        save(df,'04_banks')

    def operating(self, means):
        op = pd.read_csv(self.analysis/'revision4/operating/aggregate.csv')
        op = op[(op.attack == 'DoSRandom') & (op['T'] == 32)].set_index('score')
        masked = self.cells['mae_tabresnet_masked_recon|T32|DoSRandom']['per_seed']
        rows = []
        for label,k,value,seeds in [('Length','length',means.loc['DoSRandom','length_only'],0),
                                     ('ConvAE','oc_convae_reconstruction',means.loc['DoSRandom','raw'],4),
                                     ('TabResnet','mae_resnet_masked_recon',np.mean([v['value'] for v in masked]),4)]:
            rows.append([label,value,op.loc[k,'roc_10permil_recall'],seeds])
        tn = pd.read_csv(self.repo/'src/model/all_t32_benign/experiments/mix10_evaluation/windows.csv')
        for label,pool,rnd in [('Random TimesNet','clean',True),('Clean TimesNet','clean',False),('Mix10 TimesNet','dosrandom',False)]:
            group = tn[(tn.attack=='dosrandom') & (tn.training==pool) & (tn.random==rnd) & (tn.score=='knn_k5')]
            assert sorted(group.seed)==[0,1,2] and group.fpr_1.max()<=.01
            rows.append([label,group.auroc.mean(),group.recall_1.mean(),len(group)])
        df = pd.DataFrame(rows,columns=['detector','auroc','recall','seeds'])
        print(df.round(6).to_string(index=False))
        assert np.array_equal(df[['auroc','recall']].round(3).values,[[.967,0],[.967,.723],[.994,.889],[.993,.828],[.975,.338],[.233,.001]])
        save(df,'05_operating')

    def tracks(self):
        records = []
        def add(name,seed,neg,attack,ids,flags):
            index = pd.Index(flags['ids']).get_indexer(ids.astype(str))
            assert len(index)==len(flags['ids']) and np.all(index>=0) and len(np.unique(index))==len(index)
            ghost = flags['ghost'][index].astype(bool)
            np.testing.assert_array_equal(~ghost,flags['own_track'][index])
            records.append([name,seed,len(neg),int(ghost.sum()),int((~ghost).sum()),auc(neg,attack[ghost]),auc(neg,attack[~ghost])])
        mixed = np.load(self.analysis/'audit/ghost_flags_all_T32_benign_grid.npz')
        clean = np.load(self.analysis/'audit/ghost_flags_all_T32_benign.npz')
        folder = self.analysis/'other_rescore/scores'
        ids = np.load(folder/'supervised_t32_ids.npz')['grid_test']
        attacks = pd.Index(mixed['ids']).get_indexer(ids.astype(str))>=0
        assert sum(~attacks)==45448
        for seed in range(4):
            scores = np.load(folder/f'supervised_t32_seed{seed}.npz')['grid_test__prob']
            add('Supervised ConvAE',seed,scores[~attacks],scores[attacks],ids[attacks],mixed)
        for label,suffix in [('Clean TimesNet',''),('Random TimesNet','-random-init')]:
            for seed in range(3):
                folder = self.scores/f'model-t32b-seed{seed}{suffix}/scores'
                with np.load(folder/'test.npz') as neg, np.load(folder/'test_gridsybil.npz') as pos:
                    add(label,seed,neg['knn_k5'],pos['knn_k5'],pos['ids'],clean)
                    if seed==0 and not suffix:
                        add('Length',None,-neg['n_real_rows'].astype(float),-pos['n_real_rows'].astype(float),pos['ids'],clean)
        df = pd.DataFrame(records,columns=['detector','seed','benign_n','ghost_n','genuine_n','ghost','genuine'])
        avg = df.groupby('detector')[['ghost','genuine']].mean().round(3)
        print(avg)
        assert np.array_equal(avg.loc[['Supervised ConvAE','Clean TimesNet','Random TimesNet','Length']].values,[[.999,.644],[.964,.571],[.907,.575],[.561,.551]])
        save(df,'06_tracks')

    def prefixes(self):
        table = pd.read_csv(self.paper.parent/'experiments/controls/per_seed.csv')
        records = []
        for t in [5,10,20,32,48,64]:
            sweep = self.cells[f'oneclass_convae_recon|T{t}|GridSybil']['per_seed']
            for r in sweep:
                records.append([t,'Original windows',r['seed'],r['value']])
            for r in table[(table.attack=='gridsybil') & (table.model==f'prefix{t}') & (table.score=='mse')].itertuples():
                records.append([t,'Fixed prefixes',r.seed,r.auroc])
        df = pd.DataFrame(records,columns=['cap','design','seed','auroc'])
        assert len(df)==42 and not df.duplicated(['cap','design','seed']).any()
        print(df.groupby(['design','cap']).auroc.mean().round(4))
        save(df,'07_prefixes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path,help='Root of the original experiment workspace')
    study=Study(parser.parse_args().repo)
    study.banks()
    study.prefixes()
    study.tracks()
    study.operating(study.lengths())
