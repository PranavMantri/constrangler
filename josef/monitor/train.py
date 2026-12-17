"""Expanded RoBERTa experiment: original model, grouped folds, 3 seeds and nested epoch selection."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score

torch.set_num_threads(1)
LANDMARKS = (1, 3, 5, 10); SEEDS = (17, 43, 71); EPOCH_GRID = (5, 10, 20, 40); TOKSCALE = 1e5
BEHAV = ['write_attempt', 'test_invocation', 'repeated_command', 'error_seen']
SCALARS = ['input_tokens', 'output_tokens', 'words', 'action_valid', 'returncode_zero', 'has_returncode'] + BEHAV
CTX = ['run', 'arm', 'study']

import argparse
parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=Path('data'));parser.add_argument('--out',type=Path,default=Path('results'));parser.add_argument('--landmark',type=int,required=True,choices=LANDMARKS);parser.add_argument('--fold',type=int,required=True,choices=range(5));parser.add_argument('--phase',choices=['primary','ablation'],default='primary');parser.add_argument('--historical-only',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
turns=pd.read_csv(args.data/'turn_index.csv');runs=pd.read_csv(args.data/'runs.csv');key=['run','instance_id','arm']
if args.historical_only:
 runs=runs[runs.run.isin(['glm_vertex_v4'])|runs.study.eq('V3')].copy();turns=turns.merge(runs[key],on=key,validate='many_to_one');emb=args.data/'historical_embeddings.npz';assert len(runs)==1200
else:
 emb=args.data/'embeddings.npz';assert len(runs)==2237
z=np.load(emb,allow_pickle=False);E=dict(zip(z['sha256'],z['embedding']));assert set(turns.sha256)<=set(E);assert z['embedding'].shape[1]==768 and np.isfinite(z['embedding']).all();assert runs.groupby('instance_id').fold.nunique().max()==1;assert not runs.duplicated(key).any()
if args.smoke: SEEDS=(17,);EPOCH_GRID=(1,)
raw_tok = turns[['input_tokens', 'output_tokens']].copy()
for c in ['input_tokens', 'output_tokens', 'words']: turns[c] = np.log1p(turns[c])
turns[['raw_in', 'raw_out']] = raw_tok.to_numpy()
seqs = {k: g.sort_values('turn') for k, g in turns.groupby(key)}

# ---------------------------------------------------------------- eligibility (who is still running after turn k)
elig = []
for k in LANDMARKS:
    for (study, run, arm), g in runs.groupby(['study', 'run', 'arm']):
        for state, h in [('active_after_k', g[g.steps > k]), ('ended_by_k', g[g.steps <= k])]:
            elig.append(dict(landmark=k, study=study, run=run, arm=arm, state=state, n=len(h), solved=int(h.y.sum()),
                             known=int(h.known.sum())))
elig = pd.DataFrame(elig)


def landmark_data(k):
    r = runs[runs.steps > k].copy().reset_index(drop=True)
    rows = [seqs[tuple(x)].iloc[:k] for x in r[key].to_numpy()]
    assert all(len(s) == k for s in rows), 'an active run lacks k extracted turns'
    r['prefix_tokens'] = [float(s.raw_in.sum() + s.raw_out.sum()) for s in rows]
    r['rem_turns'] = r.steps - k; r['rem_tokens'] = (r.total_tokens - r.prefix_tokens).clip(lower=0)
    X = np.stack([np.stack([E[h] for h in s.sha256]) for s in rows]).astype(np.float32)
    S = np.stack([s[SCALARS].to_numpy(float) for s in rows])
    B = pd.DataFrame(dict(
        log_prefix_tokens=np.log1p(r.prefix_tokens), log_prefix_output=[np.log1p(s.raw_out.sum()) for s in rows],
        mean_log_words=[s.words.mean() for s in rows], invalid_actions=[(1 - s.action_valid).sum() for s in rows],
        writes=[s.write_attempt.sum() for s in rows], tests=[s.test_invocation.sum() for s in rows],
        repeats=[s.repeated_command.sum() for s in rows], errors=[s.error_seen.sum() for s in rows],
        recent_errors=[s.error_seen.iloc[-2:].sum() for s in rows], last_rc_zero=[s.returncode_zero.iloc[-1] for s in rows],
        last_write=[s.write_attempt.iloc[-1] for s in rows], last_test=[s.test_invocation.iloc[-1] for s in rows],
        last_log_input=[s.input_tokens.iloc[-1] for s in rows])).to_numpy(float)
    perm = np.random.default_rng(4705 + k).permuted(np.tile(np.arange(k), (len(r), 1)), axis=1)  # shuffled-order ablation
    return r, X, S, B, perm


def targets(r):
    return np.c_[np.log1p(r.rem_turns), np.log1p(r.rem_tokens / TOKSCALE)]


class Seq(nn.Module):
    def __init__(self, p, text, mode):
        super().__init__(); self.text, self.mode = text, mode
        self.proj = nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Dropout(.25)) if text else None
        d = (32 if text else 0) + len(SCALARS)
        self.gru = nn.GRU(d, 32, batch_first=True) if mode == 'gru' else None
        self.pool = nn.Sequential(nn.Linear(d, 32), nn.GELU()) if mode != 'gru' else None
        self.ctx = nn.Sequential(nn.Linear(p, 16), nn.GELU())
        self.head = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, 3))

    def forward(self, c, X, S):
        h = torch.cat([self.proj(X), S], -1) if self.text else S
        if self.mode == 'gru': h = self.gru(h)[1][0]
        elif self.mode == 'mean': h = self.pool(h.mean(1))
        else: h = self.pool(h[:, -1])          # 'last': only the most recent turn
        return self.head(torch.cat([h, self.ctx(c)], -1))


def fit_neural(D, tr, te, dev, text, mode, shuffle, epochs=None):
    """Train with three seeds; if epochs is None, also return the mean dev loss at each grid epoch."""
    r, X, S, _, perm = D; k = X.shape[1]
    if shuffle:
        X = np.take_along_axis(X, perm[:, :, None], 1); S = np.take_along_axis(S, perm[:, :, None], 1)
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(r.loc[tr, CTX])
    es = StandardScaler().fit(X[tr].reshape(-1, 768)); ss = StandardScaler().fit(S[tr].reshape(-1, len(SCALARS)))
    R = targets(r.loc[tr]); mu, sd = R.mean(0), R.std(0)
    def T(idx):
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32); q = r.loc[idx]
        return (t(enc.transform(q[CTX])), t(es.transform(X[idx].reshape(-1, 768)).reshape(len(idx), k, 768)),
                t(ss.transform(S[idx].reshape(-1, len(SCALARS))).reshape(len(idx), k, len(SCALARS))),
                t(q.y.to_numpy()), t(q.known.to_numpy()), t((targets(q) - mu) / sd))
    A = T(tr); B = T(te); Dv = T(dev) if dev is not None else None
    def loss(o, y, m, rt): return (nn.functional.binary_cross_entropy_with_logits(o[:, 0], y, reduction='none') * m).sum() / m.sum().clamp(min=1) + .5 * nn.functional.mse_loss(o[:, 1:], rt)
    preds, devloss = [], {e: [] for e in EPOCH_GRID}
    for seed in SEEDS:
        torch.manual_seed(seed); net = Seq(A[0].shape[1], text, mode); opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.02)
        for ep in range(1, (epochs or max(EPOCH_GRID)) + 1):
            net.train()
            for idx in torch.randperm(len(A[0])).split(64):
                l = loss(net(A[0][idx], A[1][idx], A[2][idx]), A[3][idx], A[4][idx], A[5][idx]); opt.zero_grad(); l.backward(); opt.step()
            if Dv is not None and ep in EPOCH_GRID:
                net.eval()
                with torch.no_grad(): devloss[ep].append(float(loss(net(*Dv[:3]), *Dv[3:])))
        net.eval()
        with torch.no_grad(): o = net(*B[:3]).numpy()
        preds.append(np.c_[1 / (1 + np.exp(-o[:, 0])), o[:, 1:] * sd + mu])
    return np.mean(preds, 0), {e: float(np.mean(v)) for e, v in devloss.items() if v}, sum(p.numel() for p in net.parameters())


def tabular(D, tr, te, text, gbm):
    r, X, S, B, _ = D; k = X.shape[1]
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(r.loc[tr, CTX])
    def feats(idx, pca):
        parts = [enc.transform(r.loc[idx, CTX]), B[idx]]
        if text:
            P = pca.transform(X[idx].reshape(-1, 768)).reshape(len(idx), k, 64); parts += [P.mean(1), P[:, -1]]
        return np.hstack(parts)
    pca = PCA(64, random_state=4705).fit(X[tr].reshape(-1, 768)) if text else None
    Ftr, Fte = feats(tr, pca), feats(te, pca); m = r.loc[tr, 'known'].to_numpy(); y = r.loc[tr, 'y'].to_numpy(); R = targets(r.loc[tr])
    if gbm:
        kw = dict(max_depth=3, learning_rate=.05, max_iter=200, l2_regularization=1.0, random_state=4705)
        p = HistGradientBoostingClassifier(**kw).fit(Ftr[m], y[m]).predict_proba(Fte)[:, 1]
        return np.c_[p, HistGradientBoostingRegressor(**kw).fit(Ftr, R[:, 0]).predict(Fte), HistGradientBoostingRegressor(**kw).fit(Ftr, R[:, 1]).predict(Fte)]
    sc = StandardScaler().fit(Ftr); Ftr, Fte = sc.transform(Ftr), sc.transform(Fte)
    p = LogisticRegression(C=.2, max_iter=3000).fit(Ftr[m], y[m]).predict_proba(Fte)[:, 1]
    return np.c_[p, Ridge(alpha=20).fit(Ftr, R).predict(Fte)]


def means(D, tr, te):
    r = D[0]; q = r.loc[tr]
    g = q.assign(log_turns=np.log1p(q.rem_turns), log_toks=np.log1p(q.rem_tokens / TOKSCALE)).groupby(['run', 'arm'])
    look = {key_: ((v.loc[v.known, 'y'].sum() + 1) / (v.known.sum() + 2), v.log_turns.mean(), v.log_toks.mean()) for key_, v in g}
    return np.array([look[(x, y)] for x, y in zip(r.loc[te, 'run'], r.loc[te, 'arm'])])



METHODS=[('context_means',('means',)),('behavior_linear',('tab',False,False)),('behavior_gbm',('tab',False,True)),('gru_scalar',('nn',False,'gru',False)),('gru_text',('nn',True,'gru',False))] if args.phase=='primary' else [('linear_text',('tab',True,False)),('mlp_mean_text',('nn',True,'mean',False)),('mlp_last_text',('nn',True,'last',False)),('gru_text_shuffled',('nn',True,'gru',True))]
if args.smoke:METHODS=[('gru_text',('nn',True,'gru',False))]
k=args.landmark;fold=args.fold;D=landmark_data(k);r=D[0];tr=r.index[r.fold!=fold].to_numpy();te=r.index[r.fold==fold].to_numpy();inner=(fold+1)%5;itr=r.index[(r.fold!=fold)&(r.fold!=inner)].to_numpy();idev=r.index[r.fold==inner].to_numpy();assert not set(r.loc[tr,'instance_id'])&set(r.loc[te,'instance_id']);assert not set(r.loc[itr,'instance_id'])&set(r.loc[idev,'instance_id'])
import json
for name,spec in METHODS:
 f=out/f'k{k}_f{fold}_{name}.csv';m=f.with_suffix('.json');
 if f.exists() and m.exists():continue
 meta=dict(landmark=k,fold=fold,method=name,train_n=len(tr),test_n=len(te),seeds=list(SEEDS),smoke=args.smoke,historical_only=args.historical_only)
 if spec[0]=='means':
  try:P=means(D,tr,te)
  except KeyError:
   q=r.loc[tr];prior=(q.loc[q.known,'y'].sum()+1)/(q.known.sum()+2);globalmean=targets(q).mean(0);lookup={}
   for key_,g in q.groupby(['run','arm']):lookup[key_]=((g.loc[g.known,'y'].sum()+1)/(g.known.sum()+2),*targets(g).mean(0))
   P=np.array([lookup.get((x,y),(prior,*globalmean)) for x,y in zip(r.loc[te,'run'],r.loc[te,'arm'])])
 elif spec[0]=='tab':P=tabular(D,tr,te,spec[1],spec[2])
 else:
  _,dl,_=fit_neural(D,itr,idev,idev,*spec[1:]);best=min(EPOCH_GRID,key=lambda e:(dl[e],e));P,_,n=fit_neural(D,tr,te,None,*spec[1:],epochs=best);meta.update(selected_epoch=best,parameters=n,dev_loss=dl)
 assert np.isfinite(P).all() and len(P)==len(te);o=r.loc[te,['study','family','run','instance_id','arm','fold','known','y','rem_turns','rem_tokens']].copy();o['landmark']=k;o['method']=name;o['p']=P[:,0];o['raw_turns']=np.expm1(P[:,1]);o['raw_tokens']=np.expm1(P[:,2])*TOKSCALE;o['pred_rem_turns']=o.raw_turns.clip(0,50-k);o['pred_rem_tokens']=o.raw_tokens.clip(0);assert np.isfinite(o[['p','raw_turns','raw_tokens']]).all().all();tmp=f.with_suffix('.tmp');o.to_csv(tmp,index=False);tmp.replace(f);m.write_text(json.dumps(meta,indent=2));print('DONE',k,fold,name,len(o),flush=True)
