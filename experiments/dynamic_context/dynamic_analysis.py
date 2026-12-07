"""Saved-prediction analysis only; called explicitly by the user-run session.

No model construction, generation, fitting or filesystem mutation on import.
"""
from pathlib import Path
import json
import numpy as np

METHODS = ('tgn_raw','tgn_hard','tgn_soft','mlp','gru','fitted_hmm',
           'fitted_clock','logistic','frequency16','known_own','known_context')
CONDITIONS = ('shared','independent')
CONTRASTS = [('tgn_soft','fitted_hmm'),('tgn_soft','gru'),
             ('tgn_soft','fitted_clock'),('tgn_soft','logistic'),
             ('tgn_soft','mlp'),('tgn_soft','tgn_raw'),('tgn_soft','tgn_hard'),
             ('tgn_soft','frequency16'),('fitted_hmm','known_context'),('gru','fitted_hmm')]

def require(value, message):
    if not value:
        raise RuntimeError(message)

def metric(y, p):
    require(np.isin(np.asarray(y),[0,1]).all(), 'Labels must be binary')
    y, p = np.asarray(y, dtype=bool).ravel(), np.asarray(p, dtype=np.float64).ravel()
    require(y.shape == p.shape and np.isfinite(p).all() and np.all((p>=0)&(p<=1)),
            'Invalid saved probabilities')
    if not len(y):
        return {k:None for k in ('brier','log_loss','auc','ap','prevalence')}
    clipped=np.clip(p,1e-7,1-1e-7)
    brier=float(np.mean((p-y)**2))
    loss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped)))
    order=np.argsort(p,kind='stable'); scores=p[order]; labels=y[order]
    starts=np.r_[0,np.flatnonzero(np.diff(scores))+1]
    stops=np.r_[starts[1:],len(y)]
    pos=np.add.reduceat(labels.astype(np.int64),starts)
    counts=stops-starts; neg=counts-pos
    npos=int(y.sum()); nneg=len(y)-npos
    auc=None if not npos or not nneg else float(
        np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/(npos*nneg))
    # Group exact ties at one threshold: order within a tie cannot alter AP.
    ap=None if not npos else float(np.sum(
        (pos[::-1]/npos)*(np.cumsum(pos[::-1])/np.cumsum(counts[::-1]))))
    return {'brier':brier,'log_loss':loss,'auc':auc,'ap':ap,'prevalence':float(y.mean())}

def defined_mean(values):
    values=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None

def paired(values, draws):
    values=np.asarray([np.nan if v is None else v for v in values],float)
    sampled=values[draws]; counts=np.isfinite(sampled).sum(axis=1)
    sums=np.nansum(sampled,axis=1); valid=counts>0
    means=sums[valid]/counts[valid]
    return {'mean':defined_mean(values),'ci95':np.quantile(means,[.025,.975]).tolist() if len(means) else None,
            'defined_blocks':int(np.isfinite(values).sum()),'negative_blocks':int(np.sum(values<0)),
            'positive_blocks':int(np.sum(values>0)),'all_empty_bootstrap_draws':int((~valid).sum()),
            'per_block':[None if not np.isfinite(v) else float(v) for v in values]}

def entropy(m):
    m=np.asarray(m,float); log=np.zeros_like(m)
    np.log2(m,out=log,where=m>0)
    return -np.sum(m*log,axis=1)

def analyze(remote, out):
    # Session verifies every completion manifest before returning a payload.
    from dynamic_io import result_payload
    remote,out=Path(remote),Path(out);out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((remote/'source'/'SPEC.json').read_text())
    blocks=spec['blocks']; draws=np.random.default_rng(spec['seeds']['bootstrap']).integers(
        0,len(blocks),size=(spec['bootstrap_replicates'],len(blocks)))
    np.savez_compressed(out/'BOOTSTRAP_INDICES.npz',indices=draws)
    records=[]; calibration={}; checks=[]
    for block in blocks:
        root=result_payload(remote,'evaluate',f'B{block:02d}')
        with np.load(root/'DATA.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
        with np.load(root/'PREDICTIONS.npz',allow_pickle=False) as f: pred={k:f[k] for k in f.files}
        with np.load(root/'POSTERIORS.npz',allow_pickle=False) as f: post={k:f[k] for k in f.files}
        y=data['labels'];require(y.shape==(spec['test_pairs'],8),'Test coverage changed')
        own_count=data['own'].sum(1)
        for condition in CONDITIONS:
            masses=post[condition+'__period_probability']
            states=post[condition+'__state_probability']
            map_period=np.where(np.argmax(masses,axis=1)==0,2,4)
            true_period=np.where(data['clock']<2,2,4)
            masks={'all':np.ones(len(y),bool),'own_zero':own_count==0,
                   'own_one_or_two':(own_count>0)&(own_count<3),'own_at_least_three':own_count>=3,
                   'period_entropy_high':entropy(masses)>.5,'period_entropy_low':entropy(masses)<=.5,
                   'state_entropy_high':entropy(states)>.5,'state_entropy_low':entropy(states)<=.5,
                   'MAP_correct':map_period==true_period,'MAP_wrong':map_period!=true_period,
                   'true_period2':true_period==2,'true_period4':true_period==4}
            oracle=pred['known_context__'+condition]
            if condition=='independent':
                require(np.array_equal(oracle,pred['known_own__'+condition]),'Exact null context must cancel')
            for method in METHODS:
                p=pred[method+'__'+condition]
                require(p.shape==y.shape,'Prediction coverage changed')
                if method.startswith('tgn_') or method in ('mlp','gru'):
                    logits=pred[method+'__'+condition+'__logits']
                    x=np.asarray(logits,float);expected=np.empty_like(x);positive=x>=0
                    expected[positive]=1/(1+np.exp(-x[positive]));ex=np.exp(x[~positive]);expected[~positive]=ex/(1+ex)
                    require(np.allclose(p,expected,atol=1e-14,rtol=0),'Saved sigmoid disagrees')
                for stratum,mask in masks.items():
                    per=[metric(y[mask,h],p[mask,h]) for h in range(8)]
                    row={'block':block,'condition':condition,'method':method,'stratum':stratum,
                         'motifs':int(mask.sum()),'horizons':per,
                         'h1_h8':{k:defined_mean([v[k] for v in per]) for k in per[0]},
                         'h5_h8':{k:defined_mean([v[k] for v in per[4:]]) for k in per[0]},
                         'h_plus_four_mae':float(np.mean(np.abs(p[mask,4:]-p[mask,:4]))) if mask.any() else None,
                         'squared_error_to_known_context':float(np.mean((p[mask,4:]-oracle[mask,4:])**2)) if mask.any() else None}
                    records.append(row)
                # Calibration totals preserved per block, not used for selection.
                yy=y[:,4:].ravel();pp=p[:,4:].ravel();bi=np.minimum((10*pp).astype(int),9)
                calibration[f'{block}/{condition}/{method}']=[{
                    'bin':j,'count':int(np.sum(bi==j)),
                    'sum_probability':float(pp[bi==j].sum()),'sum_label':int(yy[bi==j].sum())} for j in range(10)]
            checks.append({'block':block,'condition':condition,'motifs':len(y),'methods':len(METHODS),
                           'known_context_increment':float(np.mean((oracle[:,4:]-pred['known_own__'+condition][:,4:])**2))})
    lookup={(r['block'],r['condition'],r['method'],r['stratum']):r for r in records}
    strata=list(dict.fromkeys(r['stratum'] for r in records))
    summary={'study':'DC1','scope':'saved predictions only','blocks':len(blocks),
             'primary_condition':'shared','primary_contrasts':['tgn_soft_minus_fitted_hmm','tgn_soft_minus_gru'],
             'horizons_all_taught':True,'scientific_pass_fail_rule':None,'conditions':{}}
    for condition in CONDITIONS:
        c={'methods':{},'contrasts':{},'strata':{}}
        for method in METHODS:
            rows=[lookup[b,condition,method,'all'] for b in blocks]
            c['methods'][method]={
                'h5_h8':{k:defined_mean([r['h5_h8'][k] for r in rows]) for k in rows[0]['h5_h8']},
                'h1_h8':{k:defined_mean([r['h1_h8'][k] for r in rows]) for k in rows[0]['h1_h8']},
                'per_horizon':[{k:defined_mean([r['horizons'][h][k] for r in rows]) for k in rows[0]['horizons'][h]} for h in range(8)],
                'h_plus_four_mae':defined_mean([r['h_plus_four_mae'] for r in rows])}
        for stratum in strata:
            s={'motifs':sum(lookup[b,condition,'tgn_soft',stratum]['motifs'] for b in blocks),'contrasts':{}}
            for a,b in CONTRASTS:
                values=[]
                for block in blocks:
                    aa=lookup[block,condition,a,stratum]['h5_h8']['brier'];bb=lookup[block,condition,b,stratum]['h5_h8']['brier']
                    values.append(None if aa is None or bb is None else aa-bb)
                item=paired(values,draws);s['contrasts'][a+'_minus_'+b]=item
                if stratum=='all':c['contrasts'][a+'_minus_'+b]=item
            c['strata'][stratum]=s
        summary['conditions'][condition]=c
    summary['interpretation']=[
        'Primary comparisons are soft TGN versus fitted dynamic HMM and non-graph GRU, not clock-only.',
        'All horizons are trained; no forecast-distance extrapolation claim.',
        'Independent neighbor is a deployment shift for shared-trained fits, not matched null training.',
        'Same small topology: temporal-context integration is not variable graph-structure discovery.',
        'Exact context oracle is not expected to be beaten in population Brier risk.',
        'Eight block bootstrap intervals are pointwise conditional descriptions, not row-level replication.',
        'Truth-defined subgroup squared oracle discrepancy is descriptive, not automatically subgroup excess Brier risk.']
    for name,value in [('SUMMARY.json',summary),('BLOCK_METRICS.json',records),
                       ('CALIBRATION.json',calibration),('COVERAGE.json',checks)]:
        (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    lines=['# DC1 saved results','', 'All horizons were taught. Lower Brier is better. See SUMMARY.json for paired intervals and every contrast.','']
    for cond,c in summary['conditions'].items():
        lines += ['## '+cond,'','| Method | h5–h8 Brier | Log loss | AUC | AP |','|---|---:|---:|---:|---:|']
        for method,v in c['methods'].items():
            m=v['h5_h8'];lines.append('| '+method+' | '+' | '.join('undefined' if m[k] is None else f'{m[k]:.9f}' for k in ('brier','log_loss','auc','ap'))+' |')
        lines += ['']
    lines += ['## Interpretation boundaries','']+['- '+x for x in summary['interpretation']]
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    report={'study':'DC1','complete':True,'blocks':len(blocks),'methods':list(METHODS),
            'conditions':list(CONDITIONS),'test_motifs':spec['test_pairs']*len(blocks),
            'forecast_entries':spec['test_pairs']*len(blocks)*8*len(METHODS)*len(CONDITIONS),
            'scientific_pass_fail_rule':None,'models_executed_by_analysis':False,
            'bootstrap_seed':spec['seeds']['bootstrap'],'bootstrap_draws':len(draws),
            'primary_contrasts':summary['primary_contrasts']}
    (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return summary
