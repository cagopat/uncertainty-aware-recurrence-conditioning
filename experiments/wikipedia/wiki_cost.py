"""Explicit user-run engineering timings; never a study freeze or scientific fit.

All thirty fits, maximum five epochs, full history events and the complete
official candidate lists of the frozen query samples are priced. Sparse-query
first/middle/late validation windows are measured; test predictions are never
computed. Shared clock evidence is prepared once without baseline fitting.
Validation metric values are not released by this engineering probe.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def projection(measurements, counts, spec, largest_checkpoint_bytes=None):
    """Pure arithmetic: max measured repeat/window rates, no compression savings.

    Shared metadata/baseline outputs are not multiplied by neural fits.
    Latest two plus best epoch checkpoints and all per-query ranks remain. Only selected validation
    and final test candidate scores remain per fit. An extra validation-score
    slot is budgeted during best-score replacement, conservatively across all
    fits even though the runner executes serially.
    """
    seeds=len(spec['training']['seeds']); epochs=int(spec['training']['epochs'])
    safety=float(spec['cost']['safety_factor'])
    require(seeds>0 and epochs>0 and safety>=1, 'Invalid cost configuration')
    by_unit=[]; checkpoint_storage=0; engineering_bytes=0
    ntrain=counts['train_events']; nv=counts['val_events']; nt=counts['test_events']
    vc=counts['val_candidate_rows']; tc=counts['test_candidate_rows']
    nqv=counts.get('val_scored_queries',nv); nqt=counts.get('test_scored_queries',nt)
    require(min(ntrain,nv,nt,vc,tc)>0, 'Nonpositive event/candidate counts')
    require(0<nqv<=nv and 0<nqt<=nt, 'Invalid scored query population')
    total_events=ntrain+nv+nt
    candidate_components=('features','forward_and_transfer','ranking','assembly',
                          'output_serialization','unattributed')
    for host in spec['hosts']:
        for arm in spec['arms']:
            rows=[r for r in measurements if r['host']==host and r['arm']==arm]
            require(len(rows)==int(spec['cost']['repeats']), 'Missing repeated timing arm')
            require(sorted(r['repeat'] for r in rows)==list(range(1,len(rows)+1)),
                    'Repeated or missing timing repeat identifier')
            require(all(tuple(w['window'] for w in r['evaluation_windows'])==('first','middle','late')
                        for r in rows), 'Missing first/middle/late validation timing')
            windows=[w for r in rows for w in r['evaluation_windows']]
            require(all(w['candidate_rows']>0 and w['queries']>0 for w in windows), 'Empty evaluation probe')
            require(all(all(k in w['profile_seconds'] for k in (*candidate_components,'state_update'))
                        for w in windows), 'Incomplete timing component profile')
            numeric=[w['profile_seconds'][k] for w in windows for k in (*candidate_components,'state_update')]
            numeric += [w['clock_initialization_seconds'] for w in windows]
            numeric += [r[k] for r in rows for k in ('training_seconds','late_training_seconds','checkpoint_write_seconds')]
            require(all(math.isfinite(x) and x>=0 for x in numeric), 'Nonfinite or negative timing')
            require(all(min(r['training_events'],r['late_training_events'],r['engineering_checkpoint_bytes'],
                            r['checkpoint_committed_events'])>0 for r in rows), 'Empty measured work/checkpoint')
            train_rate=max(max(r['training_seconds']/r['training_events'],
                               r['late_training_seconds']/r['late_training_events']) for r in rows)
            rates={k:max(w['profile_seconds'].get(k,0.)/w['candidate_rows'] for w in windows)
                   for k in candidate_components}
            state_rate=max(w['profile_seconds']['state_update']/w.get('ingested_events',w['queries']) for w in windows)
            require(all(math.isfinite(x) and x>=0 for x in [train_rate,state_rate,*rates.values()]),
                    'Nonfinite or negative measured rate')
            candidates=(epochs+1)*vc+tc; queries=(epochs+1)*nv+nt
            components={'training':epochs*train_rate*ntrain,
                        **{k:v*candidates for k,v in rates.items()},
                        'state_update':state_rate*queries,
                        'split_clock_initialization':(epochs+2)*max(w['clock_initialization_seconds'] for w in windows),
                        'checkpoint_writes':(epochs+2)*max(r['checkpoint_write_seconds'] for r in rows)}
            per_fit=sum(components.values()); scale=seeds*safety/3600
            by_unit.append({'host':host,'arm':arm,'training_seconds_per_event':train_rate,
                'evaluation_seconds_per_candidate':sum(rates.values()),
                'evaluation_component_seconds_per_candidate':rates,
                'state_update_seconds_per_query':state_rate,
                'per_fit_gpu_hours_before_safety':per_fit/3600,
                'all_seeds_gpu_hours_with_safety':per_fit*scale,
                'component_gpu_hours_with_safety':{k:v*scale for k,v in components.items()}})
            # Per-host/arm measurements, with conservative full-history growth.
            # Fixed parameter bytes are scaled too; no test state is constructed.
            ckpt=max(r['engineering_checkpoint_bytes']*max(1.,total_events/r['checkpoint_committed_events']) for r in rows)
            bounded=spec.get('retention',{}).get('epoch_checkpoint_policy')=='latest_two_plus_best'
            # At most three committed epoch files (latest two plus best), one
            # just-written epoch awaiting commit/retirement, selected.pt and
            # test_end_state.pt. Deliberately count all six together per fit.
            checkpoint_slots=(min(epochs,4)+2) if bounded else epochs+2
            checkpoint_storage+=seeds*checkpoint_slots*math.ceil(ckpt)
            engineering_bytes+=sum(r['engineering_checkpoint_bytes'] for r in rows)
    fits=len(spec['hosts'])*len(spec['arms'])*seeds
    require(fits<=int(spec['cost'].get('max_fits',50)), 'Fit population exceeds locked cap')
    layouts=[w['array_layout'] for r in measurements for w in r['evaluation_windows']]
    cb=max(x['score_candidate_bytes'] for x in layouts)
    qb=max(x['score_query_bytes'] for x in layouts)
    sb=max(x['score_scalar_bytes'] for x in layouts)
    require(cb>=8 and qb>=32, 'Compact score sample omitted required evidence')
    shared=counts['shared_layout']
    storage={
        'selected_validation_and_test_scores':fits*((vc+tc)*cb+(nqv+nqt)*qb+2*sb),
        'transient_best_validation_overlap':fits*(vc*cb+nqv*qb+sb),
        'all_epoch_query_ranks':fits*epochs*(nqv*qb+sb),
        'all_epoch_selected_and_test_checkpoints':checkpoint_storage,
        'shared_candidate_metadata_and_baselines':(vc+tc)*(shared['candidate_metadata_bytes']+shared['baseline_candidate_bytes']),
        'shared_query_metadata_and_baseline_ranks':(nqv+nqt)*(shared['query_metadata_bytes']+shared['baseline_query_bytes'])+2*shared['scalar_bytes'],
        'imported_data':counts.get('data_bytes',0),
        'engineering_checkpoints':engineering_bytes,
        'engineering_window_metadata':counts.get('engineering_metadata_bytes',0),
        'small_file_and_receipt_allowance':65536*(fits*(2*epochs+6)+64)}
    margin=float(spec['cost'].get('storage_margin',1.25)); copies=int(spec['cost'].get('export_copies',2))
    require(margin>=1.25 and copies==2, 'Storage margin or full export copy was weakened')
    raw_bytes=sum(storage.values()); neural=sum(x['all_seeds_gpu_hours_with_safety'] for x in by_unit)
    metadata_rate=max(x['seconds']/x['candidate_rows'] for x in counts['metadata_preparation'])
    metadata_hours=metadata_rate*(vc+tc)*safety/3600
    # Full shared arrays are loaded once by fitting, and validation plus test
    # once by selected-model evaluation, not once per candidate chunk/epoch.
    source_read_rate=max(x['source_load_seconds']/x['candidate_rows'] for x in counts['metadata_preparation'])
    source_read_hours=fits*source_read_rate*(2*vc+tc)*safety/3600
    baseline_seconds=max(600.,ntrain*.02+(vc+tc)*.00005)
    baseline_hours=baseline_seconds*safety/3600
    engineering_seconds=float(counts.get('engineering_elapsed_seconds',0.))
    prior_seconds=float(counts.get('prior_engineering_elapsed_seconds',0.))
    require(math.isfinite(engineering_seconds) and engineering_seconds>=0 and
            math.isfinite(prior_seconds) and prior_seconds>=0, 'Invalid engineering elapsed accounting')
    scientific_hours=neural+metadata_hours+source_read_hours+baseline_hours
    return {'projected_gpu_hours':scientific_hours+(engineering_seconds+prior_seconds)/3600,
        'scientific_projection_gpu_hours':scientific_hours,
        'projected_artifact_gib':copies*margin*raw_bytes/2**30,
        'projected_retained_payload_gib':margin*raw_bytes/2**30,
        'storage_components_raw_bytes':storage,
        'storage_components_peak_gib':{k:v*margin*copies/2**30 for k,v in storage.items()},
        'storage_layout_sampled_from_arrays':True,
        'engineering_checkpoint_bytes':engineering_bytes,'neural_gpu_hours':neural,
        'shared_metadata_cpu_hours_with_safety':metadata_hours,
        'shared_input_load_hours_with_safety':source_read_hours,
        'baseline_cpu_allowance_hours_with_safety':baseline_hours,
        'baseline_allowance_is_measured':False,
        'baseline_allowance_included_in_gpu_hour_cap_conservatively':True,
        'scaling_engineering_hours':engineering_seconds/3600,
        'prior_engineering_hours':prior_seconds/3600,
        'all_history_events_charged_despite_query_sampling':True,
        'scored_query_counts':{'val':nqv,'test':nqt},
        'state_event_counts':{'val':nv,'test':nt},
        'checkpoint_storage_policy':spec.get('retention',{}).get('epoch_checkpoint_policy','all_epochs'),
        'fits':fits,'maximum_epochs_per_fit':epochs,'safety_factor_already_included':safety,
        'per_host_arm':by_unit,'one_uncompressed_full_export_duplicate_included':True,
        'storage_margin':margin,'export_copies':copies,
        'checkpoint_history_growth_allowance':'Per-host/arm maximum bytes scaled to full event count',
        'prediction_compression_savings_assumed':False,'artifacts_ignore_compression_savings':True,
        'early_stopping_savings_assumed':False,'future_test_scores_used':False,
        'limits':'Sparse validation-window maxima plus 2x safety and measured charged engineering elapsed; not a runtime guarantee. Session freeze reconciles settlement overhead and all charged prior attempts. Historical namespaces and idle Colab time are excluded.'}


def validation_windows(batches, requested, selected_queries=None):
    """Canonical windows containing enough frozen sampled queries, never scores.

    State ingestion includes every batch, including intervening batches that
    contain no selected query. Legacy dense handwritten fixtures remain valid.
    """
    require(len(batches)>=3 and requested>0, 'Need three validation batch windows')
    selected=None if selected_queries is None else np.asarray(selected_queries,dtype=np.int64)
    if selected is not None:
        require(selected.ndim==1 and len(selected)>0 and np.all(np.diff(selected)>0),
                'Malformed engineering selected-query population')
    def count(lo,hi):
        if selected is None: return sum(b-a for a,b in batches[lo:hi])
        return int(np.searchsorted(selected,batches[hi-1][1])-np.searchsorted(selected,batches[lo][0]))
    output=[]
    for label,anchor in zip(('first','middle','late'),(0,len(batches)//2,len(batches)-1)):
        lo=anchor; hi=anchor+1
        while count(lo,hi)<requested:
            if label=='late' and lo>0: lo-=1
            elif hi<len(batches): hi+=1
            elif lo>0: lo-=1
            else: break
        window_batches=batches[lo:hi]
        start,stop=window_batches[0][0],window_batches[-1][1]
        q=(np.arange(start,stop,dtype=np.int64) if selected is None else
           selected[np.searchsorted(selected,start):np.searchsorted(selected,stop)])
        require(len(q)>=requested, 'Engineering sample too small for requested window')
        output.append({'window':label,'start':start,'stop':stop,
                       'queries':len(q),'query_indices':q,'ingested_events':stop-start,'batches':window_batches})
    require(all(output[i]['stop']<=output[i+1]['start'] for i in range(2)),
            'Validation windows overlap; inspect short/coarse timeline rather than guessing')
    return output


def array_layout(arrays,candidate_rows,queries):
    """Actual raw array bytes, including terminal offsets and scalar receipts."""
    require(candidate_rows>0 and queries>0, 'Cannot measure empty score layout')
    candidate_keys=('logits','probabilities')
    query_keys=('query_indices','cutoff_t','mrr_per_query','sigmoid_mrr_per_query')
    require(all(k in arrays for k in (*candidate_keys,*query_keys,'offsets')),
            'Compact score arrays missing required identities/ranks')
    require(all(np.asarray(arrays[k]).shape==(candidate_rows,) for k in candidate_keys),
            'Score arrays do not match candidate count')
    cb=sum(np.asarray(arrays[k]).nbytes for k in candidate_keys)
    qb=sum(np.asarray(arrays[k]).nbytes for k in query_keys)+np.asarray(arrays['offsets']).nbytes-8
    sb=8+sum(np.asarray(v).nbytes for k,v in arrays.items() if k not in (*candidate_keys,*query_keys,'offsets'))
    return {'score_candidate_bytes':cb/candidate_rows,'score_query_bytes':qb/queries,
        'score_scalar_bytes':sb,'raw_array_bytes':cb+qb+sb,
        'dtypes':{k:str(np.asarray(v).dtype) for k,v in arrays.items()}}


def _prepare_windows(data,spec,out):
    """One causal clock pass, materializing only three feature windows; no fit."""
    from wiki_data import iter_batches
    from wiki_worker import clock_at
    from wiki_worker import shared_source
    from wiki_sampling import selected_queries
    ntrain=int(data['metadata']['train_end']); vend=int(data['metadata']['val_end'])
    require(spec['cost'].get('evaluation_window_fractions',[0.,.5,1.])==[0.,.5,1.],
            'Engineering validation windows differ from the documented first/middle/late design')
    batches=list(iter_batches(data,ntrain,vend,int(spec['training']['batch_size'])))
    windows=validation_windows(batches,int(spec['cost']['evaluation_queries']),selected_queries(data,spec,'val'))
    clock=clock_at(data,spec,ntrain); cursor=ntrain
    negative=data['negatives']['val']; reports=[]
    metadata_keys=('masses','available','entropy','opportunities','pair_count','unseen_pair','history_stop_hour')
    for w in windows:
        for a,b in batches:
            if a>=cursor and b<=w['start']:
                clock.observe(data['src'][a:b],data['dst'][a:b],data['t'][a:b]); cursor=b
        require(cursor==w['start'], 'Clock window did not reach exact preceding state')
        fields={k:[] for k in metadata_keys}; dsts=[]; offsets=[0]; cutoffs=[]
        started=time.monotonic()
        q=w['query_indices']
        for a,b in w['batches']:
            src=[]; dst=[]; qt=[]
            selected_rows=q[np.searchsorted(q,a):np.searchsorted(q,b)]
            for row in selected_rows:
                left,right=map(int,negative['offsets'][row-ntrain:row-ntrain+2])
                d=np.concatenate(([data['dst'][row]],negative['dst'][left:right])).astype(np.int64)
                dst.append(d); src.append(np.full(len(d),data['src'][row],np.int64))
                qt.append(np.full(len(d),data['t'][row],np.int64))
                offsets.append(offsets[-1]+len(d)); cutoffs.append(int(data['t'][a]))
            if dst:
                d=np.concatenate(dst)
                features=clock.features(np.concatenate(src),d,np.concatenate(qt),int(data['t'][a]))
                dsts.append(d)
                for key in fields: fields[key].append(features[key])
            clock.observe(data['src'][a:b],data['dst'][a:b],data['t'][a:b]); cursor=b
        elapsed=time.monotonic()-started
        arrays={'query_indices':q,'query_src':data['src'][q],'query_dst':data['dst'][q],
            'query_t':data['t'][q],'cutoff_t':np.asarray(cutoffs,np.int64),
            'offsets':np.asarray(offsets,np.int64),'candidate_dst':np.concatenate(dsts),
            **{k:np.concatenate(v,axis=0) for k,v in fields.items()}}
        path=out/('metadata_'+w['window']+'.npz')
        with path.open('xb') as handle: np.savez_compressed(handle,**arrays)
        source_started=time.monotonic(); source=shared_source(path)
        source_load_seconds=time.monotonic()-source_started
        cb=sum(np.asarray(arrays[k]).nbytes for k in ('candidate_dst',*metadata_keys))
        qb=sum(np.asarray(arrays[k]).nbytes for k in ('query_indices','query_src','query_dst','query_t','cutoff_t'))+arrays['offsets'].nbytes-8
        baseline_count=len(spec['baselines']['names'])
        w.update({'path':path,'candidate_rows':offsets[-1],'feature_source':source})
        reports.append({'window':w['window'],'seconds':elapsed,'candidate_rows':offsets[-1],
            'queries':len(q),'ingested_events':w['stop']-w['start'],'metadata_file_bytes':path.stat().st_size,
            'source_load_seconds':source_load_seconds,
            'shared_layout':{'candidate_metadata_bytes':cb/offsets[-1],
                'query_metadata_bytes':qb/len(q),'scalar_bytes':8,
                'baseline_candidate_bytes':baseline_count*np.dtype('float64').itemsize,
                'baseline_query_bytes':baseline_count*np.dtype('float64').itemsize}})
    return windows,reports


def _serialize_probe(arrays,directory):
    """Time compression + actual Drive write, disposing only this new temp file.

    No scientific output is retired. This directory is allocated by this call,
    contains only its engineering sample, and never receives previous evidence.
    Bytes, hash and elapsed time are retained; the sampled scores are not.
    """
    with tempfile.TemporaryDirectory(prefix='disposable_serialization_',dir=directory) as temp:
        path=Path(temp)/'probe.npz'; started=time.monotonic()
        with path.open('xb') as handle: np.savez_compressed(handle,**arrays)
        elapsed=time.monotonic()-started; size=path.stat().st_size
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(2**20),b''): digest.update(block)
        return elapsed,size,digest.hexdigest()


def scalability(data_dir,out,spec,prior_engineering_seconds=0.):
    import torch
    from wiki_data import load_data,iter_batches
    from wiki_models import make_model
    from wiki_worker import train_epoch,evaluate,clock_at,write_json
    from wiki_preflight import environment
    from wiki_sampling import selected_queries, sampling_report
    engineering_started=time.monotonic()
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    runtime=environment(spec); data=load_data(data_dir)
    ntrain=int(data['metadata']['train_end']); vend=int(data['metadata']['val_end'])
    requested=min(int(spec['cost']['train_events']),ntrain); train_stop=requested
    while train_stop<ntrain and data['t'][train_stop]==data['t'][train_stop-1]: train_stop+=1
    late_start=max(0,ntrain-requested)
    while late_start>0 and data['t'][late_start]==data['t'][late_start-1]: late_start-=1
    warm_stop=min(ntrain,int(spec['training']['batch_size'])*int(spec['cost']['warmup_batches']))
    while warm_stop<ntrain and data['t'][warm_stop]==data['t'][warm_stop-1]: warm_stop+=1
    windows,metadata_reports=_prepare_windows(data,spec,out)
    val_batches=list(iter_batches(data,ntrain,vend,int(spec['training']['batch_size'])))
    rows=[]
    for host in spec['hosts']:
        for arm in spec['arms']:
            for repeat in range(int(spec['cost']['repeats'])):
                model=make_model(data,host,arm,1101,spec)
                optimizer=torch.optim.Adam(model.parameters(),lr=float(spec['training']['lr']))
                warmup=train_epoch(model,data,spec,1101,1,optimizer,stop=warm_stop)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
                train=train_epoch(model,data,spec,1101,1,optimizer,stop=train_stop)
                torch.cuda.synchronize(); train_seconds=time.monotonic()-started
                model.train(); model.reset_history()
                torch.cuda.synchronize(); started=time.monotonic()
                with torch.no_grad():
                    for begin,end in iter_batches(data,0,late_start,int(spec['training']['batch_size'])):
                        model.ingest(begin,end); model.detach()
                torch.cuda.synchronize(); replay_seconds=time.monotonic()-started
                late_clock=clock_at(data,spec,late_start)
                torch.cuda.synchronize(); started=time.monotonic()
                late=train_epoch(model,data,spec,1101,1,optimizer,start=late_start,stop=ntrain,
                                 reset=False,clock=late_clock)
                torch.cuda.synchronize(); late_seconds=time.monotonic()-started
                model.eval(); measured=[]
                for w in windows:
                    with torch.no_grad():
                        for begin,end in val_batches:
                            if begin>=model.cursor and end<=w['start']:
                                model.ingest(begin,end); model.detach()
                    require(model.cursor==w['start'],'Incomplete preceding history for validation probe')
                    before=model.snapshot()
                    warm_clock=clock_at(data,spec,w['start'])
                    warm_rows=w['query_indices'][:2]
                    warm_end=next(b for a,b in w['batches'] if b>int(warm_rows[-1]))
                    evaluate(model,data,spec,'val',start_query=w['start']-ntrain,
                        selected_query_indices=warm_rows,stop_query=warm_end-ntrain,
                        keep=False,feature_source=w['feature_source'],clock=warm_clock)
                    model.restore(before)
                    clock_started=time.monotonic(); clock=clock_at(data,spec,w['start'])
                    clock_seconds=time.monotonic()-clock_started
                    torch.cuda.synchronize(); started=time.monotonic()
                    report,arrays,_=evaluate(model,data,spec,'val',start_query=w['start']-ntrain,
                        selected_query_indices=w['query_indices'],stop_query=w['stop']-ntrain,
                        keep=True,feature_source=w['feature_source'],clock=clock,profile=True)
                    torch.cuda.synchronize(); elapsed=time.monotonic()-started
                    require(model.cursor==w['stop'],'Timed evaluation crossed aligned probe window')
                    profile=dict(report['profile_seconds'])
                    profile['unattributed']=max(0.,elapsed-sum(profile.values()))
                    serial_seconds,compressed_bytes,score_digest=_serialize_probe(arrays,out.parent)
                    profile['output_serialization']=serial_seconds
                    layout=array_layout(arrays,report['candidate_rows'],report['queries'])
                    measured.append({'window':w['window'],'start':w['start'],'stop':w['stop'],
                        'queries':report['queries'],'candidate_rows':report['candidate_rows'],
                        'ingested_events':report['ingested_events'],
                        'evaluation_seconds':elapsed,'profile_seconds':profile,'array_layout':layout,
                        'clock_initialization_seconds':clock_seconds,
                        'sample_compressed_bytes':compressed_bytes,'sample_sha256':score_digest,
                        'serialization_is_in_memory':False,'output_disk_write_timing_included':True,
                        'validation_metrics_released':False,'warmup_excluded':True})
                    del arrays,report,before
                path=out/f'engineering_{host}_{arm}_{repeat+1}.pt'
                torch.cuda.synchronize(); started=time.monotonic()
                with path.open('xb') as handle:
                    torch.save({'state':model.snapshot(),'optimizer':optimizer.state_dict(),
                                'engineering_only':True},handle)
                checkpoint_seconds=time.monotonic()-started
                row={'host':host,'arm':arm,'repeat':repeat+1,'scientific_fit':False,
                    'training_seconds':train_seconds,'training_events':train_stop,'training_updates':train['updates'],
                    'late_training_seconds':late_seconds,'late_training_events':ntrain-late_start,
                    'late_training_updates':late['updates'],'late_training_start':late_start,
                    'history_replay_seconds':replay_seconds,'history_replay_events':late_start,
                    'warmup_events':warm_stop,'warmup_updates':warmup['updates'],
                    'evaluation_windows':measured,'engineering_checkpoint_bytes':path.stat().st_size,
                    'checkpoint_committed_events':model.cursor,'checkpoint_write_seconds':checkpoint_seconds,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
                rows.append(row); write_json(out/f'TIMING_{host}_{arm}_{repeat+1}.json',row)
                print(json.dumps({'event':'scaling_measurement',**row}),flush=True)
                del model,optimizer; torch.cuda.empty_cache()
    samples={split:selected_queries(data,spec,split) for split in ('val','test')}
    def candidate_count(split):
        start=int(data['metadata']['split_bounds'][split][0])
        offsets=data['negatives'][split]['offsets']; indices=samples[split]-start
        return int(len(indices)+np.sum(offsets[indices+1]-offsets[indices]))
    counts={'train_events':ntrain,'val_events':vend-ntrain,'test_events':len(data['src'])-vend,
        'val_scored_queries':len(samples['val']),'test_scored_queries':len(samples['test']),
        'val_candidate_rows':candidate_count('val'),
        'test_candidate_rows':candidate_count('test'),
        'engineering_elapsed_seconds':time.monotonic()-engineering_started,
        'prior_engineering_elapsed_seconds':float(prior_engineering_seconds),
        'data_bytes':sum(p.stat().st_size for p in Path(data_dir).iterdir() if p.is_file()),
        'engineering_metadata_bytes':sum(x['metadata_file_bytes'] for x in metadata_reports),
        'metadata_preparation':metadata_reports,
        'shared_layout':{k:max(x['shared_layout'][k] for x in metadata_reports)
                         for k in metadata_reports[0]['shared_layout']}}
    result=projection(rows,counts,spec)
    result.update({'runtime':runtime,'measurements':rows,'counts':counts,'passed':True,
        'scientific_fits':0,'future_test_scores_used':False,'validation_metrics_not_released':True,
        'query_sampling':sampling_report(data,spec),
        'measurement_window':'Frozen sampled queries inside first/middle/late canonical validation windows; every intervening event ingested, including no-score batches; cold/late training windows; separate warmup',
        'timing_components':'Shared clock construction once, cached metadata access, synchronized forward/transfer, ranking, state update, assembly, compression/write, checkpoint I/O',
        'prediction_disk_io_not_measured':False,
        'projection_does_not_certify_speedup_over_previous_report':True})
    write_json(out/'REPORT.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    for key in ('data','output','spec'): parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--prior-engineering-seconds',type=float,default=0.)
    args=parser.parse_args(); scalability(args.data,args.output,json.loads(args.spec.read_text()),args.prior_engineering_seconds)


if __name__=='__main__':
    main()
