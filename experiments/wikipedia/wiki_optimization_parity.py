"""User-run, fail-closed v1.0.0/v1.0.2 engineering parity.

Authoring tests parse this file only. The Colab preflight executes it explicitly.
Real records, when inspected here, are training history and a fixed small
validation prefix only; no model selection, test scoring or scientific fit.
"""
import hashlib
import io
from pathlib import Path
import traceback
import numpy as np


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def ranks(scores,offsets):
    output=[]
    for a,b in zip(offsets[:-1],offsets[1:]):
        row=scores[int(a):int(b)]
        output.append((int(np.sum(row[1:]>row[0])),int(np.sum(row[1:]>=row[0])),
                       int(np.sum(row[1:]==row[0]))))
    return np.asarray(output,dtype=np.int64)


class PredictionParityFailure(RuntimeError):
    """Carry failing score evidence to the user-run preflight output directory."""
    def __init__(self, message, report, reference, amended, offsets):
        super().__init__(message)
        self.report = report
        self.reference = reference
        self.amended = amended
        self.offsets = np.asarray(offsets, dtype=np.int64)


def compare_predictions(torch,old,new,offsets,label):
    require(old.shape==new.shape,label+': score shape differs')
    require(bool(torch.isfinite(old).all() and torch.isfinite(new).all()),label+': nonfinite scores')
    error=float((old-new).abs().max().cpu()) if old.numel() else 0.
    old_array=old.detach().cpu().numpy();new_array=new.detach().cpu().numpy()
    # The second operand is the amended score, exactly as in the existing gate.
    # CPU float64 counts are explanatory; torch.allclose remains the gate itself.
    delta=np.abs(old_array.astype(np.float64)-new_array.astype(np.float64))
    limit=2e-6+2e-5*np.abs(new_array.astype(np.float64))
    violating=np.flatnonzero(delta>limit)
    report={'label':label,'max_abs_logit':error,'score_count':int(old.numel()),
            'floating_tolerance':{'atol':2e-6,'rtol':2e-5},
            'allclose_passed':bool(torch.allclose(old,new,atol=2e-6,rtol=2e-5)),
            'cpu_float64_tolerance_violations':int(len(violating)),
            'first_cpu_float64_violation':int(violating[0]) if len(violating) else None}
    # Tolerance on logits is not a license to change ranking or tie treatment.
    for name,a,b in (('logit',old,new),('sigmoid',old.sigmoid(),new.sigmoid())):
        reference_ranks=ranks(a.detach().cpu().numpy(),offsets)
        amended_ranks=ranks(b.detach().cpu().numpy(),offsets)
        report[name+'_ranks_and_ties_exact']=bool(np.array_equal(reference_ranks,amended_ranks))
        report[name+'_reference_rank_counts']=reference_ranks.tolist()
        report[name+'_amended_rank_counts']=amended_ranks.tolist()
    report['passed']=all(report[key] for key in
        ('allclose_passed','logit_ranks_and_ties_exact','sigmoid_ranks_and_ties_exact'))
    if not report['passed']:
        raise PredictionParityFailure(label+': score/rank parity failed; unchanged gate, evidence retained',
                                      report,old_array.copy(),new_array.copy(),offsets)
    return report


def score(torch,model,src,dst,qt,p,available,cutoff,chunk):
    values=[]
    for start in range(0,len(src),chunk):
        stop=min(start+chunk,len(src))
        values.append(model.score(src[start:stop],dst[start:stop],qt[start:stop],
                                  p[start:stop],available[start:stop],cutoff))
    return torch.cat(values)


def rng_state(torch):
    return {'cpu':torch.get_rng_state().clone(),'cuda':[x.clone() for x in torch.cuda.get_rng_state_all()]}


def restore_rng(torch,value):
    torch.set_rng_state(value['cpu']);torch.cuda.set_rng_state_all(value['cuda'])


def gradient_step(torch,model,optimizer,data,begin,end):
    model.train()
    src=np.concatenate((data['src'][begin:end],data['src'][begin:end]))
    pos=data['dst'][begin:end];neg=3+(pos-3+1)%4
    dst=np.concatenate((pos,neg));qt=np.concatenate((data['t'][begin:end],data['t'][begin:end]))
    p=np.tile(np.array([.2,.3,.5]),(len(src),1));available=np.full(len(src),begin>0,bool)
    optimizer.zero_grad(set_to_none=True)
    logits=model.score(src,dst,qt,p,available,int(qt[0]));n=end-begin
    loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits[:n],torch.ones_like(logits[:n]))+
          torch.nn.functional.binary_cross_entropy_with_logits(logits[n:],torch.zeros_like(logits[n:])))
    model.ingest(begin,end);loss.backward()
    gradient={name:None if parameter.grad is None else parameter.grad.detach().cpu().clone()
              for name,parameter in model.named_parameters()}
    optimizer.step();model.detach()
    return float(loss.detach().cpu()),gradient


def synthetic_host_arm(torch,data,host,arm,spec):
    from wiki_models_v100 import make_model as old_make
    from wiki_models import make_model as new_make,cpu_tree,parameter_hash
    from wiki_resume_fixture import compare_tree
    old,new=old_make(data,host,arm,771103,spec),new_make(data,host,arm,771103,spec)
    require(parameter_hash(old)==parameter_hash(new),'Optimization changed initialized parameters')
    optimizers=[torch.optim.Adam(model.parameters(),lr=float(spec['training']['lr'])) for model in (old,new)]
    statistics={'maximum_absolute_difference':0.,'tensors_compared':0}
    steps=[]
    for begin,end in ((0,5),(5,8)):
        random=rng_state(torch)
        a,ga=gradient_step(torch,old,optimizers[0],data,begin,end)
        after_old=rng_state(torch)
        restore_rng(torch,random)
        b,gb=gradient_step(torch,new,optimizers[1],data,begin,end)
        compare_tree(torch,gb,ga,host+'/'+arm+'/gradients',statistics)
        compare_tree(torch,new.snapshot(),old.snapshot(),host+'/'+arm+'/worker_state',statistics)
        compare_tree(torch,cpu_tree(optimizers[1].state_dict()),cpu_tree(optimizers[0].state_dict()),
                     host+'/'+arm+'/Adam',statistics)
        compare_tree(torch,rng_state(torch),after_old,host+'/'+arm+'/RNG',statistics)
        require(abs(a-b)<=2e-6+2e-5*abs(a),'Optimization changed synthetic update loss')
        steps.append({'begin':begin,'end':end,'reference_loss':a,'optimized_loss':b})
    pending=new.assert_pending_devices()['nonempty_messages']
    require(host!='tgn' or pending>0,'Optimization fixture pending queue unexpectedly empty')
    # Preserve actual nonempty queued state through a serialization round trip.
    buffer=io.BytesIO();torch.save(new.snapshot(),buffer);serialized=buffer.getvalue()
    restored=torch.load(io.BytesIO(serialized),map_location='cpu',weights_only=False)
    new.reset_history();new.restore(restored)
    compare_tree(torch,new.snapshot(),old.snapshot(),host+'/'+arm+'/serialized_pending',statistics)
    old.eval();new.eval()
    src=np.repeat(np.array([0,1,2,0],np.int64),4)
    dst=np.tile(np.array([3,4,5,6],np.int64),4)
    qt=np.repeat(np.array([172800,176400,200000,200000],np.int64),4)
    p=np.tile(np.array([[.2,.3,.5],[.5,.3,.2],[0.,1.,0.],[1/3]*3]),(4,1))
    available=np.ones(len(src),bool);available[3::4]=False
    offsets=np.arange(0,len(src)+1,4,dtype=np.int64);cutoff=int(qt.min())
    tests={}
    with torch.no_grad():
        old_state=old.snapshot();new_state=new.snapshot()
        reference=score(torch,old,src,dst,qt,p,available,cutoff,512)
        for chunk in (512,7,3,1):
            optimized=score(torch,new,src,dst,qt,p,available,cutoff,chunk)
            tests['chunk_'+str(chunk)]=compare_predictions(torch,reference,optimized,offsets,host+'/'+arm+'/chunk')
        permutation=np.array([15,0,8,4,11,3,12,5,9,7,13,1,14,6,10,2]);inverse=np.argsort(permutation)
        perm=score(torch,new,src[permutation],dst[permutation],qt[permutation],p[permutation],
                   available[permutation],cutoff,3)[inverse]
        tests['permutation']=compare_predictions(torch,reference,perm,offsets,host+'/'+arm+'/permutation')
        # Keep the candidate identities, query dates and committed state fixed,
        # and deliberately DO NOT clear or restore the warmed evaluation cache.
        # A changed posterior or unavailable fallback must not reuse an encoding
        # whose conditioning belongs to a previous candidate-history explanation.
        changed_masses=np.roll(p,1,axis=1).copy()
        changed_available=np.logical_not(available)
        tests['warmed_cache_changed_masses']=compare_predictions(torch,
            score(torch,old,src,dst,qt,changed_masses,available,cutoff,512),
            score(torch,new,src,dst,qt,changed_masses,available,cutoff,512),offsets,
            host+'/'+arm+'/warmed_cache_changed_masses')
        tests['warmed_cache_changed_availability']=compare_predictions(torch,
            score(torch,old,src,dst,qt,p,changed_available,cutoff,512),
            score(torch,new,src,dst,qt,p,changed_available,cutoff,512),offsets,
            host+'/'+arm+'/warmed_cache_changed_availability')
        tests['warmed_cache_original_conditioning_again']=compare_predictions(torch,reference,
            score(torch,new,src,dst,qt,p,available,cutoff,512),offsets,
            host+'/'+arm+'/warmed_cache_original_conditioning_again')
        compare_tree(torch,new.snapshot(),new_state,host+'/'+arm+'/query_purity',statistics)
        compare_tree(torch,old.snapshot(),old_state,host+'/'+arm+'/reference_query_purity',statistics)
        # Parameter and fixed-input edits must invalidate cached embeddings. These
        # disposable engineering edits never enter a scientific fit/checkpoint.
        for model in (old,new):
            first=next(parameter for parameter in model.encoder.parameters() if parameter.requires_grad)
            first.view(-1)[0].add_(.01)
        tests['parameter_change']=compare_predictions(torch,
            score(torch,old,src,dst,qt,p,available,cutoff,512),
            score(torch,new,src,dst,qt,p,available,cutoff,512),offsets,host+'/'+arm+'/parameter_change')
        if host=='graphmixer':
            for model in (old,new):model.node_features[0,0].add_(.125)
            tests['fixed_feature_change']=compare_predictions(torch,
                score(torch,old,src,dst,qt,p,available,cutoff,512),
                score(torch,new,src,dst,qt,p,available,cutoff,512),offsets,host+'/'+arm+'/fixed_feature_change')
        old.restore(old_state);new.restore(new_state)
        tests['checkpoint_restore']=compare_predictions(torch,reference,
            score(torch,new,src,dst,qt,p,available,cutoff,512),offsets,host+'/'+arm+'/checkpoint_restore')
        # Committed history changes, including pending messages, invalidate all
        # learned-output caches before the next query.
        for model in (old,new):model.ingest(8,10);model.detach()
        later=np.full(len(src),200000,np.int64)
        tests['after_ingestion']=compare_predictions(torch,
            score(torch,old,src,dst,later,p,available,200000,512),
            score(torch,new,src,dst,later,p,available,200000,512),offsets,host+'/'+arm+'/after_ingestion')
        compare_tree(torch,new.snapshot(),old.snapshot(),host+'/'+arm+'/after_ingestion_state',statistics)
        for model in (old,new):model.reset_history()
        tests['all_empty']=compare_predictions(torch,
            score(torch,old,src,dst,qt,p,np.zeros(len(src),bool),0,512),
            score(torch,new,src,dst,qt,p,np.zeros(len(src),bool),0,512),offsets,host+'/'+arm+'/all_empty')
    result={'passed':True,'steps':steps,'optimizer_updates':4,'state_and_gradient_comparison':statistics,
            'predictions':tests,'pending_messages_at_serialization':pending,
            'serialized_sha256':hashlib.sha256(serialized).hexdigest(),
            'scope':'Handwritten synthetic fixture; identical architecture, parameters, dropout schedule and Adam transitions'}
    del old,new,optimizers;torch.cuda.empty_cache()
    return result


def real_validation_parity(torch,data,host,arm,spec):
    from wiki_models_v100 import make_model as old_make
    from wiki_models import make_model as new_make
    from wiki_worker import clock_at
    from wiki_data import iter_batches
    from wiki_resume_fixture import compare_tree
    old,new=old_make(data,host,arm,771104,spec),new_make(data,host,arm,771104,spec)
    ntrain=int(data['metadata']['train_end']);stop=int(data['metadata']['val_end'])
    with torch.no_grad():
        for model in (old,new):
            model.train();model.reset_history()
            for begin,end in iter_batches(data,0,ntrain,int(spec['training']['batch_size'])):
                model.ingest(begin,end);model.detach()
            model.eval()
        clock=clock_at(data,spec,ntrain);negative=data['negatives']['val'];reports=[]
        state_stats={'maximum_absolute_difference':0.,'tensors_compared':0}
        for batch_number,(begin,end) in enumerate(iter_batches(data,ntrain,stop,int(spec['training']['batch_size']))):
            if batch_number>=2:break
            sources=[];destinations=[];times=[];offsets=[0]
            for row in range(begin,min(begin+3,end)):
                k=row-ntrain;a,b=map(int,negative['offsets'][k:k+2])
                candidate=np.concatenate(([data['dst'][row]],negative['dst'][a:b]))
                destinations.append(candidate);sources.append(np.full(len(candidate),data['src'][row],np.int64))
                times.append(np.full(len(candidate),data['t'][row],np.int64));offsets.append(offsets[-1]+len(candidate))
            src,dst,qt=map(np.concatenate,(sources,destinations,times));cutoff=int(data['t'][begin])
            features=clock.features(src,dst,qt,cutoff)
            compare_tree(torch,new.snapshot(),old.snapshot(),
                         host+'/'+arm+'/before_real_validation_window_'+str(batch_number),state_stats)
            reference=score(torch,old,src,dst,qt,features['masses'],features['available'],cutoff,512)
            optimized=score(torch,new,src,dst,qt,features['masses'],features['available'],cutoff,512)
            report=compare_predictions(torch,reference,optimized,np.asarray(offsets),host+'/'+arm+'/real_validation')
            report.update({'batch_start':begin,'batch_stop':end,'queries':len(offsets)-1,'candidate_rows':len(src)})
            reports.append(report)
            for model in (old,new):model.ingest(begin,end);model.detach()
            clock.observe(data['src'][begin:end],data['dst'][begin:end],data['t'][begin:end])
        compare_tree(torch,new.snapshot(),old.snapshot(),host+'/'+arm+'/real_validation_state',state_stats)
    result={'passed':True,'windows':reports,'state_comparison':state_stats,'optimizer_updates':0,
            'test_queries_scored':0,'training_history_events':ntrain,
            'scope':'Random fixed initial weights; full permitted training history and six fixed validation queries, all official candidates'}
    del old,new;torch.cuda.empty_cache()
    return result


def optimization_parity(data_dir,out,spec):
    import torch
    from wiki_preflight import fixture_data
    from wiki_models import HOSTS,ARMS,OPTIMIZATION_POLICY
    from wiki_worker import write_json
    from wiki_data import load_data
    fixture=fixture_data();data=load_data(data_dir);checks={}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    active=None
    try:
        for host in HOSTS:
            for arm in ARMS:
                key=host+'/'+arm;checks[key]={}
                active={'host':host,'arm':arm,'stage':'synthetic'}
                checks[key]['synthetic']=synthetic_host_arm(torch,fixture,host,arm,spec)
                active={'host':host,'arm':arm,'stage':'validation'}
                checks[key]['validation']=real_validation_parity(torch,data,host,arm,spec)
    except Exception as error:
        failure={'passed':False,'policy':OPTIMIZATION_POLICY,'checks':checks,
                 'active_comparison':active,'error':repr(error),'traceback':traceback.format_exc(),
                 'scientific_fits':0,'test_queries_scored':0,
                 'floating_tolerance':{'atol':2e-6,'rtol':2e-5},
                 'reference_file':'wiki_models_v100.py','tolerance_changed':False}
        if isinstance(error,PredictionParityFailure):
            score_path=out/'FAILED_PARITY_SCORES.npz'
            np.savez_compressed(score_path,reference_logits=error.reference,
                                amended_logits=error.amended,offsets=error.offsets)
            failure['failed_prediction_comparison']=error.report
            failure['failed_score_file']=score_path.name
            failure['failed_score_sha256']=hashlib.sha256(score_path.read_bytes()).hexdigest()
        write_json(out/'OPTIMIZATION_PARITY.json',failure)
        raise
    report={'passed':True,'policy':OPTIMIZATION_POLICY,'checks':checks,'optimizer_updates':40,
            'scientific_fits':0,'test_queries_scored':0,'real_validation_queries_per_arm':6,
            'native_tgn_execution_path':'uncached_direct_in_training_and_evaluation',
            'reference_file':'wiki_models_v100.py','floating_tolerance':{'atol':2e-6,'rtol':2e-5},
            'rank_and_tie_rule':'Exact optimistic and pessimistic counts, both raw logits and sigmoid scores; no automatic relaxation'}
    write_json(out/'OPTIMIZATION_PARITY.json',report)
    return report
