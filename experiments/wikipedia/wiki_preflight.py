"""User-run engineering fixtures. Never invoked by authoring tests."""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import traceback
import numpy as np


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def environment(spec):
    from wiki_models import configure
    torch = configure(1101, int(spec.get('environment', {}).get('threads', 2)))
    require(torch.cuda.is_available(), 'Select a CUDA GPU; no neural work has been reserved by this check')
    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    result = {'python': platform.python_version(), 'numpy': version('numpy'), 'scipy': version('scipy'),
        'pandas':version('pandas'), 'scikit_learn':version('scikit-learn'),
        'torch': torch.__version__, 'torch_geometric': version('torch-geometric'),
        'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
        'threads': torch.get_num_threads(), 'tf32': bool(torch.backends.cuda.matmul.allow_tf32)}
    require(all(result[x] is not None for x in ('numpy','scipy','pandas','scikit_learn','torch_geometric','cuda')),
            'Missing numerical/GPU dependencies')
    allowed = spec.get('environment', {}).get('python_major_minor_allowed', ['3.11','3.12','3.13'])
    require('.'.join(result['python'].split('.')[:2]) in allowed, 'Unsupported Python minor; document an amendment')
    require(result['torch_geometric'] == spec.get('environment', {}).get('torch_geometric','2.7.0'),
            'Install documented torch-geometric without replacing Torch/CUDA')
    return result


def fixture_data():
    """Hand-written bipartite stream, not a scientific generator or dataset."""
    src = np.array([0,1,0,2,1,0,2,2,1,0,1,2], np.int64)
    dst = np.array([3,4,4,5,3,5,3,4,5,3,4,5], np.int64)
    t = np.array([0,0,3600,7200,7200,86400,90000,100000,172800,176400,200000,604800], np.int64)
    msg = (np.arange(len(src)*4).reshape(-1,4)%11).astype(np.float32)/10
    return {'src':src,'dst':dst,'t':t,'msg':msg,
            'metadata':{'num_nodes':7,'message_dim':4,'train_end':8,'val_end':10,
                        'split_bounds':{'train':[0,8],'val':[8,10],'test':[10,12]}}}


def maxdiff(torch, a, b):
    require(a.shape == b.shape, 'Parity tensor shapes differ')
    value = float((a-b).abs().max().detach().cpu()) if a.numel() else 0.
    require(bool(torch.allclose(a,b,atol=2e-6,rtol=2e-5)), f'Engineering parity failed: max abs {value}')
    return value


def sparse_evaluation_fixture(spec):
    """User-run only: selected scoring must preserve full chronological state.

    The handwritten validation stream has a completely unscored middle batch.
    Compare dense scoring, sparse scoring, and sparse shared-metadata scoring
    with the same original batch boundaries and all official-style candidates.
    No scientific source records, fitting or held-out test scores are used.
    """
    import torch
    from wiki_models import make_model
    from wiki_worker import evaluate
    from wiki_resume_fixture import compare_tree
    from wiki_optimization_parity import compare_predictions
    local=copy.deepcopy(spec); local['training']['batch_size']=2
    data=fixture_data()
    data['metadata'].update(train_end=5,val_end=10,
        split_bounds={'train':[0,5],'val':[5,10],'test':[10,12]})
    query=np.arange(5,10,dtype=np.int64); offsets=[0]; dst=[]
    for row in query:
        values=[v for v in (3,4,5,6) if v!=int(data['dst'][row])]
        dst.extend(values);offsets.append(len(dst))
    data['negatives']={'val':{'query_indices':query,'offsets':np.asarray(offsets,np.int64),
        'dst':np.asarray(dst,np.int64)}}
    selected=np.asarray([5,9],np.int64); reports={}
    for host in local['hosts']:
        for arm in local['arms']:
            model=make_model(data,host,arm,1101,local)
            model.train()
            with torch.no_grad():
                model.ingest(0,2);model.detach();model.ingest(2,5);model.detach()
            initial=model.snapshot()
            dense_report,dense,_=evaluate(model,data,local,'val',selected_query_indices=query,stop_query=5)
            dense_state=model.snapshot()
            model.restore(initial)
            sparse_report,sparse,_=evaluate(model,data,local,'val',selected_query_indices=selected,stop_query=5)
            sparse_state=model.snapshot();statistics={'maximum_absolute_difference':0.,'tensors_compared':0}
            compare_tree(torch,sparse_state,dense_state,host+'/'+arm+'/sparse_state',statistics)
            positions=np.searchsorted(dense['query_indices'],selected)
            indices=np.concatenate([np.arange(int(dense['offsets'][j]),int(dense['offsets'][j+1])) for j in positions])
            parity=compare_predictions(torch,torch.as_tensor(dense['logits'][indices]),
                torch.as_tensor(sparse['logits']),sparse['offsets'],host+'/'+arm+'/sparse_scores')
            require(sparse_report['ingested_events']==dense_report['ingested_events']==5 and
                    model.cursor==10 and sparse_report['queries']==2,'Sparse evaluator dropped a history event')
            shared={k:v for k,v in sparse.items() if k not in
                    ('logits','probabilities','mrr_per_query','sigmoid_mrr_per_query')}
            shared['history_stop_hour']=np.repeat(sparse['cutoff_t']//3600,np.diff(sparse['offsets']))
            model.restore(initial)
            shared_report,shared_scores,_=evaluate(model,data,local,'val',selected_query_indices=selected,
                stop_query=5,feature_source=shared)
            shared_parity=compare_predictions(torch,torch.as_tensor(sparse['logits']),
                torch.as_tensor(shared_scores['logits']),shared_scores['offsets'],host+'/'+arm+'/sparse_shared_scores')
            compare_tree(torch,model.snapshot(),sparse_state,host+'/'+arm+'/shared_state',statistics)
            reports[host+'/'+arm]={'passed':True,'dense_queries':5,'scored_queries':2,
                'ingested_events':5,'unscored_middle_batch_preserved':True,
                'score_parity':parity,'shared_feature_parity':shared_parity,'state_parity':statistics,
                'shared_ingested_events':shared_report['ingested_events']}
            del model;torch.cuda.empty_cache()
    return {'passed':True,'checks':reports,'scientific_fits':0,'real_data_used':False,
            'test_queries_scored':0,'scope':'Handwritten sparse-scoring/all-history state and candidate parity'}


def preflight(data_dir, out, spec):
    import torch
    from wiki_models import make_model, HOSTS, ARMS, weights_for, time_bank
    from wiki_worker import write_json
    runtime = environment(spec); started = time.monotonic()
    from wiki_resume_fixture import resume_fixture
    from wiki_optimization_parity import optimization_parity
    data = fixture_data(); checks = {}; hashes = {}; parameters = {}; native_anchors = {}; unavailable_anchors = {}
    source = np.array([0,1,2,0], np.int64); target = np.array([3,4,5,6], np.int64)
    qt = np.array([172800,176400,200000,200000], np.int64)
    p = np.array([[.2,.3,.5],[0,1,0],[1/3]*3,[.8,.1,.1]], np.float64)
    available = np.array([True,True,True,False]); cutoff = 172800
    for host in HOSTS:
        for arm in ARMS:
            model = make_model(data,host,arm,1101,spec)
            key = host+'/'+arm
            hashes[key] = model.parameter_report()['common_initialization_sha256']
            parameters[key] = model.parameter_report()
            empty = model.snapshot(); model.restore(empty)
            require(model.cursor == 0, 'Empty restore cursor differs')
            model.eval()
            with torch.no_grad():
                empty_score = model.score(source,target,qt,p,np.zeros(len(p),bool),0)
                require(bool(torch.isfinite(empty_score).all()), 'All-empty history score nonfinite')
            model.reset_history()
            model.train()
            model.ingest(0,2); model.detach(); model.ingest(2,5); model.detach(); model.ingest(5,8); model.detach()
            nonempty = model.assert_pending_devices()
            if host == 'tgn':
                require(nonempty['nonempty_messages'] > 0, 'Pending-message fixture accidentally empty')
            pending_snapshot = model.snapshot()
            model.restore(pending_snapshot)
            model.eval()
            with torch.no_grad():
                before = model.snapshot()
                a = model.score(source,target,qt,p,available,cutoff)
                b = torch.cat([model.score(source[i:i+1],target[i:i+1],qt[i:i+1],
                                           p[i:i+1],available[i:i+1],cutoff) for i in range(len(source))])
                chunk = maxdiff(torch,a,b)
                order = np.array([3,1,0,2]); inverse = np.argsort(order)
                perm = model.score(source[order],target[order],qt[order],p[order],available[order],cutoff)
                perm_diff = maxdiff(torch,a,perm[inverse])
                require(model.cursor == 8, 'Query changed observation cursor')
                for name, value in before['model'].items():
                    require(torch.equal(model.state_dict()[name].cpu(), value), 'Query changed model/state: '+name)
                snapshot = model.snapshot(); model.reset_history(); model.restore(snapshot)
                restored = model.score(source,target,qt,p,available,cutoff)
                restore_diff = maxdiff(torch,a,restored)
                # Future feature mutation cannot affect a pre-ingestion query.
                old = model.event_msg[8:].clone()
                model.event_msg[8:] = old+10000
                sentinel = model.score(source,target,qt,p,available,cutoff)
                future_diff = maxdiff(torch,a,sentinel)
                model.event_msg[8:] = old
                upstream = model.score(source,target,qt,p,available,cutoff,bypass=True,reference=True)
                ordinary = model.score(source,target,qt,p,available,cutoff,bypass=True)
                native_diff = maxdiff(torch,upstream,ordinary)
                if arm == 'native':
                    native_anchors[host] = ordinary.clone()
                anchor_diff = maxdiff(torch,ordinary,native_anchors[host])
                norm_error = None
                if arm != 'native':
                    encoder = model.memory.time_enc if host == 'tgn' else model.encoder.time_encoder
                    w = weights_for(torch,arm,p,available,torch.float32,model.device)
                    bank = time_bank(torch,encoder,torch.as_tensor(qt,device=model.device),w,model.width)
                    target_norm = (model.width/2)**.5
                    norm_error = float((bank.norm(dim=1)-target_norm).abs().max().cpu())
                    require(norm_error < 2e-5, 'Matched input norm fixture failed')
                    unavailable_score = model.score(source,target,qt,p,np.zeros(len(p),bool),cutoff)
                    if arm == 'raw':
                        unavailable_anchors[host] = unavailable_score.clone()
                    unavailable_difference = maxdiff(torch,unavailable_score,unavailable_anchors[host])
                else:
                    unavailable_difference = None
            checks[key] = {'chunk_max_abs':chunk,'permutation_max_abs':perm_diff,
                'restore_max_abs':restore_diff,'future_feature_sentinel_max_abs':future_diff,
                'native_reference_max_abs':native_diff,'bank_norm_max_abs':norm_error,
                'cross_arm_native_anchor_max_abs':anchor_diff,
                'unavailable_raw_fallback_max_abs':unavailable_difference,
                'nonempty_pending_messages_before_eval':nonempty['nonempty_messages'],
                'empty_restore':True,'all_empty_score_finite':True,'score_does_not_ingest':True}
            # Check finite backpropagation, not the false claim that every
            # allocated parameter must receive a nonzero gradient in one batch.
            model.train(); model.zero_grad(set_to_none=True)
            logits = model.score(source,target,qt,p,available,cutoff)
            torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([1.,0.,1.,0.],device=model.device)).backward()
            require(all(x.grad is None or bool(torch.isfinite(x.grad).all()) for x in model.parameters()),
                    'Nonfinite synthetic fixture gradient')
            require(any(x.grad is not None for x in model.decoder.parameters()), 'Decoder received no gradient')
            if arm != 'native':
                require(model.fusion.weight.grad is not None, 'Modified time fusion received no gradient')
            del model; torch.cuda.empty_cache()
            checks[key]['optimizer_resume'] = resume_fixture(data,host,arm,spec)
        require(len({hashes[host+'/'+arm] for arm in ARMS}) == 1, 'Common initialization differs across arms')
    optimization = optimization_parity(data_dir,out,spec)
    require(optimization.get('passed') is True, 'Engineering optimization parity did not pass')
    sparse_parity=sparse_evaluation_fixture(spec)
    report = {'passed':True,'runtime':runtime,'checks':checks,'parameter_reports':parameters,
        'common_initialization_sha256':hashes,'real_data_used':True,'scientific_fits':0,
        'optimization_parity':optimization,
        'sparse_query_parity':sparse_parity,
        'real_data_scope':'Permitted training history plus six fixed validation queries per arm for old/new parity only; no fitting or test scoring',
        'optimizer_updates':70,'elapsed_seconds':time.monotonic()-started,
        'reference_scope':'Upstream neighbor query/attention or GraphMixer forward on the same local declared histories; queue tie/insertion policies are explicit local adaptations',
        'tolerance':{'atol':2e-6,'rtol':2e-5},
        'scope':'Engineering fixtures; not proof of statistical performance or exact upstream leaderboard reproduction'}
    Path(out).mkdir(parents=True, exist_ok=True); write_json(Path(out)/'REPORT.json',report)
    return report


def main():
    parser=argparse.ArgumentParser()
    for key in ('data','output','spec'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    try:
        preflight(args.data,args.output,json.loads(args.spec.read_text()))
    except Exception as error:
        from wiki_worker import write_json
        args.output.mkdir(parents=True,exist_ok=True)
        write_json(args.output/'PREFLIGHT_FAILURE.json',{
            'passed':False,'error':repr(error),'traceback':traceback.format_exc(),
            'scientific_fits':0,'test_queries_scored':0,'tolerance_changed':False,
            'optimization_report_present':(args.output/'OPTIMIZATION_PARITY.json').is_file(),
            'interpretation':'A failed engineering gate is not a scientific model result; preserve this attempt.'})
        raise


if __name__ == '__main__':
    main()
