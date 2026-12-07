"""User-run Wikipedia neural adapters; importing this module does not import Torch.

The upstream TGN and GraphMixer blocks are preserved. Data access, stable message
ties, last-K history selection, and candidate-conditioned time banks are local.
This is not a claim to reproduce a published model's tuned leaderboard score.
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib
import math
import sys
import numpy as np

ARMS = ('native', 'raw', 'hard', 'equal', 'soft')
HOSTS = ('tgn', 'graphmixer')
ROOT = Path(__file__).resolve().parent
HISTORY_POLICY = 'wiki_stable_last_canonical_message_last_K_events_v1'
OPTIMIZATION_POLICY = 'wiki_uncached_native_tgn_dense_fixed_context_v1_0_2'


def endpoint_keys(node_ids, query_times, masses, available, arm):
    """Exact memoization keys, not approximate clustering or quantization.

    Integers retain int64 identity. Native/raw ignore masses; equal distinguishes
    the explicitly unavailable raw fallback. Hard and soft preserve every bit of
    the supplied float64 mass vector. Over-distinguishing equal effective weights
    costs reuse but cannot change the model. No cache is used for learned outputs
    in training or with autograd enabled.
    """
    node_ids, query_times = np.asarray(node_ids,np.int64), np.asarray(query_times,np.int64)
    p, a = np.asarray(masses,np.float64), np.asarray(available,bool)
    require(node_ids.shape == query_times.shape == a.shape and p.shape == (len(a),3),
            'Endpoint memoization identity shape differs')
    if arm != 'native':
        require(np.isfinite(p).all() and np.all(p>=-1e-12) and np.all(p<=1+1e-12)
                and np.allclose(p.sum(1),1.,atol=1e-12,rtol=0),
                'Invalid period masses cannot be hidden by an evaluation cache hit')
    result = []
    for node, when, probability, exists in zip(node_ids,query_times,p,a):
        if arm in ('native','raw'):
            evidence = b''
        elif not exists:
            evidence = b'raw_fallback'
        elif arm == 'equal':
            evidence = b'equal'
        else:
            evidence = probability.tobytes()
        result.append((int(node),int(when),evidence))
    return result


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def imports():
    import torch
    for folder in ('vendor_tgb', 'vendor_tgm'):
        path = str(ROOT/folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    from modules.memory_module import TGNMemory
    from modules.emb_module import GraphAttentionEmbedding
    from modules.msg_func import IdentityMessage
    from modules.neighbor_loader import LastNeighborLoader
    from modules.decoder import LinkPredictor
    from tgm.nn import LinkPredictor as MixerDecoder
    from graphmixer_reference import GraphMixerEncoder
    require(Path(importlib.import_module('modules.memory_module').__file__).resolve() ==
            ROOT/'vendor_tgb/modules/memory_module.py', 'TGN namespace collision')
    require(Path(importlib.import_module('tgm.nn.decoder.linkproppred').__file__).resolve() ==
            ROOT/'vendor_tgm/tgm/nn/decoder/linkproppred.py', 'GraphMixer namespace collision')
    return SimpleNamespace(torch=torch, TGNMemory=TGNMemory,
        GraphAttentionEmbedding=GraphAttentionEmbedding, IdentityMessage=IdentityMessage,
        TGNDecoder=LinkPredictor, LastNeighborLoader=LastNeighborLoader,
        MixerDecoder=MixerDecoder, GraphMixerEncoder=GraphMixerEncoder)


def configure(seed, threads=2):
    import os
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def device_tree(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: device_tree(v, device) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(device_tree(v, device) for v in value)
    return value


def parameter_hash(model, common=False):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        if common and name.startswith('fusion.'):
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def weights_for(torch, arm, masses, available, dtype, device):
    p = torch.as_tensor(masses, device=device, dtype=torch.float64)
    require(p.ndim == 2 and p.shape[1] == 3 and bool(torch.isfinite(p).all()), 'Invalid period masses')
    require(bool((p >= -1e-12).all() and (p <= 1+1e-12).all()) and
            bool(torch.allclose(p.sum(1), torch.ones_like(p[:, 0]), atol=1e-12, rtol=0)),
            'Period masses not on probability simplex')
    p = p.clamp(0, 1); p = p/p.sum(1, keepdim=True)
    if arm == 'raw':
        w = torch.zeros_like(p); w[:, 0] = 1
    elif arm == 'hard':
        w = torch.nn.functional.one_hot(p.argmax(1), 3).to(p.dtype)
    elif arm == 'equal':
        w = torch.ones_like(p)/math.sqrt(3)
    elif arm == 'soft':
        w = p/p.norm(dim=1, keepdim=True)
    else:
        raise ValueError(arm)
    available = torch.as_tensor(available, device=device, dtype=torch.bool)
    require(available.shape == (len(p),), 'Availability alignment differs')
    fallback = torch.zeros_like(w); fallback[:, 0] = 1
    return torch.where(available[:, None], w, fallback).to(dtype)


def time_bank(torch, encoder, lag_seconds, weights, width):
    """Raw/daily/weekly blocks all have sqrt(width/2) norm before fusion."""
    raw = encoder(lag_seconds.to(weights.dtype))
    norm = raw.norm(dim=-1, keepdim=True)
    require(bool(torch.isfinite(raw).all()) and bool((norm > 1e-8).all()),
            'Degenerate or nonfinite raw time encoding; stop rather than change normalization')
    raw = raw/norm*math.sqrt(width/2)
    blocks = [raw]
    for period in (86400, 604800):
        theta = lag_seconds.remainder(period).to(raw.dtype)*(2*math.pi/period)
        blocks.append(torch.stack((theta.cos(), theta.sin()), -1).repeat(1, width//2))
    return torch.cat([b*weights[:, i:i+1] for i, b in enumerate(blocks)], -1)


def make_model(data, host, arm, seed, spec, device='cuda'):
    require(host in HOSTS and arm in ARMS, 'Unknown neural unit')
    torch = configure(seed, spec.get('environment', {}).get('threads', 2))
    up = imports()
    cfg = spec.get('model', {})
    width = int(cfg.get('time_dim', 100)); hidden = int(cfg.get('embedding_dim', 100))
    tokens = int(cfg.get('neighbors', 20)); dropout = float(cfg.get('dropout', .1))
    context_events = int(cfg.get('context_events', 2000))
    meta = data.get('metadata', data.get('meta'))
    nodes = int(meta['num_nodes']); msgdim = int(meta.get('message_dim', data['msg'].shape[1]))
    require(width % 2 == hidden % 2 == 0, 'Even phase/attention dimensions required')

    class StableLast(torch.nn.Module):
        def forward(self, msg, index, t, dim_size):
            result = msg.new_zeros((dim_size, msg.shape[-1]))
            if not len(t):
                return result
            # Stable time sort, then stable target grouping. Last canonical row
            # at maximum timestamp wins, not a GPU scatter's unspecified tie.
            order = torch.argsort(t, stable=True)
            order = order[torch.argsort(index[order], stable=True)]
            grouped = index[order]
            last = torch.ones(len(order), dtype=torch.bool, device=index.device)
            last[:-1] = grouped[:-1] != grouped[1:]
            chosen = order[last]; result[index[chosen]] = msg[chosen]
            return result

    class StableMemory(up.TGNMemory):
        def _update_msg_store(self, src, dst, t, raw_msg, msg_store):
            n_id, perm = src.sort(stable=True)
            n_id, count = n_id.unique_consecutive(return_counts=True)
            for node, positions in zip(n_id.tolist(), perm.split(count.tolist())):
                msg_store[node] = (src[positions], dst[positions], t[positions], raw_msg[positions])

        def reset_state(self):
            super().reset_state(); self._assoc.zero_()

    class LogitDecoder(up.TGNDecoder):
        def forward(self, source, target):
            return self.lin_final((self.lin_src(source)+self.lin_dst(target)).relu()).reshape(-1)

    class WikipediaModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.host, self.arm, self.width = host, arm, width
            if host == 'tgn':
                self.memory = StableMemory(nodes, msgdim, hidden, width,
                                           up.IdentityMessage(msgdim, hidden, width), StableLast())
                self.encoder = up.GraphAttentionEmbedding(hidden, hidden, msgdim, self.memory.time_enc)
                self.encoder.conv.dropout = dropout
                self.decoder = LogitDecoder(hidden)
            else:
                self.encoder = up.GraphMixerEncoder(time_dim=width, embed_dim=hidden, num_tokens=tokens,
                    node_dim=hidden, edge_dim=msgdim, num_layers=int(cfg.get('mixer_layers', 2)), dropout=dropout)
                self.decoder = up.MixerDecoder(node_dim=hidden)
                generator = torch.Generator().manual_seed(int(cfg.get('node_feature_seed', 721943)))
                self.register_buffer('node_features', torch.randn(nodes, hidden, generator=generator))
            # Common modules are constructed first to pair their initialization.
            paired_rng = torch.get_rng_state()
            self.fusion = None if arm == 'native' else torch.nn.Linear(4*width, width)
            if self.fusion is not None:
                with torch.no_grad():
                    self.fusion.weight.copy_(torch.cat([torch.eye(width)*.25]*4, 1))
                    self.fusion.bias.zero_()
            torch.set_rng_state(paired_rng)
            self.register_buffer('neighbor_eid', torch.full((nodes, tokens), -1, dtype=torch.long))
            self.register_buffer('neighbor_id', torch.zeros((nodes, tokens), dtype=torch.long))
            self.to(device)
            # Source arrays are immutable, not duplicated in checkpoints.
            self.event_t = torch.as_tensor(data['t'], device=device, dtype=torch.long)
            self.event_msg = torch.as_tensor(data['msg'], device=device, dtype=torch.float32)
            self.reset_history()

        @property
        def device(self):
            return next(self.parameters()).device

        def reset_history(self):
            if host == 'tgn':
                self.memory.detach(); self.memory.reset_state()
            self.neighbor_eid.fill_(-1); self.neighbor_id.zero_()
            self.cursor = 0
            self.incident = [[] for _ in range(nodes)]
            self._invalidate_execution_caches()
            if host == 'tgn':
                self.assert_pending_devices()

        def assert_pending_devices(self):
            if host != 'tgn':
                return {'nonempty_messages': 0}
            count = 0
            for name in ('msg_s_store', 'msg_d_store'):
                store = getattr(self.memory, name)
                require(set(store) == set(range(nodes)), 'Pending node coverage differs')
                for entry in store.values():
                    require(all(v.device == self.device for v in entry), 'Pending-message device mismatch')
                    count += int(entry[0].numel())
            return {'nonempty_messages': count}

        def _invalidate_execution_caches(self):
            # Ordinary attributes, deliberately absent from state_dict and
            # snapshots: no semantic state or learned parameter is changed.
            self._context_stamp = None
            self._context_table = None
            self._context_valid = None
            self._eval_stamp = None
            self._native_eval_table = None
            self._native_eval_valid = None
            self._mixer_eval_keys = {}
            self._mixer_eval_table = None
            self._mixer_eval_count = 0

        def _apply(self, fn, recurse=True):
            self._invalidate_execution_caches()
            value = super()._apply(fn,recurse=recurse)
            # The immutable source arrays are not checkpoint buffers, but must
            # follow an explicit model device/dtype move after construction.
            for name in ('event_t','event_msg'):
                if hasattr(self,name):
                    setattr(self,name,fn(getattr(self,name)))
            return value

        def load_state_dict(self, state_dict, strict=True, **kwargs):
            self._invalidate_execution_caches()
            return super().load_state_dict(state_dict,strict=strict,**kwargs)

        def train(self, mode=True):
            self._invalidate_execution_caches()
            return super().train(mode)

        def _evaluation_stamp(self, cutoff):
            # Version counters invalidate reuse after a parameter edit/load or
            # a history/input-buffer mutation, even without a new cursor.
            return (self.cursor,int(cutoff),str(self.device),next(self.parameters()).dtype,
                    tuple((n,p._version,p.data_ptr()) for n,p in self.named_parameters()),
                    tuple((n,b._version,b.data_ptr()) for n,b in self.named_buffers() if not n.endswith('._assoc')),
                    self.event_t._version,self.event_msg._version)

        def _prepare_eval_cache(self, cutoff):
            stamp = self._evaluation_stamp(cutoff)
            if stamp != self._eval_stamp:
                self._eval_stamp = stamp
                self._native_eval_table = None; self._native_eval_valid = None
                self._mixer_eval_keys = {}; self._mixer_eval_table = None; self._mixer_eval_count = 0

        def ingest(self, begin, end):
            require(int(begin) == self.cursor and int(end) >= int(begin), 'Noncontiguous event ingestion')
            if end == begin:
                return
            sl = slice(begin, end)
            src = torch.as_tensor(data['src'][sl], device=self.device, dtype=torch.long)
            dst = torch.as_tensor(data['dst'][sl], device=self.device, dtype=torch.long)
            if host == 'tgn':
                self.memory.update_state(src, dst, self.event_t[sl], self.event_msg[sl])
            touched = set()
            for eid in range(begin, end):
                a, b = int(data['src'][eid]), int(data['dst'][eid])
                self.incident[a].append(eid); touched.add(a)
                if b != a:
                    self.incident[b].append(eid); touched.add(b)
            if touched:
                active = sorted(touched)
                eids = np.full((len(active), tokens), -1, dtype=np.int64)
                nbrs = np.zeros_like(eids)
                for row, node in enumerate(active):
                    chosen = self.incident[node][-tokens:][::-1]
                    eids[row, :len(chosen)] = chosen
                    if chosen:
                        nbrs[row, :len(chosen)] = np.where(data['src'][chosen] == node,
                                                         data['dst'][chosen], data['src'][chosen])
                ai = torch.as_tensor(active, device=self.device)
                self.neighbor_eid[ai] = torch.as_tensor(eids, device=self.device)
                self.neighbor_id[ai] = torch.as_tensor(nbrs, device=self.device)
            self.cursor = int(end)
            self._invalidate_execution_caches()

        def detach(self):
            if host == 'tgn':
                self.memory.detach()

        @contextmanager
        def scratch(self):
            saved = self.memory._assoc.clone() if host == 'tgn' else None
            try:
                yield
            finally:
                if saved is not None:
                    self.memory._assoc.copy_(saved)

        def _native_tgn_embeddings(self, endpoints):
            eids = self.neighbor_eid[endpoints]; valid = eids >= 0
            nbr = self.neighbor_id[endpoints][valid]
            target = endpoints[:, None].expand_as(eids)[valid]
            ids = torch.cat((endpoints, nbr)).unique()
            edge = torch.stack((torch.searchsorted(ids, nbr), torch.searchsorted(ids, target)))
            selected = eids[valid]
            require(not len(selected) or bool((selected < self.cursor).all()), 'Uncommitted event selected')
            memory, last = self.memory(ids)
            z = self.encoder(memory, last, edge, self.event_t[selected], self.event_msg[selected])
            return z[torch.searchsorted(ids,endpoints.contiguous())]

        def _native_tgn_direct(self,src,dst):
            # Preserve the original gather graph in BOTH training and evaluation,
            # including its operation order. No native-TGN learned-output cache.
            endpoints = torch.cat((src,dst)).unique()
            eids = self.neighbor_eid[endpoints];valid=eids>=0
            nbr = self.neighbor_id[endpoints][valid]
            target = endpoints[:,None].expand_as(eids)[valid]
            ids = torch.cat((endpoints,nbr)).unique()
            edge = torch.stack((torch.searchsorted(ids,nbr),torch.searchsorted(ids,target)))
            selected = eids[valid]
            require(not len(selected) or bool((selected<self.cursor).all()),'Uncommitted event selected')
            memory,last = self.memory(ids)
            z = self.encoder(memory,last,edge,self.event_t[selected],self.event_msg[selected])
            return self.decoder(z[torch.searchsorted(ids,src.contiguous())],
                                z[torch.searchsorted(ids,dst.contiguous())])

        def _native_tgn(self, src, dst, cutoff=None):
            # The saved native-cache diagnostic isolates score-preservation
            # failure to cross-chunk endpoint reuse. Retain the cutoff argument
            # for the common interface, but always use original uncached scoring.
            # GraphMixer and modified-arm paths are intentionally untouched.
            return self._native_tgn_direct(src,dst)

        def _native_tgn_reference(self, src, dst):
            # Use the preserved upstream loader query and embedding forward on
            # the SAME declared history. This checks adapter tensor plumbing;
            # it does not claim the changed tie/insertion policy is upstream.
            loader = up.LastNeighborLoader(nodes,tokens,device=self.device)
            loader.e_id.copy_(self.neighbor_eid); loader.neighbors.copy_(self.neighbor_id)
            loader.cur_e_id = self.cursor
            ids, edge, selected = loader(torch.cat((src,dst)).unique())
            memory,last = self.memory(ids)
            z = self.encoder(memory,last,edge,self.event_t[selected],self.event_msg[selected])
            return self.decoder(z[torch.searchsorted(ids,src.contiguous())],
                                z[torch.searchsorted(ids,dst.contiguous())])

        def _query_tgn(self, src, dst, qt, masses, available, cutoff):
            count = len(src); endpoints = torch.stack((src, dst), 1)
            eids = self.neighbor_eid[endpoints]; valid = eids >= 0
            nbr = torch.where(valid, self.neighbor_id[endpoints], torch.zeros_like(eids))
            slot_ids = torch.cat((endpoints, nbr.reshape(count, -1)), 1)
            slots = slot_ids.shape[1]; unique = slot_ids.flatten().unique()
            memory, _ = self.memory(unique)
            x = memory[torch.searchsorted(unique, slot_ids.flatten())]
            graph, end, k = valid.nonzero(as_tuple=True)
            selected = eids[graph, end, k]
            require(not len(selected) or bool((selected < self.cursor).all()), 'Uncommitted event selected')
            source_slot = graph*slots+2+end*tokens+k; target_slot = graph*slots+end
            edge = torch.stack((source_slot, target_slot))
            ht = self.event_t[selected]
            require(not len(ht) or bool((ht < cutoff).all()), 'Future or same-timestamp neighbor exposure')
            weights = weights_for(torch, arm, masses, available, x.dtype, self.device)[graph]
            bank = time_bank(torch, self.memory.time_enc, qt[graph]-ht, weights, width)
            common = self.memory.time_enc((cutoff-ht).to(x.dtype))
            encoded = self.fusion(torch.cat((common, bank), 1))
            z = self.encoder.conv(x, edge, torch.cat((encoded, self.event_msg[selected]), 1))
            roots = torch.arange(count, device=self.device)*slots
            return self.decoder(z[roots], z[roots+1])

        def _node_context(self, ids, cutoff, reference=False):
            # Only fixed node input means are cached. Never learned embeddings.
            require(not self.node_features.requires_grad, 'Fixed-input context reuse requires nontrainable node features')
            stamp = (self.cursor, int(cutoff), self.node_features._version,
                     self.node_features.data_ptr(), str(self.device))
            if stamp != self._context_stamp:
                self._context_stamp = stamp
                self._context_table = self.node_features.new_zeros((nodes,hidden))
                self._context_valid = np.zeros(nodes,dtype=bool)
            # Only missing UNIQUE nodes incur a Python loop. Its mean operation
            # and occurrence order are the exact old arithmetic, not a scatter
            # reduction with a different summation order.
            requested = ids.detach().cpu().numpy()
            unique = np.unique(requested)
            missing = unique if reference else unique[~self._context_valid[unique]]
            for node in missing.tolist():
                if reference or not self._context_valid[node]:
                    indices = np.asarray(self.incident[node], np.int64)
                    if len(indices):
                        indices = indices[indices >= max(0, self.cursor-context_events)]
                    if len(indices):
                        other = np.where(data['src'][indices] == node, data['dst'][indices], data['src'][indices])
                        value = self.node_features[torch.as_tensor(other, device=self.device)].mean(0)
                    else:
                        value = self.node_features.new_zeros(hidden)
                    self._context_table[node] = value
                    self._context_valid[node] = True
            # One batched gather/add replaces one indexing/add kernel for every
            # candidate occurrence. Node features are fixed nontrainable inputs.
            return self._context_table[ids]+self.node_features[ids]

        def _mixer_batch(self, src, dst, qt, cutoff):
            ids = torch.cat((src, dst)); times = torch.cat((qt, qt))
            return self._mixer_inputs(ids,times,cutoff)

        def _mixer_inputs(self, ids, times, cutoff):
            # Upstream recent-token order is chronological, left padded.
            eids = self.neighbor_eid[ids].flip(1); valid = eids >= 0
            safe = eids.clamp_min(0)
            ht = torch.where(valid, self.event_t[safe], torch.zeros_like(safe))
            msg = torch.where(valid[..., None], self.event_msg[safe], torch.zeros_like(self.event_msg[safe]))
            require(not bool(valid.any()) or bool((eids[valid] < self.cursor).all()), 'Uncommitted mixer event')
            require(not bool(valid.any()) or bool((ht[valid] < cutoff).all()), 'Mixer history crossed cutoff')
            return ids, times, valid, ht, msg

        def _mixer_endpoint_embeddings(self, ids, times, masses, available, cutoff, effective_arm):
            ids,times,valid,ht,msg = self._mixer_inputs(ids,times,cutoff)
            lag = times[:,None]-ht
            if effective_arm == 'native':
                encoded = self.encoder.time_encoder(lag)
            else:
                weights = weights_for(torch,effective_arm,masses,available,msg.dtype,self.device)
                weights = weights[:,None,:].expand(-1,tokens,-1).reshape(-1,3)
                safe_lag = torch.where(valid,lag,torch.zeros_like(lag))
                bank = time_bank(torch,self.encoder.time_encoder,safe_lag.flatten(),weights,width)
                age = torch.where(valid,cutoff-ht,torch.zeros_like(ht))
                common = self.encoder.time_encoder(age)
                encoded = self.fusion(torch.cat((common,bank.reshape(len(ids),tokens,3*width)),-1))
                encoded = torch.where(valid[...,None],encoded,torch.zeros_like(encoded))
            z_link = self.encoder.projection_layer(torch.cat((msg,encoded),-1))
            for mixer in self.encoder.mlp_mixers:
                z_link = mixer(z_link)
            z_link = (z_link*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp(min=1)
            return self.encoder.output_layer(torch.cat((z_link,self._node_context(ids,cutoff)),1))

        def _mixer_eval(self, src, dst, qt, masses, available, cutoff, bypass):
            require(not self.training and not torch.is_grad_enabled(), 'Learned embedding reuse is evaluation-only')
            self._prepare_eval_cache(cutoff)
            effective_arm = 'native' if bypass else arm
            ids = torch.cat((src,dst)); times = torch.cat((qt,qt))
            p = np.concatenate((np.asarray(masses,np.float64),np.asarray(masses,np.float64)),axis=0)
            a = np.concatenate((np.asarray(available,bool),np.asarray(available,bool)),axis=0)
            keys = [(effective_arm,)+key for key in endpoint_keys(ids.detach().cpu().numpy(),
                times.detach().cpu().numpy(),p,a,effective_arm)]
            # Bounded execution cache, not a scientific hyperparameter. Clearing
            # it merely recomputes exact values. Chunk width remains unchanged.
            capacity = max(16384,len(keys))
            missing_indices = []
            pending = set()
            for index,key in enumerate(keys):
                if key not in self._mixer_eval_keys and key not in pending:
                    missing_indices.append(index); pending.add(key)
            if self._mixer_eval_count+len(missing_indices) > capacity:
                self._mixer_eval_keys = {}; self._mixer_eval_count = 0
                missing_indices = []; pending = set()
                for index,key in enumerate(keys):
                    if key not in pending:
                        missing_indices.append(index); pending.add(key)
            if self._mixer_eval_table is None or len(self._mixer_eval_table) < capacity:
                self._mixer_eval_table = self.node_features.new_zeros((capacity,hidden))
                self._mixer_eval_keys = {}; self._mixer_eval_count = 0
                missing_indices = []; pending = set()
                for index,key in enumerate(keys):
                    if key not in pending:
                        missing_indices.append(index); pending.add(key)
            if missing_indices:
                selected = torch.as_tensor(missing_indices,device=self.device)
                z = self._mixer_endpoint_embeddings(ids[selected],times[selected],p[missing_indices],
                    a[missing_indices],cutoff,effective_arm)
                start = self._mixer_eval_count; stop = start+len(missing_indices)
                self._mixer_eval_table[start:stop] = z
                for slot,index in enumerate(missing_indices,start=start):
                    self._mixer_eval_keys[keys[index]] = slot
                self._mixer_eval_count = stop
            gather = torch.as_tensor([self._mixer_eval_keys[key] for key in keys],device=self.device)
            z = self._mixer_eval_table[gather]
            return self.decoder(z[:len(src)],z[len(src):])

        def _mixer(self, src, dst, qt, masses, available, cutoff, bypass=False, reference=False):
            if not self.training and not torch.is_grad_enabled() and not reference:
                return self._mixer_eval(src,dst,qt,masses,available,cutoff,bypass)
            ids, times, valid, ht, msg = self._mixer_batch(src, dst, qt, cutoff)
            if reference and (arm == 'native' or bypass):
                # Actual preserved upstream forward, including its occurrence
                # mean, used by the user-run parity fixture.
                context = []
                for node in ids.detach().cpu().tolist():
                    selected = np.asarray(self.incident[node], np.int64)
                    selected = selected[selected >= max(0, self.cursor-context_events)]
                    context.append(np.where(data['src'][selected] == node,
                                            data['dst'][selected], data['src'][selected]).tolist())
                batch = SimpleNamespace(edge_src=src, edge_dst=dst,
                    neg=torch.empty(0, device=self.device, dtype=torch.long),
                    nbr_edge_x=[msg], seed_times=[times], nbr_edge_time=[ht],
                    nbr_nids=[torch.where(valid, self.neighbor_id[ids].flip(1), -1)],
                    time_gap_nbrs=context)
                z = self.encoder(batch, self.node_features)
                return self.decoder(z[:len(src)], z[len(src):])
            lag = times[:, None]-ht
            if arm == 'native' or bypass:
                encoded = self.encoder.time_encoder(lag)
            else:
                p = np.concatenate((masses, masses), axis=0)
                a = np.concatenate((available, available), axis=0)
                weights = weights_for(torch, arm, p, a, msg.dtype, self.device)
                weights = weights[:, None, :].expand(-1, tokens, -1).reshape(-1, 3)
                safe_lag = torch.where(valid, lag, torch.zeros_like(lag))
                bank = time_bank(torch, self.encoder.time_encoder, safe_lag.flatten(), weights, width)
                age = torch.where(valid, cutoff-ht, torch.zeros_like(ht))
                common = self.encoder.time_encoder(age)
                encoded = self.fusion(torch.cat((common, bank.reshape(len(ids), tokens, 3*width)), -1))
                encoded = torch.where(valid[..., None], encoded, torch.zeros_like(encoded))
            z_link = self.encoder.projection_layer(torch.cat((msg, encoded), -1))
            for mixer in self.encoder.mlp_mixers:
                z_link = mixer(z_link)
            z_link = (z_link*valid[..., None]).sum(1)/valid.sum(1, keepdim=True).clamp(min=1)
            z_node = self._node_context(ids, cutoff, reference=reference)
            z = self.encoder.output_layer(torch.cat((z_link, z_node), 1))
            return self.decoder(z[:len(src)], z[len(src):])

        def score(self, src, dst, query_t, masses, available, cutoff_t, bypass=False, reference=False):
            src = torch.as_tensor(src, device=self.device, dtype=torch.long)
            dst = torch.as_tensor(dst, device=self.device, dtype=torch.long)
            qt = torch.as_tensor(query_t, device=self.device, dtype=torch.long)
            cutoff = int(cutoff_t)
            require(src.ndim == 1 and src.shape == dst.shape == qt.shape and len(src) > 0, 'Invalid query shape')
            require(bool((qt >= cutoff).all()), 'Query earlier than batch cutoff')
            require(self.cursor == 0 or int(data['t'][self.cursor-1]) < cutoff, 'History includes current timestamp')
            with self.scratch():
                if host == 'tgn':
                    if arm == 'native' or bypass:
                        return (self._native_tgn_reference(src,dst) if reference
                                else self._native_tgn(src,dst,cutoff))
                    return self._query_tgn(src, dst, qt, masses, available, cutoff)
                return self._mixer(src, dst, qt, masses, available, cutoff, bypass=bypass, reference=reference)

        def snapshot(self):
            saved = {'model': cpu_tree(self.state_dict()), 'cursor': self.cursor,
                     'incident': [list(x) for x in self.incident], 'training': self.training,
                     'history_policy': HISTORY_POLICY}
            if host == 'tgn':
                saved['msg_s_store'] = cpu_tree(self.memory.msg_s_store)
                saved['msg_d_store'] = cpu_tree(self.memory.msg_d_store)
            return saved

        def restore(self, saved):
            require(saved['history_policy'] == HISTORY_POLICY, 'Checkpoint history policy mismatch')
            self.train(bool(saved['training']))  # Flush mode transition BEFORE restoring queues.
            self.load_state_dict(saved['model'])
            self.cursor = int(saved['cursor']); self.incident = [list(x) for x in saved['incident']]
            if host == 'tgn':
                self.memory.msg_s_store = device_tree(saved['msg_s_store'], self.device)
                self.memory.msg_d_store = device_tree(saved['msg_d_store'], self.device)
                self.assert_pending_devices()
            self._invalidate_execution_caches()

        def parameter_report(self):
            allocated = sum(p.numel() for p in self.parameters())
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            return {'allocated': allocated, 'trainable': trainable,
                    'inactive_raw_fusion_weights': 2*width*width if arm == 'raw' else 0,
                    'common_initialization_sha256': parameter_hash(self, common=True)}

    return WikipediaModel()
