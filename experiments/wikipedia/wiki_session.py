"""Explicit, resumable Colab stages. Importing this file never runs a study.

Source review, GPU parity and measured budget approval precede scientific fitting.
Test scoring cannot start until every model's validation selection is sealed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import stat
import subprocess
import sys
import time
import threading
import traceback
import urllib.request
import uuid
import zipfile

from wiki_io import (canonical_hash, copy_exact, immutable_json, inventory, read_json,
                     require, safe_file, session_lock, sha, stamp, verify_package,
                     verify_payload)

NAMESPACE = 'bounded-wikipedia-architecture/1.0.0'
CHILD = None
SCIENTIFIC_DEADLINE = None
BUDGET_OUTPUT_ROOT = None
BUDGET_STORAGE_LIMIT = None
SCIENTIFIC_PHASES = {'baselines', 'train', 'baseline_test', 'test', 'analysis'}
ENGINEERING_PHASES = {'preflight', 'scaling'}
BUDGETED_PHASES = SCIENTIFIC_PHASES | ENGINEERING_PHASES
HARD_GPU_HOURS = 12.0
HARD_ARTIFACT_GIB = 20.0


def stop_child():
    global CHILD
    if CHILD is not None and CHILD.poll() is None:
        try:
            os.killpg(CHILD.pid, signal.SIGTERM)
            CHILD.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if CHILD.poll() is None:
                os.killpg(CHILD.pid, signal.SIGKILL)
                CHILD.wait()


def interrupted(signum, frame):
    stop_child()
    raise KeyboardInterrupt('Stopped coordinator and its worker process group')


def run_worker(arguments, log, timeout=172800):
    global CHILD
    log = Path(log)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with log.open('x', encoding='utf-8') as handle:
        CHILD = subprocess.Popen([str(x) for x in arguments], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 text=True, bufsize=1, env=env)
        pending = queue.Queue()
        stream = CHILD.stdout
        def collect():
            try:
                for line in stream:
                    pending.put(line)
            finally:
                pending.put(None)
        reader = threading.Thread(target=collect, daemon=True)
        reader.start()
        started = time.monotonic(); last_storage_check = started
        try:
            done = False
            while not done:
                require(time.monotonic()-started <= float(timeout), 'Worker reached declared wall-clock cap')
                require(SCIENTIFIC_DEADLINE is None or time.monotonic() < SCIENTIFIC_DEADLINE,
                        'Bounded unit/cumulative wall-time cap reached; partial evidence is preserved')
                if BUDGET_OUTPUT_ROOT is not None and time.monotonic()-last_storage_check >= 60:
                    require(current_artifact_bytes(BUDGET_OUTPUT_ROOT) <= BUDGET_STORAGE_LIMIT*2**30,
                            'New-study storage cap reached during worker execution; evidence is preserved')
                    last_storage_check = time.monotonic()
                try:
                    line = pending.get(timeout=.5)
                except queue.Empty:
                    continue
                if line is None:
                    done = True
                else:
                    print(line, end='', flush=True)
                    handle.write(line)
                    handle.flush()
            code = CHILD.wait(timeout=10)
        except BaseException:
            stop_child()
            raise
        finally:
            CHILD = None
    require(code == 0, f'Worker failed ({code}); inspect {log}. Preserve the attempt before explicit retry.')


def plan_state(remote, package=None):
    remote = Path(remote)
    plan = read_json(remote/'PLAN.json')
    require(plan['namespace'] == NAMESPACE, 'Wrong study namespace')
    source = remote/'source/code'
    verify_package(source, plan['package_manifest_sha256'])
    spec = read_json(source/'SPEC.json')
    require(sha(source/'SPEC.json') == plan['spec_sha256'], 'Frozen source specification changed')
    if package is not None:
        verify_package(package, plan['package_manifest_sha256'])
    return plan, spec, source


def initialize(package, remote):
    package, remote = Path(package), Path(remote)
    require(package.resolve() != remote.resolve() and package.resolve() not in remote.resolve().parents,
            'Package and new output roots must be separate')
    manifest = verify_package(package)
    require('SPEC.json' in manifest['files'], 'Package lacks specification')
    plan = {'namespace': NAMESPACE, 'package_manifest_sha256': sha(package/'PACKAGE_MANIFEST.json'),
            'spec_sha256': sha(package/'SPEC.json'), 'source_policy': 'full tgbl-wiki-v2 stream; locked sampled-query development evaluation',
            'created_by': 'automatic CPU-only initialization; no fitting or source download'}
    if (remote/'PLAN.json').exists():
        require(read_json(remote/'PLAN.json') == plan, 'Output already belongs to another plan; use a new namespace')
    target = remote/'source/code'
    for name, digest in manifest['files'].items():
        copy_exact(safe_file(package, name), safe_file(target, name), digest)
    copy_exact(package/'PACKAGE_MANIFEST.json', target/'PACKAGE_MANIFEST.json')
    immutable_json(remote/'PLAN.json', plan)
    print(json.dumps({'initialized': str(remote), 'PLAN_SHA256': sha(remote/'PLAN.json'),
                      'scientific_fits_started': False}, indent=2), flush=True)
    return plan


def unit_key(host, arm, seed):
    return f'{host}__{arm}__{int(seed)}'


def expected_fits(spec):
    return [(h, a, int(s)) for h in spec['hosts'] for a in spec['arms']
            for s in spec['training']['seeds']]


def result(remote, phase, name='all', identity=None):
    root = Path(remote)/'results'/phase/name
    pointer = read_json(root/'RESULT.json')
    require(pointer['phase'] == phase and pointer['unit'] == name, 'Result pointer phase/unit differs')
    attempt = safe_file(root, pointer['attempt'])
    receipt = read_json(attempt/'COMPLETE.json')
    require(sha(attempt/'COMPLETE.json') == pointer['complete_sha256'], 'Completion receipt changed')
    require(receipt['phase'] == phase and receipt['unit'] == name,
            'Completion receipt phase/unit differs')
    verify_payload(attempt/'payload', receipt, identity)
    return attempt/'payload', receipt


def maybe_result(remote, phase, name='all'):
    pointer = Path(remote)/'results'/phase/name/'RESULT.json'
    if not pointer.exists():
        return None
    return result(remote, phase, name)


def scientific_spent_seconds(remote, phases=None):
    """Account complete and failed bounded-study attempts; never erase retry cost."""
    total = 0.0
    for phase in (BUDGETED_PHASES if phases is None else phases):
        root = Path(remote)/'results'/phase
        if not root.exists():
            continue
        for folder in root.glob('*/attempts/*'):
            settlement = folder/'SETTLEMENT.json'
            if settlement.is_file():
                value = read_json(settlement)
                require('elapsed_seconds' in value, 'Unpriced scientific attempt requires review: '+str(folder))
                elapsed = float(value['elapsed_seconds'])
                require(math.isfinite(elapsed) and elapsed >= 0, 'Malformed attempt-time receipt')
                total += elapsed
            elif (folder/'RESERVATION.json').is_file():
                # Dead runtime cannot provide a monotonic elapsed duration. Its
                # reservation records the maximum allowance and is debited in
                # full until reviewed; never silently treat interrupted work as free.
                value = read_json(folder/'RESERVATION.json')
                allowance = float(value.get('scientific_allowance_seconds', 0))
                require(math.isfinite(allowance) and allowance > 0,
                        'Unsettled scientific attempt needs explicit budget reconciliation: '+str(folder))
                total += allowance
    return total


def current_artifact_bytes(remote):
    total = 0
    for path in Path(remote).rglob('*'):
        require(not path.is_symlink(), 'Linked output is not budgeted')
        if path.is_file():
            total += path.stat().st_size
    return total


def execute_unit(remote, phase, name, identity, action, retry=False):
    global SCIENTIFIC_DEADLINE, BUDGET_OUTPUT_ROOT, BUDGET_STORAGE_LIMIT
    remote = Path(remote)
    root = remote/'results'/phase/name
    if (root/'RESULT.json').exists():
        payload, receipt = result(remote, phase, name, identity)
        print(json.dumps({'phase': phase, 'unit': name, 'status': 'complete_verified_skipped'}), flush=True)
        return payload, receipt
    attempts = root/'attempts'
    prior = sorted(attempts.iterdir()) if attempts.exists() else []
    require(retry or not prior, f'Prior incomplete {phase}/{name} attempt exists. Inspect before RETRY_FAILED_UNITS=True.')
    allowance = None; storage_limit = HARD_ARTIFACT_GIB
    if phase in BUDGETED_PHASES:
        hour_limit = HARD_GPU_HOURS
        if phase in SCIENTIFIC_PHASES:
            frozen = read_json(remote/'FROZEN.json')
            require(0 < frozen['max_gpu_hours'] <= HARD_GPU_HOURS and
                    0 < frozen['max_artifact_gib'] <= HARD_ARTIFACT_GIB, 'Hard bounded-study cap changed')
            hour_limit = min(hour_limit, frozen['max_gpu_hours'])
            storage_limit = min(storage_limit, frozen['max_artifact_gib'])
        remaining = hour_limit*3600-scientific_spent_seconds(remote)
        require(remaining > 0, 'Cumulative scientific-time budget exhausted; do not raise the locked cap')
        # A runtime loss reserves at most this unit's finite two-hour charge,
        # not the entire study allowance. Normal settlements charge actual time.
        allowance = min(remaining, 7200.0)
        require(current_artifact_bytes(remote) < storage_limit*2**30,
                'Current new-study evidence exhausts the storage cap; preserve it and stop')
    folder = attempts/(stamp()+'_'+uuid.uuid4().hex[:12])
    payload = folder/'payload'
    payload.mkdir(parents=True, exist_ok=False)
    immutable_json(folder/'RESERVATION.json', {'identity': identity, 'phase': phase, 'unit': name,
                   'started_at': stamp(), 'prior_attempts_preserved': [p.name for p in prior],
                   'scientific_allowance_seconds': allowance})
    started = time.monotonic()
    SCIENTIFIC_DEADLINE = started+allowance if allowance is not None else None
    BUDGET_OUTPUT_ROOT = remote if allowance is not None else None
    BUDGET_STORAGE_LIMIT = storage_limit if allowance is not None else None
    try:
        # Epoch checkpoints are written to the new Drive attempt so a dead Colab
        # does not erase them. Input arrays and executable source remain local.
        action(payload, folder/'WORKER.log', prior)
        require(SCIENTIFIC_DEADLINE is None or time.monotonic() <= SCIENTIFIC_DEADLINE,
                'Scientific-time cap reached; no further unit is authorized')
        if allowance is not None:
            require(current_artifact_bytes(remote) <= storage_limit*2**30,
                    'New-study storage cap reached; preserve output and stop')
        require((payload/'REPORT.json').is_file(), 'Worker returned without REPORT.json')
        files = inventory(payload)
        receipt = {'identity': identity, 'phase': phase, 'unit': name,
                   'files': files, 'file_count': len(files), 'content_sha256': canonical_hash(files),
                   'completed_at': stamp(), 'elapsed_seconds': time.monotonic()-started}
        immutable_json(folder/'COMPLETE.json', receipt)
        immutable_json(root/'RESULT.json', {'phase': phase, 'unit': name,
                       'attempt': folder.relative_to(root).as_posix(),
                       'complete_sha256': sha(folder/'COMPLETE.json')})
        print(json.dumps({'phase': phase, 'unit': name, 'status': 'complete',
                          'payload': str(payload), 'elapsed_seconds': receipt['elapsed_seconds']}), flush=True)
        return payload, receipt
    except BaseException as error:
        immutable_json(folder/('FAILURE_'+uuid.uuid4().hex[:8]+'.json'),
                       {'error': repr(error), 'traceback': traceback.format_exc(),
                        'failed_at': stamp(), 'existing_evidence_preserved': True})
        print('Failure preserved:', folder, flush=True)
        raise
    finally:
        SCIENTIFIC_DEADLINE = None
        BUDGET_OUTPUT_ROOT = None; BUDGET_STORAGE_LIMIT = None
        immutable_json(folder/'SETTLEMENT.json', {'finished_at': stamp(),
                       'complete': (folder/'COMPLETE.json').is_file(),
                       'elapsed_seconds': time.monotonic()-started})


def stage_local(package, remote, work):
    plan, spec, source = plan_state(remote, package)
    work = Path(work)
    target = work/'source'
    manifest = read_json(source/'PACKAGE_MANIFEST.json')
    for name, digest in manifest['files'].items():
        copy_exact(safe_file(source, name), safe_file(target, name), digest)
    copy_exact(source/'PACKAGE_MANIFEST.json', target/'PACKAGE_MANIFEST.json')
    return plan, spec, target


def stage_data(remote, work, include_sampling=True):
    payload, receipt = result(remote, 'audit')
    destination = Path(work)/'audited_data'/receipt['content_sha256']
    for name, digest in receipt['files'].items():
        copy_exact(safe_file(payload, name), safe_file(destination, name), digest)
    if include_sampling:
        sample, sr = result(remote, 'sampling')
        copy_exact(sample/'SAMPLE_PLAN.json', destination/'SAMPLE_PLAN.json', sr['files']['SAMPLE_PLAN.json'])
    return destination, receipt


def stage_source(source, work):
    source = Path(source)
    require(source.is_file() and not source.is_symlink(), 'Choose the exact source ZIP; expanded arbitrary folders are not accepted')
    digest = sha(source)
    local = Path(work)/'input'/(digest+'.zip')
    copy_exact(source, local, digest)
    return local, digest


def download_source(package, remote, work):
    _, spec, _ = stage_local(package, remote, work)
    url = spec.get('data', {}).get('source_url', spec.get('source', {}).get('url'))
    require(isinstance(url, str) and url.startswith('https://object-arbutus.alliancecan.ca/'),
            'Only the documented official HTTPS source is accepted')
    destination = Path(remote)/'source/tgbl-wiki-v2.zip'
    receipt_path = Path(str(destination)+'.sha256.json')
    if destination.exists():
        receipt = read_json(receipt_path)
        require(receipt['url'] == url and receipt['sha256'] == sha(destination), 'Existing source download differs')
        print('Verified existing source:', destination)
        return
    local = Path(work)/('download_'+uuid.uuid4().hex+'.zip')
    local.parent.mkdir(parents=True, exist_ok=True)
    limit = int(spec.get('data', {}).get('max_source_bytes', 2*1024**3))
    with urllib.request.urlopen(url, timeout=120) as response, local.open('xb') as handle:
        require(response.geturl().startswith('https://object-arbutus.alliancecan.ca/'), 'Unexpected source redirect')
        total = 0
        for block in iter(lambda: response.read(1024*1024), b''):
            total += len(block)
            require(total <= limit, 'Download exceeded declared size limit; no truncation accepted')
            handle.write(block)
    require(zipfile.is_zipfile(local), 'Source is not a ZIP file')
    with zipfile.ZipFile(local) as archive:
        require(archive.testzip() is None, 'Source ZIP CRC check failed')
    digest = sha(local)
    copy_exact(local, destination, digest)
    immutable_json(receipt_path, {'url': url, 'sha256': digest, 'size_bytes': local.stat().st_size,
                   'downloaded_at': stamp(), 'authentication_scope': 'HTTPS origin plus first-download content hash; no independent publisher checksum assumed'})
    print(json.dumps({'source': str(destination), 'sha256': digest, 'bytes': local.stat().st_size}), flush=True)


def dependency_identity(remote, phase, dependencies, extra=None):
    plan, _, _ = plan_state(remote)
    return {'namespace': NAMESPACE, 'phase': phase, 'plan_sha256': sha(Path(remote)/'PLAN.json'),
            'package_manifest_sha256': plan['package_manifest_sha256'],
            'dependencies': dependencies, 'parameters': extra or {}}


def cpu_audit(args):
    plan, spec, code = stage_local(args.package, args.remote, args.work)
    require(args.source is not None, 'Supply the exact source ZIP or run the explicit download cell')
    source, digest = stage_source(args.source, args.work)
    ident = dependency_identity(args.remote, 'audit', {'source_sha256': digest})
    def action(out, log, prior):
        run_worker([sys.executable, code/'wiki_data.py', 'audit', '--source', source,
                    '--output', out, '--spec', code/'SPEC.json'], log)
    return execute_unit(args.remote, 'audit', 'all', ident, action, args.retry_failed)


def materialize_parent(path, work):
    """Read an exact authenticated return without executing or changing it."""
    path = Path(path)
    require(path.exists() and not path.is_symlink(), 'Exact parent folder or ZIP does not exist: '+str(path))
    if path.is_dir():
        return path.resolve(), {'kind': 'expanded_parent', 'original': str(path)}
    require(path.is_file() and zipfile.is_zipfile(path), 'Parent must be one exact folder or ZIP')
    digest = sha(path)
    target = Path(work)/'read_only_parent'/digest
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist(); names = [item.filename for item in infos]
        require(len(names) == len(set(names)) and len(names) <= 20000, 'Duplicate or excessive parent ZIP members')
        require(sum(item.file_size for item in infos) <= 4*1024**3, 'Parent ZIP exceeds bounded import size')
        roots = set()
        for item in infos:
            relative = Path(item.filename)
            require(item.filename and not relative.is_absolute() and '..' not in relative.parts and
                    '\\' not in item.filename and not stat.S_ISLNK(item.external_attr >> 16),
                    'Unsafe or linked parent ZIP member')
            roots.add(relative.parts[0])
        require(len(roots) == 1, 'Expected one explicitly rooted parent export')
        root_name = next(iter(roots))
        manifest_name = root_name+'/RETURN_MANIFEST.json'
        require(manifest_name in names, 'Parent return lacks its manifest')
        from wiki_io import loads
        manifest = loads(archive.read(manifest_name))
        files = manifest.get('files')
        require(isinstance(files, dict) and files, 'Empty parent return manifest')
        expected_names = {root_name+'/'+name for name in files} | {manifest_name}
        actual_names = {item.filename for item in infos if not item.is_dir()}
        require(actual_names == expected_names, 'Unmanifested or missing parent archive evidence')
        require(archive.testzip() is None, 'Parent ZIP integrity check failed')
        for name in sorted(expected_names):
            out = safe_file(target, name)
            if out.exists():
                expected = hashlib.sha256(archive.read(name)).hexdigest() if name == manifest_name else files[name[len(root_name)+1:]]
                require(sha(out) == expected, 'Previously staged parent bytes changed')
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, out.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            if name != manifest_name:
                require(sha(out) == files[name[len(root_name)+1:]], 'Parent member checksum differs: '+name)
    return target/root_name, {'kind': 'manifest_verified_return_zip', 'original': str(path),
                             'sha256': digest, 'bytes': path.stat().st_size}


def import_audit(args):
    """Reuse only authenticated parent data evidence; never execute parent code."""
    _, spec, _ = stage_local(args.package, args.remote, args.work)
    parent, parent_input = materialize_parent(args.parent_remote, args.work)
    remote = Path(args.remote).resolve()
    require(parent != remote and parent not in remote.parents and remote not in parent.parents,
            'Parent and amended output must be separate, non-nested directories')
    require(not (parent/'ACTIVE_SESSION.json').exists() or args.old_runtime_stopped,
            'Parent has an active/stale writer. Stop it and inspect before importing; parent is never changed')
    amendment = spec['amendment']
    old_plan = read_json(parent/'PLAN.json')
    identity_keys = ('namespace', 'package_manifest_sha256', 'spec_sha256')
    accepted = [entry for entry in amendment['accepted_audit_parents']
                if all(old_plan.get(key) == entry.get(key) for key in identity_keys)]
    require(len(accepted) == 1, 'Parent identity differs from the explicitly accepted audit sources')
    selected_parent = accepted[0]
    if parent_input['kind'] == 'manifest_verified_return_zip' and selected_parent.get('source_archive_sha256'):
        require(parent_input['sha256'] == selected_parent['source_archive_sha256'],
                'Selected return is not the reviewed parent archive')
    source = parent/'source/code'
    verify_package(source, selected_parent['package_manifest_sha256'])
    require(sha(source/'SPEC.json') == selected_parent['spec_sha256'], 'Parent specification changed')
    original = read_json(source/'SPEC.json')
    for key in ('hosts','arms','model','clock','baselines','environment','source_pins'):
        require(spec[key] == original[key], 'Scientific design differs from parent: '+key)
    require({k:v for k,v in spec['data'].items() if k != 'test_opening'} ==
            {k:v for k,v in original['data'].items() if k != 'test_opening'},
            'Audited source/parser/split policy changed')
    require(not (parent/'FROZEN.json').exists(),
            'This recovery expects an unfrozen parent; a frozen parent needs separate review')
    audit, receipt = result(parent, 'audit')
    if selected_parent.get('audit_content_sha256'):
        require(receipt['content_sha256'] == selected_parent['audit_content_sha256'] and
                sha(audit/'REPORT.json') == selected_parent['audit_report_sha256'],
                'Parent audit differs from the independently reviewed data evidence')
    require(receipt['identity']['plan_sha256'] == sha(parent/'PLAN.json') and
            receipt['identity']['package_manifest_sha256'] == selected_parent['package_manifest_sha256'],
            'Parent audit identity is not bound to its verified plan')
    provenance = verify_import_ancestry(parent, audit, receipt, original, selected_parent,
                                       amendment['accepted_audit_parents'])
    identity = dependency_identity(args.remote, 'audit', {
        'parent_plan_sha256': sha(parent/'PLAN.json'), 'parent_audit_content_sha256': receipt['content_sha256'],
        'accepted_parent_spec_sha256': selected_parent['spec_sha256']},
        {'mode': 'verified_full_stream_audit_import_for_bounded_query_study', 'parent_input': parent_input})
    def action(out, log, prior):
        for name, digest in receipt['files'].items():
            copy_exact(safe_file(audit,name), safe_file(out,name), digest)
        # A v1.0.1 audit already contains the original provenance and amendment.
        # Preserve those bytes; this import receives new, non-colliding names.
        immutable_json(out/'BOUNDED_AUDIT_IMPORT.json', {
            'parent_root': str(parent), 'parent_plan': old_plan,
            'parent_input': parent_input,
            'audit_receipt': receipt, 'audit_report_sha256': sha(audit/'REPORT.json'),
            'accepted_parent': selected_parent, 'ancestry': provenance,
            'audit_arrays_identical': True, 'source_rescanned': False,
            'parent_preflight_scaling_or_freeze_inherited': False, 'parent_modified': False})
        immutable_json(out/'BOUNDED_DESIGN_CHANGE.json', amendment)
        with log.open('x') as handle:
            handle.write('Verified parent audit copied byte-for-byte; no source rescan, fitting or neural replay.\n')
    return execute_unit(args.remote,'audit','all',identity,action,args.retry_failed)


def verify_import_ancestry(parent, audit, receipt, original, selected, accepted_parents):
    """Check receipts already present; never require a new v1.0.1 cost run."""
    namespace = selected['namespace']
    if namespace == 'tgb-wikipedia-architecture/1.0.2':
        inherited = read_json(audit/'AUDIT_IMPORT_V1_0_2.json')
        require(read_json(audit/'TECHNICAL_AMENDMENT_V1_0_2.json') == original['amendment'],
                'Inherited v1.0.2 amendment differs from authenticated source')
        ancestor = inherited['parent_plan']
        matches = [entry for entry in accepted_parents if all(ancestor.get(key) == entry.get(key)
                   for key in ('namespace','package_manifest_sha256','spec_sha256'))]
        require(len(matches) == 1, 'Inherited v1.0.2 parent is not pinned')
        upstream = inherited['audit_receipt']; files = upstream['files']
        require(upstream['file_count'] == len(files) and upstream['content_sha256'] == canonical_hash(files),
                'Inherited v1.0.2 audit receipt malformed')
        require(all(sha(safe_file(audit,name)) == digest for name,digest in files.items()),
                'Inherited v1.0.2 audit bytes changed')
        deps = receipt['identity']['dependencies']
        require(deps['parent_audit_content_sha256'] == upstream['content_sha256'] and
                deps['parent_plan_sha256'] == upstream['identity']['plan_sha256'] and
                upstream['identity']['package_manifest_sha256'] == ancestor['package_manifest_sha256'] and
                inherited['audit_report_sha256'] == sha(audit/'REPORT.json'),
                'Inherited v1.0.2 identity chain differs')
        require(inherited['audit_arrays_identical'] is True and
                inherited['parent_preflight_scaling_or_freeze_inherited'] is False,
                'Unsupported inheritance boundary')
        return {'kind': 'authenticated_v1_0_2_audit_chain',
                'inherited_provenance_sha256': sha(audit/'AUDIT_IMPORT_V1_0_2.json'),
                'parent_audit_content_sha256': upstream['content_sha256'],
                'new_parent_scaling_required': False}
    if namespace == 'tgb-wikipedia-architecture/1.0.1':
        inherited = read_json(audit/'PARENT_AUDIT_PROVENANCE.json')
        require(read_json(audit/'AMENDMENT.json') == original['amendment'],
                'Inherited amendment differs from authenticated v1.0.1 source')
        ancestor = inherited['parent_plan']
        matches = [entry for entry in accepted_parents if
                   all(ancestor.get(key) == entry.get(key) for key in
                       ('namespace','package_manifest_sha256','spec_sha256'))]
        require(len(matches) == 1, 'Inherited original audit provenance is not pinned')
        upstream = inherited['audit_receipt']
        files = upstream['files']
        require(upstream['file_count'] == len(files) and
                upstream['content_sha256'] == canonical_hash(files), 'Inherited audit receipt is malformed')
        require(all(sha(safe_file(audit,name)) == digest for name,digest in files.items()),
                'Inherited original audit bytes changed')
        deps = receipt['identity']['dependencies']
        require(deps['parent_audit_content_sha256'] == upstream['content_sha256'] and
                deps['parent_plan_sha256'] == upstream['identity']['plan_sha256'] and
                upstream['identity']['package_manifest_sha256'] == ancestor['package_manifest_sha256'],
                'Inherited audit identity chain differs')
        require(inherited['audit_report_sha256'] == sha(audit/'REPORT.json') and
                inherited['reviewed_cost_sha256'] == original['amendment']['reviewed_parent_cost_sha256'] ==
                deps['parent_cost_sha256'], 'Inherited reviewed audit/cost identity differs')
        if matches[0].get('reviewed_cost_sha256'):
            require(inherited['reviewed_cost_sha256'] == matches[0]['reviewed_cost_sha256'],
                    'Inherited reviewed original cost pin differs')
        require(inherited['reviewed_cost_report']['scientific_fits'] == 0,
                'Unexpected scientific execution in inherited provenance')
        return {'kind':'authenticated_v1_0_1_import_of_original_audit',
                'inherited_provenance_sha256':sha(audit/'PARENT_AUDIT_PROVENANCE.json'),
                'original_audit_content_sha256':upstream['content_sha256'],
                'new_parent_scaling_required':False}
    require(namespace == 'tgb-wikipedia-architecture/1.0.0', 'Unsupported audit ancestry')
    require(bool(selected.get('reviewed_cost_sha256')), 'Original parent lacks the reviewed cost pin')
    cost, cost_receipt = result(parent, 'scaling')
    require(sha(cost/'REPORT.json') == selected['reviewed_cost_sha256'],
            'Parent cost report differs from the reviewed report; stop for provenance review')
    require(cost_receipt['identity']['plan_sha256'] == sha(parent/'PLAN.json') and
            cost_receipt['identity']['package_manifest_sha256'] == selected['package_manifest_sha256'],
            'Reviewed original cost is not bound to the original plan')
    require(read_json(cost/'REPORT.json')['scientific_fits'] == 0, 'Unexpected parent scientific execution')
    return {'kind':'authenticated_original_audit', 'reviewed_original_cost_sha256':sha(cost/'REPORT.json'),
            'original_audit_content_sha256':receipt['content_sha256']}


def sample_queries(args):
    """Lock query identities before any new fitting; no forecasts or labels read."""
    _, spec, code = stage_local(args.package, args.remote, args.work)
    data_path, receipt = stage_data(args.remote, args.work, include_sampling=False)
    identity = dependency_identity(args.remote, 'sampling', {'audit': receipt['content_sha256']}, spec['sampling'])
    def action(out, log, prior):
        sys.path.insert(0, str(code))
        from wiki_data import load_data
        from wiki_sampling import sampling_report
        data = load_data(data_path)
        selection = sampling_report(data, spec)
        immutable_json(out/'SAMPLE_PLAN.json', selection)
        immutable_json(out/'REPORT.json', {'sample_plan_sha256': sha(out/'SAMPLE_PLAN.json'),
                       'sample_identity_sha256': selection['sample_identity_sha256'],
                       'sampling': spec['sampling'], 'audit_content_sha256': receipt['content_sha256'],
                       'all_stream_events_retained': True, 'all_selected_query_candidates_retained': True,
                       'selection_uses_predictions_or_outcomes': False, 'scientific_fits': 0,
                       'scope': 'Fixed sampled-query development study; not full TGB leaderboard evaluation'})
        with log.open('x') as handle:
            handle.write('Deterministic query identities and candidate hashes sealed; no fitting or forecasting.\n')
    return execute_unit(args.remote, 'sampling', 'all', identity, action, args.retry_failed)


def require_full_parity(report, spec):
    """Fail closed on all host/arm checks, not merely a top-level success flag."""
    parity = report.get('optimization_parity', {})
    expected = {host+'/'+arm for host in spec['hosts'] for arm in spec['arms']}
    require(report.get('passed') is True and parity.get('passed') is True,
            'Full original-versus-amended preflight must pass before continuation')
    require(set(report.get('checks', {})) == expected and set(parity.get('checks', {})) == expected,
            'Full parity must cover both hosts and every declared arm')
    require(all(case.get('synthetic',{}).get('passed') is True and
                case.get('validation',{}).get('passed') is True
                for case in parity['checks'].values()), 'A required host/arm parity case did not pass')
    require(parity.get('floating_tolerance') == {'atol':2e-6,'rtol':2e-5},
            'Original parity tolerance changed; a separate amendment is required')
    require(parity.get('native_tgn_execution_path') == 'uncached_direct_in_training_and_evaluation' and
            parity.get('policy') == 'wiki_uncached_native_tgn_dense_fixed_context_v1_0_2',
            'Preflight does not certify this uncached native-TGN amendment')
    require(report.get('scientific_fits') == parity.get('scientific_fits') == 0 and
            parity.get('test_queries_scored') == 0, 'Parity opened scientific fitting or test scoring')
    sparse = report.get('sparse_query_parity', {})
    require(sparse.get('passed') is True and set(sparse.get('checks', {})) == expected and
            sparse.get('scientific_fits') == sparse.get('test_queries_scored') == 0 and
            sparse.get('real_data_used') is False,
            'Sparse-query parity must cover every host/arm without test scoring or scientific fitting')
    for name, case in sparse['checks'].items():
        state = case.get('state_parity', {})
        error = state.get('maximum_absolute_difference', float('nan'))
        require(case.get('passed') is True and case.get('dense_queries') == 5 and
                case.get('scored_queries') == 2 and case.get('ingested_events') == 5 and
                case.get('shared_ingested_events') == 5 and case.get('unscored_middle_batch_preserved') is True and
                case.get('score_parity', {}).get('passed') is True and
                case.get('shared_feature_parity', {}).get('passed') is True and
                isinstance(error, (int, float)) and math.isfinite(error) and error >= 0 and
                state.get('tensors_compared', 0) > 0,
                'Sparse-query scoring/all-history state parity did not pass: '+name)


def approved_audit(args):
    audit, receipt = result(args.remote, 'audit')
    require(args.approve and args.audit_hash == sha(audit/'REPORT.json'),
            'Review the source audit and supply its exact displayed AUDIT_SHA256 before GPU work')
    return audit, receipt


def engineering(args):
    _, spec, code = stage_local(args.package, args.remote, args.work)
    _, audit_receipt = approved_audit(args)
    data, _ = stage_data(args.remote, args.work)
    _, sampling_receipt = result(args.remote, 'sampling')
    deps = {'audit': audit_receipt['content_sha256'], 'sampling': sampling_receipt['content_sha256']}
    if args.phase == 'scaling':
        preflight, pre = result(args.remote, 'preflight')
        report = read_json(preflight/'REPORT.json')
        require_full_parity(report, spec)
        require(current_runtime(spec, code) == report['runtime'],
                'Runtime differs from the passed preflight; do not spend cost-probe work on another stack/device')
        deps['preflight'] = pre['content_sha256']
    identity = dependency_identity(args.remote, args.phase, deps)
    prior_engineering_seconds = scientific_spent_seconds(args.remote, ENGINEERING_PHASES)
    def action(out, log, prior):
        filename = 'wiki_preflight.py' if args.phase == 'preflight' else 'wiki_cost.py'
        arguments = [sys.executable, code/filename, '--data', data, '--output', out,
                     '--spec', code/'SPEC.json']
        if args.phase == 'scaling':
            arguments += ['--prior-engineering-seconds', prior_engineering_seconds]
        run_worker(arguments, log)
    return execute_unit(args.remote, args.phase, 'all', identity, action, args.retry_failed)


def current_runtime(spec, code):
    # This route is only reached after explicit GPU authorization or freeze.
    sys.path.insert(0, str(code))
    from wiki_preflight import environment
    return environment(spec)


def freeze(args):
    _, spec, code = stage_local(args.package, args.remote, args.work)
    require(args.approve, 'Explicitly approve the reviewed protocol and complete projected budget')
    if spec.get('retention', {}).get('explicit_freeze_approval_required'):
        require(args.approve_retention, 'Review and explicitly approve best-only score retention; old evidence is untouched')
    audit, ar = result(args.remote, 'audit')
    sampling, qr = result(args.remote, 'sampling')
    preflight, pr = result(args.remote, 'preflight')
    scaling, sr = result(args.remote, 'scaling')
    require(args.plan_hash == sha(Path(args.remote)/'PLAN.json'), 'PLAN_SHA256 differs from the reviewed plan')
    require(args.audit_hash == sha(audit/'REPORT.json'), 'AUDIT_SHA256 differs from the reviewed source audit')
    require(args.sampling_hash == sha(sampling/'REPORT.json'), 'SAMPLING_SHA256 differs from reviewed query plan')
    require(args.preflight_hash == sha(preflight/'REPORT.json'), 'PREFLIGHT_SHA256 differs')
    require(args.scaling_hash == sha(scaling/'REPORT.json'), 'SCALING_SHA256 differs')
    report = read_json(scaling/'REPORT.json')
    if spec.get('amendment'):
        require_full_parity(read_json(preflight/'REPORT.json'), spec)
    require(report.get('passed') is True and report.get('scientific_fits') == 0 and
            report.get('future_test_scores_used') is False,
            'Cost report is incomplete or opened scientific fitting/test scores')
    require(0 < args.max_gpu_hours <= HARD_GPU_HOURS and 0 < args.max_artifact_gib <= HARD_ARTIFACT_GIB,
            'This bounded protocol cannot approve above 12 hours or 20 GiB; a new protocol is required')
    freeze_path = Path(args.remote)/'FROZEN.json'
    if freeze_path.is_file():
        existing = read_json(freeze_path)
        expected = {'namespace': NAMESPACE, 'plan_sha256': args.plan_hash,
                    'audit_sha256': args.audit_hash, 'sampling_sha256': args.sampling_hash,
                    'preflight_sha256': args.preflight_hash, 'scaling_sha256': args.scaling_hash,
                    'audit_content_sha256': ar['content_sha256'], 'sampling_content_sha256': qr['content_sha256'],
                    'preflight_content_sha256': pr['content_sha256'], 'scaling_content_sha256': sr['content_sha256'],
                    'sample_plan_sha256': sha(sampling/'SAMPLE_PLAN.json'),
                    'max_gpu_hours': args.max_gpu_hours, 'max_artifact_gib': args.max_artifact_gib}
        require(all(existing.get(key) == value for key,value in expected.items()), 'Existing freeze identity or cap changed')
        require(current_runtime(spec, code) == existing['runtime'] == report['runtime'] ==
                read_json(preflight/'REPORT.json')['runtime'], 'Runtime differs from existing freeze')
        print(json.dumps({'existing_freeze_verified': True, **existing}, indent=2), flush=True)
        return existing
    engineering_hours = scientific_spent_seconds(args.remote, ENGINEERING_PHASES)/3600
    require('scientific_projection_gpu_hours' in report, 'Cost report must separate already-spent engineering work')
    hours = float(report['scientific_projection_gpu_hours'])+engineering_hours
    existing_gib = current_artifact_bytes(args.remote)/2**30
    gib = float(report['projected_artifact_gib'])+existing_gib
    require(0 < args.max_gpu_hours <= HARD_GPU_HOURS and 0 < args.max_artifact_gib <= HARD_ARTIFACT_GIB,
            'This bounded protocol cannot approve above 12 hours or 20 GiB; a new protocol is required')
    require(all(math.isfinite(x) and x > 0 for x in (hours, gib, args.max_gpu_hours, args.max_artifact_gib)),
            'Cost projection and reviewed caps must be finite and positive')
    require(hours <= args.max_gpu_hours and gib <= args.max_artifact_gib,
            f'Projected cost exceeds your reviewed budget: {hours:.2f} GPU h / {gib:.2f} GiB. Stop; do not thin data or bypass.')
    runtime = current_runtime(spec, code)
    require(runtime == read_json(preflight/'REPORT.json')['runtime'] == report['runtime'],
            'Runtime differs between parity, cost measurement and freeze; use a documented amendment')
    frozen = {'namespace': NAMESPACE, 'plan_sha256': args.plan_hash, 'audit_sha256': args.audit_hash,
              'sampling_sha256': args.sampling_hash, 'sampling_content_sha256': qr['content_sha256'],
              'sample_plan_sha256': sha(sampling/'SAMPLE_PLAN.json'),
              'preflight_sha256': args.preflight_hash, 'scaling_sha256': args.scaling_hash,
              'audit_content_sha256': ar['content_sha256'], 'preflight_content_sha256': pr['content_sha256'],
              'scaling_content_sha256': sr['content_sha256'], 'runtime': runtime,
              'max_gpu_hours': args.max_gpu_hours, 'max_artifact_gib': args.max_artifact_gib,
              'projected_gpu_hours': hours, 'projected_artifact_gib': gib,
              'observed_engineering_hours': engineering_hours,
              'scientific_projection_gpu_hours': float(report['scientific_projection_gpu_hours']),
              'existing_namespace_artifact_gib': existing_gib,
              'artifact_projection_scope': 'Cost-report peak plus all existing new-namespace bytes, conservatively including earlier exports/failures',
              'budget_scope': '12 hours cumulative engineering/scientific unit wall time; conservative CPU charges included; not vendor billing or idle notebook time',
              'scientific_fits': len(expected_fits(spec)), 'test_selection_allowed': False}
    frozen['retention_policy'] = spec.get('retention', {})
    immutable_json(freeze_path, frozen)
    print(json.dumps(frozen, indent=2), flush=True)
    return frozen


def frozen_state(args, gpu=True):
    _, spec, code = stage_local(args.package, args.remote, args.work)
    value = read_json(Path(args.remote)/'FROZEN.json')
    require(value['plan_sha256'] == sha(Path(args.remote)/'PLAN.json'), 'Frozen plan changed')
    for phase in ('audit', 'sampling', 'preflight', 'scaling'):
        payload, receipt = result(args.remote, phase)
        require(value[phase+'_sha256'] == sha(payload/'REPORT.json') and
                value[phase+'_content_sha256'] == receipt['content_sha256'], 'Frozen dependency changed: '+phase)
    if gpu:
        require(current_runtime(spec, code) == value['runtime'], 'Runtime differs from scientific freeze; do not silently change hardware/software')
    data, _ = stage_data(args.remote, args.work)
    return spec, code, data, value


def fit_baselines(args):
    spec, code, data, frozen = frozen_state(args, gpu=False)
    identity = dependency_identity(args.remote, 'baselines', {'freeze': sha(Path(args.remote)/'FROZEN.json')})
    def action(out, log, prior):
        run_worker([sys.executable, code/'wiki_baselines.py', 'fit', '--data', data,
                    '--output', out, '--spec', code/'SPEC.json'], log)
    return execute_unit(args.remote, 'baselines', 'all', identity, action, args.retry_failed)


def choose_resume_attempt(prior, identity):
    """Prefer the richest committed prefix, not the latest zero-progress retry.

    This verifies file receipts without deserializing a neural checkpoint. The
    worker must still check runtime, specification, input, rank arithmetic and
    snapshot host/arm/seed before accepting the chosen prefix.
    """
    from wiki_retention import verify_retired_checkpoint, resume_best_scores
    candidates = []
    for folder in prior:
        reservation = read_json(folder/'RESERVATION.json')
        require(reservation['identity'] == identity, 'Prior training reservation identity differs')
        payload = folder/'payload'
        metrics = sorted(payload.glob('epoch_*_METRICS.json'))
        if not metrics:
            continue
        rows = []
        for metric in metrics:
            row = read_json(metric); epoch = int(row['epoch'])
            require(epoch == len(rows)+1 and metric.name == f'epoch_{epoch:02d}_METRICS.json',
                    'Prior training prefix is not contiguous')
            require(sha(payload/f'epoch_{epoch:02d}_RANKS.npz') == row['query_ranks_sha256'],
                    'Prior training query ranks changed')
            checkpoint = payload/f'epoch_{epoch:02d}.pt'
            if checkpoint.is_file():
                require(sha(checkpoint) == row['checkpoint_sha256'] ==
                        read_json(Path(str(checkpoint)+'.sha256.json'))['sha256'],
                        'Prior training checkpoint receipt differs')
            else:
                verify_retired_checkpoint(payload, row)
            rows.append(row)
        require((payload/f'epoch_{len(rows):02d}.pt').is_file(), 'Latest committed recovery checkpoint missing')
        best = max(rows, key=lambda row: row['validation']['logit_mrr'])
        require((payload/f'epoch_{int(best["epoch"]):02d}.pt').is_file(), 'Global-best recovery checkpoint missing')
        resume_best_scores(payload, best)
        candidates.append((len(rows), folder.name, payload))
    return max(candidates)[2] if candidates else None


def train(args):
    spec, code, data, frozen = frozen_state(args, gpu=True)
    if (Path(args.remote)/'SELECTION_SEALED.json').exists():
        # Re-running the authorized notebook must not fail or retrain a finished
        # study. Authenticate the complete seal before returning a safe no-op.
        verify_selection(args.remote, spec)
        print(json.dumps({'phase':'train','status':'all_selections_verified_skipped',
                          'new_fits_started':0}), flush=True)
        return
    baseline, baseline_receipt = result(args.remote,'baselines')
    shared = Path(args.work)/'shared_features'/'validation.npz'
    copy_exact(baseline/'validation.npz', shared, baseline_receipt['files']['validation.npz'])
    all_fits = expected_fits(spec)
    require(args.unit is None or args.unit in [unit_key(*v) for v in all_fits], 'Unknown fit unit')
    for host, arm, seed in all_fits:
        name = unit_key(host, arm, seed)
        if args.unit is not None and args.unit != name:
            continue
        identity = dependency_identity(args.remote, 'train', {'freeze': sha(Path(args.remote)/'FROZEN.json'),
                                       'shared_features': baseline_receipt['files']['validation.npz']},
                                       {'host': host, 'arm': arm, 'seed': seed})
        def action(out, log, prior, host=host, arm=arm, seed=seed):
            arguments = [sys.executable, code/'wiki_worker.py', 'fit', '--data', data,
                         '--output', out, '--spec', code/'SPEC.json', '--host', host,
                         '--arm', arm, '--seed', seed, '--feature-source', shared]
            # Worker must authenticate epoch completion metadata and identity;
            # incomplete epoch contents cannot be reinterpreted as a checkpoint.
            if prior:
                previous = choose_resume_attempt(prior, identity)
                if previous is not None:
                    arguments += ['--resume', previous]
            run_worker(arguments, log, spec['training'].get('unit_timeout_seconds', 86400))
        execute_unit(args.remote, 'train', name, identity, action, args.retry_failed)


def seal_selection(args):
    spec, code, data, frozen = frozen_state(args, gpu=False)
    selections = {}
    for host, arm, seed in expected_fits(spec):
        name = unit_key(host, arm, seed)
        payload, receipt = result(args.remote, 'train', name)
        require((payload/'selected.pt').is_file(), 'Missing selected checkpoint: '+name)
        selections[name] = {'content_sha256': receipt['content_sha256'],
                            'selected_sha256': sha(payload/'selected.pt'),
                            'report_sha256': sha(payload/'REPORT.json')}
    _, baselines = result(args.remote, 'baselines')
    seal = {'namespace': NAMESPACE, 'freeze_sha256': sha(Path(args.remote)/'FROZEN.json'),
            'selections': selections, 'baselines_content_sha256': baselines['content_sha256'],
            'test_labels_used_for_selection': False, 'selection_source': 'validation MRR only; earliest exact tie'}
    immutable_json(Path(args.remote)/'SELECTION_SEALED.json', seal)
    print(json.dumps({'selection_sealed': True, 'fits': len(selections),
                      'sha256': sha(Path(args.remote)/'SELECTION_SEALED.json')}, indent=2), flush=True)
    return seal


def verify_selection(remote, spec):
    seal = read_json(Path(remote)/'SELECTION_SEALED.json')
    require(seal['freeze_sha256'] == sha(Path(remote)/'FROZEN.json'), 'Selection freeze changed')
    require(set(seal['selections']) == {unit_key(*v) for v in expected_fits(spec)}, 'Selection set incomplete')
    for name, expected in seal['selections'].items():
        payload, receipt = result(remote, 'train', name)
        require(expected == {'content_sha256': receipt['content_sha256'],
                            'selected_sha256': sha(payload/'selected.pt'),
                            'report_sha256': sha(payload/'REPORT.json')}, 'Selection evidence changed: '+name)
    _, baseline = result(remote, 'baselines')
    require(baseline['content_sha256'] == seal['baselines_content_sha256'], 'Baseline selection changed')
    return seal


def test(args):
    spec, code, data, frozen = frozen_state(args, gpu=True)
    seal = verify_selection(args.remote, spec)
    require(args.unit is None or args.unit in {unit_key(*v) for v in expected_fits(spec)},
            'Unknown test unit; no partial implicit selection is allowed')
    # Materialize deterministic test metadata only AFTER all selections seal.
    basefit, basefit_receipt = result(args.remote,'baselines')
    base_identity = dependency_identity(args.remote,'baseline_test', {
        'selection': sha(Path(args.remote)/'SELECTION_SEALED.json'), 'fit': basefit_receipt['content_sha256']})
    def base_action(out, log, prior):
        run_worker([sys.executable,code/'wiki_baselines.py','evaluate','--data',data,
                    '--fit',basefit,'--output',out,'--spec',code/'SPEC.json'],log)
    basetest, basetest_receipt = execute_unit(args.remote,'baseline_test','all',base_identity,base_action,args.retry_failed)
    shared_val = Path(args.work)/'shared_features'/'validation.npz'
    shared_test = Path(args.work)/'shared_features'/'test.npz'
    copy_exact(basefit/'validation.npz',shared_val,basefit_receipt['files']['validation.npz'])
    copy_exact(basetest/'test.npz',shared_test,basetest_receipt['files']['test.npz'])
    for host, arm, seed in expected_fits(spec):
        name = unit_key(host, arm, seed)
        if args.unit is not None and args.unit != name:
            continue
        fit, receipt = result(args.remote, 'train', name)
        identity = dependency_identity(args.remote, 'test', {'selection': sha(Path(args.remote)/'SELECTION_SEALED.json'),
                                       'fit': receipt['content_sha256'],
                                       'validation_features':basefit_receipt['files']['validation.npz'],
                                       'test_features':basetest_receipt['files']['test.npz']})
        def action(out, log, prior, fit=fit):
            run_worker([sys.executable, code/'wiki_worker.py', 'evaluate', '--data', data,
                        '--fit', fit, '--output', out, '--spec', code/'SPEC.json',
                        '--validation-feature-source',shared_val,'--test-feature-source',shared_test], log)
        execute_unit(args.remote, 'test', name, identity, action, args.retry_failed)


def analyze(args):
    spec, code, data, frozen = frozen_state(args, gpu=False)
    verify_selection(args.remote, spec)
    fits, tests, deps = {}, {}, {}
    for host, arm, seed in expected_fits(spec):
        name = unit_key(host, arm, seed)
        fits[name], fr = result(args.remote, 'train', name)
        tests[name], tr = result(args.remote, 'test', name)
        deps[name] = {'fit': fr['content_sha256'], 'test': tr['content_sha256']}
    basefit, bfr = result(args.remote, 'baselines')
    basetest, btr = result(args.remote, 'baseline_test')
    deps['baselines'] = {'fit': bfr['content_sha256'], 'test': btr['content_sha256']}
    identity = dependency_identity(args.remote, 'analysis', deps)
    def action(out, log, prior):
        # Paths are a data manifest, never executable content from an archive.
        inputs = out.parent/'ANALYSIS_INPUTS.json'
        immutable_json(inputs, {'data': str(data), 'fits': {k:str(v) for k,v in fits.items()},
                       'tests': {k:str(v) for k,v in tests.items()},
                       'baselines': {'fit': str(basefit), 'test': str(basetest)}})
        run_worker([sys.executable, code/'wiki_analysis.py', '--inputs', inputs,
                    '--output', out, '--spec', code/'SPEC.json'], log)
    return execute_unit(args.remote, 'analysis', 'all', identity, action, args.retry_failed)


def status(remote):
    remote = Path(remote)
    if not (remote/'PLAN.json').exists():
        return {'namespace': NAMESPACE, 'initialized': False, 'status_executes_science': False}
    _, spec, _ = plan_state(remote)
    keys = [('audit','all'), ('sampling','all'), ('preflight','all'), ('scaling','all'), ('baselines','all')]
    keys += [('train',unit_key(*v)) for v in expected_fits(spec)]
    keys += [('test',unit_key(*v)) for v in expected_fits(spec)]
    keys += [('baseline_test','all'), ('analysis','all')]
    phases = {}
    for phase, name in keys:
        root = remote/'results'/phase/name
        if (root/'RESULT.json').exists():
            result(remote, phase, name)
            value = 'complete_verified'
        elif (root/'attempts').exists() and any((root/'attempts').iterdir()):
            value = 'incomplete_attempt_preserved'
        else:
            value = 'not_started'
        phases[phase+'/'+name] = value
    return {'namespace': NAMESPACE, 'initialized': True, 'remote': str(remote),
            'frozen': (remote/'FROZEN.json').exists(),
            'selection_sealed': (remote/'SELECTION_SEALED.json').exists(),
            'phases': phases, 'all_complete': all(v == 'complete_verified' for v in phases.values()),
            'active_or_stale_lock_present': (remote/'ACTIVE_SESSION.json').exists(),
            'status_executes_science': False}


def export(remote, partial=False):
    remote = Path(remote)
    report = status(remote)
    require(partial or report.get('all_complete', False), 'Full export requires all sealed results; choose partial for a checkpoint')
    exports = remote/'exports'
    exports.mkdir(parents=True, exist_ok=True)
    name = 'Bounded_Wikipedia_'+('partial' if partial else 'full')+'_'+stamp()+'_'+uuid.uuid4().hex[:8]+'.zip'
    destination = exports/name
    files = {}
    # Raw publisher ZIP is re-downloadable and can be large; audit arrays, full
    # model checkpoints, candidate identities and all scientific evidence stay.
    excluded = {'exports', 'setup_diagnostics'}
    selected = []
    for path in sorted(remote.rglob('*')):
        rel = path.relative_to(remote)
        require(not path.is_symlink(), 'Linked evidence cannot be exported')
        if not path.is_file() or rel.parts[0] in excluded or rel.name in ('ACTIVE_SESSION.json','LAST_EXPORT.json'):
            continue
        if rel.as_posix() == 'source/tgbl-wiki-v2.zip':
            continue
        selected.append(path)
        files[rel.as_posix()] = sha(path)
    bundle_manifest = {'namespace': NAMESPACE, 'partial_requested': partial,
                       'all_complete': report.get('all_complete', False), 'files': files,
                       'exclusions': ['re-downloadable publisher ZIP', 'setup_diagnostics command-log copies; unit worker/failure logs retained', 'earlier exports'],
                       'status': report}
    latest = remote/'LAST_EXPORT.json'
    if latest.is_file():
        previous = read_json(latest)
        archived = Path(previous['archive'])
        if archived.is_file() and archived.parent.resolve() == exports.resolve():
            require(sha(archived) == previous['sha256'], 'Existing latest export changed')
            with zipfile.ZipFile(archived) as old_zip:
                old = json.loads(old_zip.read(remote.name+'/RETURN_MANIFEST.json'))
            if old['files'] == files and old['partial_requested'] == partial:
                print(json.dumps({**previous, 'existing_identical_export_reused': True}, indent=2), flush=True)
                return {**previous, 'existing_identical_export_reused': True}
    projected_export_bytes = sum(path.stat().st_size for path in selected)
    storage_limit = HARD_ARTIFACT_GIB
    if (remote/'FROZEN.json').is_file():
        storage_limit = min(storage_limit, read_json(remote/'FROZEN.json')['max_artifact_gib'])
    require(current_artifact_bytes(remote)+projected_export_bytes <= storage_limit*2**30,
            'A full uncompressed-copy export would exceed 20 GiB. Evidence is preserved; download existing files directly or request an explicit export-only amendment')
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in selected:
            archive.write(path, (remote.name/path.relative_to(remote)).as_posix())
        archive.writestr(remote.name+'/RETURN_MANIFEST.json', json.dumps(bundle_manifest, indent=2, sort_keys=True))
    with zipfile.ZipFile(destination) as archive:
        require(archive.testzip() is None, 'Return archive CRC failure')
    receipt = {'sha256': sha(destination), 'size_bytes': destination.stat().st_size,
               'path': str(destination), 'full_scientific_completion': report.get('all_complete', False)}
    immutable_json(Path(str(destination)+'.sha256.json'), receipt)
    pointer = {'archive': str(destination), 'receipt': str(destination)+'.sha256.json', **receipt}
    # This convenience pointer is not evidence. Earlier pointers are retained.
    if latest.exists():
        copy_exact(latest, exports/('LAST_EXPORT_'+stamp()+'_'+uuid.uuid4().hex[:8]+'.json'))
        latest.unlink()
    immutable_json(latest, pointer)
    print(json.dumps(pointer, indent=2), flush=True)
    return pointer


def main():
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['initialize','download','audit','import-audit','sampling','preflight','scaling','freeze',
                        'baselines','train','seal-selection','test','analyze','status','export'])
    for option in ('package','remote','work','source','parent-remote'):
        parser.add_argument('--'+option, type=Path, required=option in ('package','remote','work'))
    for option in ('execute','retry-failed','old-runtime-stopped','approve','approve-retention','partial'):
        parser.add_argument('--'+option, action='store_true')
    for option in ('plan-hash','audit-hash','sampling-hash','preflight-hash','scaling-hash','unit'):
        parser.add_argument('--'+option)
    parser.add_argument('--max-gpu-hours', type=float, default=0.)
    parser.add_argument('--max-artifact-gib', type=float, default=0.)
    args = parser.parse_args()
    if args.phase == 'status':
        print(json.dumps(status(args.remote), indent=2))
        return
    require(args.execute, 'Execution requires explicit notebook stage authorization')
    args.remote.mkdir(parents=True, exist_ok=True)
    with session_lock(args.remote, args.old_runtime_stopped):
        if args.phase == 'initialize': initialize(args.package, args.remote)
        elif args.phase == 'download': download_source(args.package, args.remote, args.work)
        elif args.phase == 'audit': cpu_audit(args)
        elif args.phase == 'import-audit':
            require(args.parent_remote is not None,'Supply the exact parent output directory')
            import_audit(args)
        elif args.phase == 'sampling': sample_queries(args)
        elif args.phase in ('preflight','scaling'): engineering(args)
        elif args.phase == 'freeze': freeze(args)
        elif args.phase == 'baselines': fit_baselines(args)
        elif args.phase == 'train': train(args)
        elif args.phase == 'seal-selection': seal_selection(args)
        elif args.phase == 'test': test(args)
        elif args.phase == 'analyze': analyze(args)
        elif args.phase == 'export': export(args.remote, args.partial)


if __name__ == '__main__':
    main()
