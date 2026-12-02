"""Independent G04 accuracy continuation CPU tests; no live operations."""
from copy import deepcopy
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-G04-accuracy/src/astra_loop"
SDK = ROOT / "milestones/astra-large-goals-20261116/staged-G04-accuracy/sdk"
PACKAGE = "src.astra_loop._g04_accuracy_independent_cpu"
package = ModuleType(PACKAGE); package.__path__ = [str(STAGE), str(ROOT / "src/astra_loop")]
sys.modules[PACKAGE] = package
def staged(name): return importlib.import_module(PACKAGE + "." + name)
helper, goal = staged("g04_accuracy_continuation"), staged("goal_runner")
def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value
native=load_file("_g04_accuracy_native_fixture",ROOT/"tests/G04-exact-continuation-fixtures.py")
read,write,ref=native.read,native.write,native.ref
SUP=ROOT/"milestones/astra-large-goals-20261116/recovery/G04-accuracy-model-supervisor.py"
supervisor=load_file("_g04_accuracy_supervisor_under_test",SUP)
old_supervisor_tests=load_file("_g04_accuracy_supervisor_fakes",ROOT/"milestones/astra-large-goals-20261116/tests/G04-model-supervisor-cpu.py")


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","-1")
    def deny(*a,**k): raise AssertionError("No network/process/model/SDK operation in CPU fixtures")
    monkeypatch.setattr(socket,"socket",deny);monkeypatch.setattr(subprocess,"Popen",deny);monkeypatch.setattr(subprocess,"run",deny)
    # The retained metadata fixture imports CPU Torch, whose import opens DLLs.
    # Network and process starts stay blocked, and no CUDA context may start.
    yield
    if 'torch' in sys.modules:assert not sys.modules['torch'].cuda.is_initialized()


def real_history_config():
    parent=read(ROOT/helper.PARENT_CONFIG)
    closurepath=ROOT/"docs/astra-trails/2026-11-17_G04/controller/second-physical-speed-incident-01/closure-and-preservation.json"
    closure=read(closurepath);config=deepcopy(parent)
    config['project_root']=str(ROOT)
    config['recovery']={k:deepcopy(v) for k,v in closure.items() if k.endswith('_ref')}
    config['recovery']['parent_closure_ref']=ref(closurepath)
    config['recovery']['incident_audit_ref']=ref(ROOT/'milestones/astra-large-goals-20261116/tests/G04-second-physical-speed-incident-audit.json')
    return config


def accuracy_state():
    return {'kind':'fixed_equal_physics_render_dt_v1','status':'verified',
       **dict.fromkeys(['requested_physics_dt_seconds','requested_rendering_dt_seconds','physics_dt_seconds','rendering_dt_seconds'],1/120),
       'equal_physics_render_periods':True,'native_steps_per_explicit_call':1,'configured_before_first_reset':True,
       'last_failure':None,'physical_speed_guarantee':False,
       'coverage':{'explicit_step_calls':0,'verified_single_native_steps':0,'internal_reset_and_camera_steps_covered':False},'last_step':None}


def preflight_fixture(folder):
    # Reuse record-construction only, never its old public startup verifier.
    original=native.staged;native.staged=staged
    try:v=native.physics_fixture(folder)
    finally:native.staged=original
    v.state=deepcopy(v.state);v.runtime=deepcopy(v.runtime)
    v.state['simulation_accuracy_policy']=accuracy_state()
    v.runtime['simulation']['simulation_accuracy_policy']=deepcopy(v.state['simulation_accuracy_policy'])
    v.state['tgs_velocity_policy']['physics_dt_seconds']=1/120
    v.runtime['simulation']['tgs_velocity_policy']['physics_dt_seconds']=1/120
    v.runtime['simulation']['physics_dt_seconds']=1/120
    report=read(v.report_ref['path'])
    for row in report['raw_refs']:
        p=v.folder/row['response_raw_ref']
        if row['path']=='/v1/state':p.write_text(json.dumps(v.state))
        if row['path']=='/v1/runtime-info':p.write_text(json.dumps(v.runtime))
    v.report_ref=ref(v.report_ref['path'])
    v.files=[{'relative_path':str(p.relative_to(v.folder)),'ref':ref(p)} for p in sorted(v.folder.rglob('*')) if p.is_file()]
    return v


def authority(folder):
    folder=folder/'project';folder.mkdir(parents=True)
    actual=read(ROOT/helper.PARENT_CONFIG);old={}
    actual_api=ROOT.parent/'headless-isaac-sim-api';fake_api=folder.parent/'headless-isaac-sim-api'
    for name,digest in actual['source_hashes'].items():
        src=Path(name) if Path(name).is_absolute() else ROOT/name
        dest=fake_api/src.relative_to(actual_api) if Path(name).is_absolute() else folder/name
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        old[str(dest) if Path(name).is_absolute() else name]=native.sha(dest)
    new=deepcopy(old)
    for name,source in [('src/astra_loop/goal_runner.py',STAGE/'goal_runner.py'),(str(fake_api/'worker/run_worker.py'),SDK/'worker/run_worker.py'),(str(fake_api/'scripts/start-worker.ps1'),SDK/'scripts/start-worker.ps1'),(helper.NEW_SOURCE,STAGE/'g04_accuracy_continuation.py'),(str(fake_api/'worker/simulation_accuracy_policy.py'),SDK/'worker/simulation_accuracy_policy.py')]:
        dest=Path(name) if Path(name).is_absolute() else folder/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);new[name]=native.sha(dest)
    proof=write(folder/'SYNTHETIC/proof.json',{'CPU_FIXTURE_ONLY':True})
    parent=deepcopy(actual);parent.update(project_root=str(folder),source_hashes=old,approved_speed_policy_ref=proof,approved_physics_repair_ref=proof)
    policy={'kind':helper.NUMERICAL_KIND,'approved':True,'source':'explicit_user_authorized_controller_repair','CPU_FIXTURE_ONLY':True,'source_hashes':new,'previous_numerical_policy_ref':proof,**helper.physical.NUMERICS,'physics_dt_seconds':1/120,'rendering_dt_seconds':1/120}
    policyref=write(folder/'SYNTHETIC/policy.json',policy)
    repair={'kind':helper.REPAIR_KIND,'approved':True,'source':'explicit_user_authorized_controller_repair','CPU_FIXTURE_ONLY':True,'source_hashes':new,'numerical_policy_ref':policyref,'previous_physics_repair_ref':proof,**helper.physical.NUMERICS,'physics_dt_seconds':1/120,'rendering_dt_seconds':1/120,**dict.fromkeys(['research_plan_ref','source_cpu_acceptance_ref','incident_audit_ref','supervisor_ref'],proof)}
    cfg={'project_root':str(folder),'source_hashes':new,'approved_speed_policy_ref':policyref,'approved_physics_repair_ref':write(folder/'SYNTHETIC/repair.json',repair),'recovery':{'incident_audit_ref':proof}}
    return NS(root=folder,config=cfg,parent=parent,policy=policy,repair=repair)


@pytest.fixture
def tiny(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'staged',staged)
    b=native.make_rig(tmp_path/'native',monkeypatch)
    prior=deepcopy(b.state);state=deepcopy(prior)
    actual=ROOT/helper.PARENT
    row=read(actual/'service/requests/g04-current-test-07/result.json')['result']
    state['results'].append(row);state['used_run_ids'].append(helper.RUN_ID)
    for p in (actual/'service/requests').iterdir():
        started=read(p/'started.json');state['requests'][p.name]={'sha256':started['sha256'],'receipt':read(p/'result.json')}
        b.bodies[p.name]=started['request']
    saved=tmp_path/'new07-activation.npy';np.save(saved,np.array([[1.,2.]],dtype=np.float32))
    state.update(counts=deepcopy(helper.COUNTS),counters=deepcopy(helper.COUNTERS),counter_sequence=51,
       accuracy_prior_state=prior,accuracy_historical_config=deepcopy(b.config),accuracy_parent_config={},accuracy_repair={'CPU_FIXTURE_ONLY':True},accuracy_policy={'CPU_FIXTURE_ONLY':True},parent_activation_hashes={str(saved.resolve()):native.sha(saved)})
    dummy=write(tmp_path/'SYNTHETIC-proof.json',{'CPU_FIXTURE_ONLY':True})
    b.config.update(_g04_accuracy_state=state,recovery={'parent_config_ref':dummy,'parent_closure_ref':dummy,'simulation_transition_ref':dummy},simulator={'CPU_FIXTURE_ONLY':True})
    monkeypatch.setattr(helper,'_approved_repair',lambda config,parent:(state['accuracy_repair'],state['accuracy_policy']))
    b.state=state;b.activation=saved
    return b


def restored(b):return read(helper.restore_g04_accuracy_continuation(b.config,b.service,b.robot,b.manager,b.root/'child')['path'])


def test_actual_history_authenticates_only_saved_parent_once():
    parent,state=helper._history(real_history_config())
    assert len(parent['source_hashes'])==45 and state['counts']==helper.COUNTS and state['counter_sequence']==51
    assert len(state['requests'])==26 and len(state['results'])==7 and len(state['candidates'])==6
    assert len(state['selected_tensor_hashes'])==8 and state['selected_weight_version_ref']['sha256']==helper.SELECTED_SHA256
    assert state['incoming_weight_version_ref']['sha256']==helper.physical.INCOMING_SHA256
    assert all(row['goal_met'] is None for row in state['results'])
    assert {r['run_id'] for r in state['results'] if r['run_id'] in ['g04-06','g04-current-07'] and not r['comparable']}=={'g04-06','g04-current-07'}
    assert any('g04-current-07' in name for name in state['parent_activation_hashes'])


def test_complete8_incoming_to_current_restores_once_and_preserves_full_history(tiny):
    b=tiny; pointers={n:a.__array_interface__['data'][0] for n,a in b.runtime.arrays.items()};namespace=set(b.service.namespace)
    proof=restored(b)
    assert proof['counts']==helper.COUNTS and proof['counter_sequence']==51 and proof['old_results']==7 and len(proof['old_request_ids'])==26
    assert proof['next_analysis_number']==8 and proof['next_rollout_number']==8 and proof['next_allowance_event']==15 and proof['next_counter_sequence']==52
    assert proof['ordinary_snapshot_used_as_goal_baseline'] is False and proof['second_model_allocated'] is False and proof['in_place_reload']
    assert len(proof['complete_cumulative_tensor_hashes'])==8 and len(proof['selected_overlay_application']['tensor_hashes'])==3 and b.manager.reload_sequence==6
    assert set(b.service.namespace)==namespace and not b.robot.calls and b.service.counts==helper.COUNTS
    assert pointers=={n:a.__array_interface__['data'][0] for n,a in b.runtime.arrays.items()}
    for tensor in b.state['selected_weight_snapshot']['tensors']:
        assert hashlib.sha256(b.runtime.read_weight(tensor['name']).tobytes()).hexdigest()==tensor['effective_tensor_sha256']
    b.manager.apply('baseline')
    for name in native.NAMES:np.testing.assert_array_equal(b.runtime.read_weight(name),b.incoming[name])
    b.manager.apply(native.IDS[0]);np.testing.assert_array_equal(b.runtime.read_weight(native.B),b.incoming[native.B]+.25)
    for name in native.L12:np.testing.assert_array_equal(b.runtime.read_weight(name),b.incoming[name])


def test_all26_cached_receipts_are_returned_without_new_calls_or_allowance(tiny):
    b=tiny;restored(b)
    with patch.object(b.service,'_dispatch',side_effect=AssertionError('Historical operation redispatched')):
        for request_id,entry in b.state['requests'].items():
            body=b.bodies[request_id]
            assert b.service.request(request_id,body['operation'],body['arguments'])==entry['receipt']
    assert b.service.counts==helper.COUNTS and not b.robot.calls and not b.service.stop.is_set()


@pytest.mark.parametrize('fault',['changed','unlisted'])
def test_saved_trial07_activation_reads_are_hash_bound_copy_only(tiny,tmp_path,fault):
    b=tiny;restored(b);a=b.service._load(str(b.activation));a[0,0]=999
    assert np.load(b.activation)[0,0]==1.
    p=b.activation
    if fault=='changed':np.save(p,np.zeros((1,2),dtype=np.float32))
    else:p=tmp_path/'not-accepted.npy';np.save(p,np.ones(1))
    with pytest.raises((ValueError,FileNotFoundError)):b.service._load(str(p))


@pytest.mark.parametrize('fault',['current_instead_of_incoming','selected_hash','candidate_blob','already_restored'])
def test_restore_faults_cannot_emit_ready_or_refund(tiny,fault):
    b=tiny
    if fault=='current_instead_of_incoming':b.runtime.arrays[native.DOWN][0,0]+=.5
    elif fault=='selected_hash':b.state['selected_tensor_hashes'][native.B]='0'*64
    elif fault=='candidate_blob':Path(b.state['candidates'][0]['record']['tensors'][0]['blob_ref']['path']).write_bytes(b'corrupt')
    else:restored(b)
    with pytest.raises((ValueError,FileExistsError)):restored(b)
    assert b.store.final_selected_ref is None and not b.robot.calls


def test_accepted_equal120_authority_full47_source_delta_and_numerics(tmp_path):
    a=authority(tmp_path);assert len(a.config['source_hashes'])==47
    assert helper._approved_repair(a.config,a.parent)==(a.repair,a.policy)


@pytest.mark.parametrize('fault',['dt','render','headroom','guard','source','unapproved','old_link','extra_source','file_changed'])
def test_new_accuracy_authority_or_source_drift_rejected(tmp_path,fault):
    a=authority(tmp_path);policy=deepcopy(a.policy);repair=deepcopy(a.repair)
    if fault=='dt':policy['physics_dt_seconds']=1/60
    elif fault=='render':repair['rendering_dt_seconds']=1/60
    elif fault=='headroom':policy['native_headroom_radians_per_second']=0
    elif fault=='guard':repair['guard_limit_radians_per_second']=.1
    elif fault=='source':repair['source']='not_user_authorized'
    elif fault=='unapproved':policy['approved']=False
    elif fault=='old_link':repair['previous_physics_repair_ref']={}
    elif fault=='extra_source':a.config['source_hashes']['unaccepted.py']='0'*64
    else:(a.root/'src/astra_loop/weight_versions.py').write_text('tampered')
    a.config['approved_speed_policy_ref']=write(a.root/'SYNTHETIC/bad-policy.json',policy);repair['numerical_policy_ref']=a.config['approved_speed_policy_ref']
    a.config['approved_physics_repair_ref']=write(a.root/'SYNTHETIC/bad-repair.json',repair)
    with pytest.raises((ValueError,KeyError)):helper._approved_repair(a.config,a.parent)


def test_exact120_metadata_passes_without_rewriting_any_raw_state(tmp_path):
    v=preflight_fixture(tmp_path);before=(deepcopy(v.state),deepcopy(v.runtime))
    helper._accuracy_physics(v.state,v.runtime,v.repair)
    assert (v.state,v.runtime)==before
    helper._preflight(tmp_path,v.report_ref,v.state,v.pid,v.repair,v.files)


@pytest.mark.parametrize('fault',['render60','wrong_worker','nonempty_GET','added_file','joint_pose'])
def test_changed_actual_accuracy_preflight_or_raw_inventory_rejected(tmp_path,fault):
    v=preflight_fixture(tmp_path);report=read(v.report_ref['path'])
    if fault=='render60':v.state['simulation_accuracy_policy']['rendering_dt_seconds']=1/60
    elif fault=='wrong_worker':
        p=v.folder/report['raw_refs'][1]['response_raw_ref'];r=read(p);r['process']['pid']+=1;p.write_text(json.dumps(r))
    elif fault=='nonempty_GET':(v.folder/report['raw_refs'][0]['request_raw_ref']).write_text('{}')
    elif fault=='added_file':(v.folder/'unlisted.txt').write_text('extra')
    else:
        p=v.folder/report['starting_state_raw_ref'];r=read(p);r['joints'][0]['position']+=.1;p.write_text(json.dumps(r))
    with pytest.raises(ValueError):helper._preflight(tmp_path,v.report_ref,v.state,v.pid,v.repair,v.files)


def accuracy_supervisor_fixture(folder):
    old=old_supervisor_tests.Fixture
    class Fixture(old):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);self.runner_output=self.root/supervisor.RUNNER_OUTPUT
            self.config.update(output_directory=str(self.runner_output),recovery={'kind':supervisor.RECOVERY_KIND,'attempt_id':supervisor.ATTEMPT})
            self.config_path.write_text(json.dumps(self.config));r=read(self.ready_path);r['config_sha256']=native.sha(self.config_path);self.ready_path.write_text(json.dumps(r))
            self.claim_path=self.root/'logs/astra-goal-experiments/claims'/supervisor.CLAIM_NAME
    return Fixture


@pytest.mark.parametrize('name',['complete','exit_distinction','missing_model','spawn_failure','no_duplicate'])
def test_actual_accuracy_supervisor_injected_process_contract(tmp_path,monkeypatch,name):
    monkeypatch.setattr(old_supervisor_tests,'Fixture',accuracy_supervisor_fixture(tmp_path))
    monkeypatch.setattr(old_supervisor_tests,'module',supervisor)
    getattr(old_supervisor_tests,name)(tmp_path)


@pytest.mark.parametrize('fault',['old_kind','old_attempt','old_output','consumed_accuracy_claim'])
def test_supervisor_new_fixed_accuracy_claim_and_config_only(tmp_path,fault):
    f=accuracy_supervisor_fixture(tmp_path)(tmp_path)
    if fault=='old_kind':f.config['recovery']['kind']='G04_exact_state_idle_model_restart_v1'
    elif fault=='old_attempt':f.config['recovery']['attempt_id']='model-idle-restart-01'
    elif fault=='old_output':f.config['output_directory']=str(f.root/'docs/astra-trails/2026-11-17_G04/runner-model-idle-restart-01')
    else:f.claim_path.parent.mkdir(parents=True);f.claim_path.write_text('old consumed accuracy claim')
    f.config_path.write_text(json.dumps(f.config));r=read(f.ready_path);r['config_sha256']=native.sha(f.config_path);f.ready_path.write_text(json.dumps(r))
    with pytest.raises((ValueError,FileExistsError)):supervisor.supervise(f.config_path,f.ready_path,native.sha(f.ready_path),f.evidence,project_root=f.root,process_api=f.api,popen_fn=f.popen,sleep_fn=f.sleep,clock_fn=f.clock)
    assert not f.calls


def test_supervisor_unchanged_lifecycle_retains_prior_independent_evidence():
    old=ROOT/'milestones/astra-large-goals-20261116/recovery/G04-model-supervisor.py'
    def functions(path):return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(path.read_text()).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
    a,b=functions(old),functions(SUP)
    assert set(a)==set(b) and all(a[k]==b[k] for k in a if k!='_inputs')
    prior=ROOT/'milestones/astra-large-goals-20261116/tests/G04-model-supervisor-cpu-report.json'
    assert native.sha(prior)=='328a802d1e37b20dc086ee0db6c0254d4d5615bb66939248d7a475548bb1f179'


@pytest.mark.parametrize('fault',['kind','attempt','reasoning','claim','output'])
def test_public_entry_is_fixed_single_attempt_and_rejects_reuse_before_history(tmp_path,monkeypatch,fault):
    c=read(ROOT/helper.PARENT_CONFIG)
    c.update(project_root=str(tmp_path),output_directory=str(tmp_path/helper.OUTPUT),starting_version='baseline')
    c['recovery'].update(kind=helper.KIND,attempt_id=helper.ATTEMPT,parent_experiment_id=helper.EXPERIMENT,parent_output_directory=str(tmp_path/helper.PARENT))
    if fault=='kind':c['recovery']['kind']='generic_resume'
    elif fault=='attempt':c['recovery']['attempt_id']='model-idle-restart-01'
    elif fault=='reasoning':c['reasoning_enabled']=False
    elif fault=='claim':p=helper.continuation_claim_path(c);p.parent.mkdir(parents=True);p.write_text('consumed')
    else:(tmp_path/helper.OUTPUT).mkdir(parents=True)
    monkeypatch.setattr(helper,'_history',lambda *_:(_ for _ in ()).throw(AssertionError('Historical restoration must not start')))
    with pytest.raises((ValueError,FileExistsError)):helper.verify_g04_accuracy_continuation(c,process_fn=lambda _:None,listeners_fn=lambda _:[])


def transition_fixture(folder,monkeypatch):
    a=authority(folder/'authority');v=preflight_fixture(folder/'preflight')
    parent=deepcopy(a.parent);c=a.config;c.update(port=8767,simulator=deepcopy(parent['simulator']))
    c['simulator']['worker'].update(pid=55085,native_creation='134393810250799592')
    for k in ['scene','environment_spec','movement_policy_ref']:c[k]=write(a.root/('SYNTHETIC-'+k+'.json'),{'CPU_FIXTURE_ONLY':True})
    oldstate=read(ROOT/helper.PARENT/'runs/g04-current-07/goal-result.json')['final_state']
    state={'results':[{'final_state':oldstate}]}
    for name in ['service/ended.json','runner-stopped.json']:
        p=a.root/helper.PARENT/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/helper.PARENT/name,p)
    exitproof={'identity':helper.PARENT_IDENTITY,'native_model_exit_code':0,'launcher_exit_code':0,
       **dict.fromkeys(['exact_process_absent','port8767_closed','os_lock_free','model_resources_released','handlers_drained','parent_not_finished','weights_verified'],True),
       'ended_ref':ref(a.root/helper.PARENT/'service/ended.json'),'runner_stopped_ref':ref(a.root/helper.PARENT/'runner-stopped.json'),'CPU_FIXTURE_ONLY':True}
    old_control=write(a.root/'old-control.json',{'CPU_FIXTURE_ONLY':True});new_control=write(a.root/'new-control.json',{'CPU_FIXTURE_ONLY':True})
    v.runtime['process']['pid']=55085
    report=read(v.report_ref['path']);(v.folder/report['raw_refs'][1]['response_raw_ref']).write_text(json.dumps(v.runtime))
    v.files=[{'relative_path':str(p.relative_to(v.folder)),'ref':ref(p)} for p in sorted(v.folder.rglob('*')) if p.is_file()]
    tr={'kind':helper.TRANSITION_KIND,'old_simulator':parent['simulator'],'new_simulator':c['simulator'],
       **{k:c[k] for k in ['scene','environment_spec','movement_policy_ref','source_hashes','approved_physics_repair_ref','approved_speed_policy_ref']},
       'old_control_reconciliation_ref':old_control,'new_control_reconciliation_ref':new_control,
       **dict.fromkeys(['user_authorized','no_explicit_robot_motion_during_transition','old_partial_runs_stay_uncomparable','next_reset_is_normal_counted_rollout','root_usd_unchanged'],True),
       'old_simulator_shutdown':{'worker':{'identity':{k:parent['simulator']['worker'][k] for k in ['pid','native_creation']},'exact_process_absent':True}},
       'new_runtime_ref':write(a.root/'runtime.json',v.runtime),'new_preflight_ref':v.report_ref,'new_preflight_files':v.files,
       'new_simulator_receipt_ref':write(a.root/'launch.json',{'simulator':c['simulator'],'worker_launch_count':1,'max_joint_speed':.1,'no_explicit_robot_motion':True,'approved_physics_repair_ref':c['approved_physics_repair_ref'],'approved_speed_policy_ref':c['approved_speed_policy_ref']})}
    c['recovery'].update(parent_exit_lock_ref=write(a.root/'exit-proof.json',exitproof),current_control_reconciliation_ref=old_control,simulation_transition_ref=write(a.root/'transition.json',tr))
    monkeypatch.setattr(helper,'_control',lambda root,reference,simulator:{'after_state':oldstate if reference==old_control else v.state})
    def process(pid):
        if pid in [helper.PARENT_IDENTITY['pid'],parent['simulator']['worker']['pid']]:return None
        return next(({'creation_time':str(p['native_creation'])} for p in c['simulator'].values() if isinstance(p,dict) and p['pid']==pid),None)
    def listeners(port):return [{'pid':p['pid'],'creation_time':str(p['native_creation']),'address':'127.0.0.1'} for p in c['simulator'].values() if isinstance(p,dict) and p['port']==port]
    return NS(config=c,parent=parent,state=state,repair=a.repair,process=process,listeners=listeners,tr=tr,v=v,root=a.root)


@pytest.mark.parametrize('fault',[None,'old_model_live','wrong_transition_kind','new_API','accuracy_steps','render60'])
def test_actual_transition_gate_valid_and_rejects_process_profile_or_lineage_drift(tmp_path,monkeypatch,fault):
    t=transition_fixture(tmp_path,monkeypatch)
    if fault=='wrong_transition_kind':t.tr['kind']='unrelated_transition';t.config['recovery']['simulation_transition_ref']=write(t.root/'badtransition.json',t.tr)
    elif fault=='new_API':t.config['simulator']['api']['pid']+=1
    elif fault=='accuracy_steps':t.v.state['simulation_accuracy_policy']['coverage']['explicit_step_calls']=1
    elif fault=='render60':t.v.state['simulation_accuracy_policy']['rendering_dt_seconds']=1/60
    proc=(lambda pid:{'creation_time':helper.PARENT_IDENTITY['native_creation']} if pid==helper.PARENT_IDENTITY['pid'] else t.process(pid)) if fault=='old_model_live' else t.process
    if fault is None:
        actual=helper._transition(t.config,t.parent,t.state,t.repair,proc,t.listeners);assert actual==t.v.state
    else:
        with pytest.raises(ValueError):helper._transition(t.config,t.parent,t.state,t.repair,proc,t.listeners)


@pytest.mark.parametrize('refund',[False,True])
def test_public_verifier_composes_accepted_source_transition_and_exact_budget_without_claim(tmp_path,monkeypatch,refund):
    t=transition_fixture(tmp_path,monkeypatch);c=t.config
    c.update(experiment_id=helper.EXPERIMENT,goal=deepcopy(t.parent['goal']),reasoning_enabled=True,starting_version='baseline',output_directory=str(t.root/helper.OUTPUT),incoming_weight_version_ref=deepcopy(t.parent['incoming_weight_version_ref']),predecessor_final_judgment_ref=deepcopy(t.parent['predecessor_final_judgment_ref']))
    c['recovery'].update(kind=helper.KIND,attempt_id=helper.ATTEMPT,parent_experiment_id=helper.EXPERIMENT,parent_output_directory=str(t.root/helper.PARENT),restore_counts=deepcopy(helper.COUNTS),restore_counters=deepcopy(helper.COUNTERS),counter_sequence=51,selected_version=helper.physical.SELECTED)
    if refund:c['recovery']['restore_counts']['model_tests']=6
    monkeypatch.setattr(helper,'_history',lambda config:(t.parent,t.state))
    if refund:
        with pytest.raises(ValueError):helper.verify_g04_accuracy_continuation(c,process_fn=t.process,listeners_fn=t.listeners)
    else:
        assert helper.verify_g04_accuracy_continuation(c,process_fn=t.process,listeners_fn=t.listeners) is c['_g04_accuracy_state']
    assert not helper.continuation_claim_path(c).exists() and not (t.root/helper.OUTPUT).exists()
