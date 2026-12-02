"""Pure future-G05 handoff input checks; never call either program's main."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

ROOT=Path(__file__).resolve().parents[1]
M=ROOT/'milestones/astra-large-goals-20261116'
HELPER=M/'recovery/prepare-G05-after-accuracy-G04.py'
SUP=M/'recovery/G05-model-supervisor.py'
TEMPLATE=M/'configs/G05-continuous-reasoning-numeric.template.json'
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from src.astra_loop.checkpoint_runtime import checked_reference,resolve_path
from src.astra_loop.general_goal import goal_fields,validate_goal
from src.astra_loop.run_logs import file_hash,reference


@pytest.fixture(autouse=True)
def no_live_operations(monkeypatch):
    def forbidden(*a,**k): raise AssertionError('No network, processes, control or runtime in future-handoff checks')
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    monkeypatch.setattr(socket,'create_connection',forbidden)
    monkeypatch.setattr(subprocess,'Popen',forbidden)


def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value),encoding='utf-8')
    return reference(p)


def pure_helper():
    # Select only pure file/input functions; importing the future script before
    # its runtime activation would otherwise depend on the staged-only helper.
    tree=ast.parse(HELPER.read_text())
    names={'read','require','inventory','_start_images','next_config'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    ns={'ROOT':ROOT,'Path':Path,'json':json,'deepcopy':deepcopy,'file_hash':file_hash,
        'checked_reference':checked_reference,'reference':reference,'goal_fields':goal_fields,
        'validate_goal':validate_goal,'REVIEWED_TEMPLATE_SHA256':'a79ce940811c4bed997ce5332d560b4b4283314bafc916b4b986fe8e82f220ec',
        'UNCHANGED':('checkpoint','checkpoint_acceptance','training_config','encoded_manifest','architecture_facts','environment_spec','scene','manual_refs','movement_policy_ref','allowances','per_test_caps','reasoning_enabled','device','host','port','starting_version')}
    exec(compile(tree,str(HELPER),'exec'),ns)
    return ns


def supervisor():
    spec=importlib.util.spec_from_file_location('_future_g05_supervisor_input_check',SUP)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def supervisor_inputs(tmp_path):
    s=supervisor()
    launcher=tmp_path/'scripts/start-astra-goal-runner.ps1'
    launcher.parent.mkdir();launcher.write_text('DISPOSABLE_NOT_EXECUTED')
    c={'project_root':str(tmp_path),'experiment_id':s.EXPERIMENT,'goal':{'case_id':'G05'},
        'output_directory':str(tmp_path/s.RUNNER_OUTPUT),'reasoning_enabled':True,
        'checkpoint':{'path':'SYNTHETIC_CHECKPOINT'},'allowances':{'python_executions':300,'model_tests':50},
        'source_hashes':{'scripts/start-astra-goal-runner.ps1':file_hash(launcher)}}
    cp=tmp_path/'config.json';cr=write(cp,c)
    rp=tmp_path/'root-ready.json';rr=write(rp,{'schema_version':1,'status':'ROOT_READY_ASTRA_JOINT_GOAL_RUNNER',
        'experiment_id':s.EXPERIMENT,'config_sha256':cr['sha256'],'source_hashes':c['source_hashes']})
    return s,c,cp,cr,rp,rr


def test_exact_reviewed_future_sources_and_unexecuted_entry_points():
    assert file_hash(HELPER)=='fd1f86f51703ba0e61286470e968c576ad0ba86310a19c262d618f196ff7f36e'
    assert file_hash(SUP)=='19691cebbfb8d550c7ecf00104d080629cc4ab2a269fcc2e9c8894d4d0a6f348'
    assert file_hash(TEMPLATE)=='a79ce940811c4bed997ce5332d560b4b4283314bafc916b4b986fe8e82f220ec'
    a=ast.parse(HELPER.read_text());b=ast.parse(SUP.read_text())
    assert any(isinstance(x,ast.If) and ast.unparse(x.test)=="__name__ == '__main__'" for x in a.body)
    assert any(isinstance(x,ast.If) and ast.unparse(x.test)=="__name__ == '__main__'" for x in b.body)


def test_actual_saved_start_views_resolve_original_or_identical_input_copies():
    h=pure_helper()
    p=ROOT/'docs/astra-trails/2026-11-17_G04/runner-01/runs/g04-05/goal-result.json'
    measured=json.loads(p.read_bytes())
    original,copies=h['_start_images'](measured)
    assert len(original)==len(copies)==2
    assert [r['sha256'] for r in original]==[r['sha256'] for r in copies]
    assert original!=copies
    assert all(Path(r['path']).is_file() for r in original+copies)


def test_next_ordinary_goal_keeps_own_sweep_and_fresh_budgets_binds_actual_profile(monkeypatch):
    h=pure_helper();template=json.loads(TEMPLATE.read_bytes())
    previous=deepcopy(template)
    previous.update(experiment_id='large-G04-20261116-01',goal={'case_id':'G04'},
        source_hashes={'current_runtime_47pins':'SYNTHETIC_EXACT_SOURCE_MAP'},
        simulator={'api_origin':'http://127.0.0.1:8765','worker':{'pid':876543,'native_creation':'SYNTHETIC_NEW_BIRTH'},'api':{'pid':11956}},
        approved_speed_policy_ref={'path':'CURRENT120_SPEED','sha256':'SYNTHETIC'},
        approved_physics_repair_ref={'path':'CURRENT120_PHYSICS','sha256':'SYNTHETIC'},
        recovery={'restore_counts':{'python_executions':7,'model_tests':7}})
    final={'final_ref':{'path':'ACTUAL_G04_FINAL_SELECTED','sha256':'SYNTHETIC'},
        'judgment_ref':{'path':'ACTUAL_G04_JUDGMENT','sha256':'SYNTHETIC'},
        'report_ref':{'path':'ACTUAL_G04_REPORT','sha256':'SYNTHETIC'},
        'supervisor_exit_ref':{'path':'ACTUAL_NATIVE_EXIT0','sha256':'SYNTHETIC'}}
    calls=[]
    h['_verify_continuous_lineage']=lambda c,d,g:calls.append((deepcopy(c),deepcopy(d),deepcopy(g)))
    cfg=h['next_config'](previous,TEMPLATE,NS(goal_date='2026-11-17'),final)
    assert cfg['goal']==template['goal'] and cfg['goal']['kind']=='joint_sweep'
    assert cfg['goal_definition_ref']['sha256']=='f159eb70a70d11bf8fdac334287c2c706b62e72755fc473a1c70718a9703ab52'
    assert cfg['allowances']=={'python_executions':300,'model_tests':50}
    assert cfg['per_test_caps']=={'motor_dispatches':160,'decisions':256,'wall_seconds':3600}
    assert cfg['reasoning_enabled'] is True and cfg['starting_version']=='baseline' and 'recovery' not in cfg
    assert cfg['source_hashes']==previous['source_hashes'] and cfg['simulator']==previous['simulator']
    assert cfg['incoming_weight_version_ref']==cfg['starting_weight_lineage']['carried_edits']==final['final_ref']
    assert cfg['predecessor_final_judgment_ref']==final['judgment_ref']
    assert cfg['expected_predecessor_experiment_id']=='large-G04-20261116-01'
    assert cfg['issue_context']['model_findings']==template['issue_context']['model_findings']
    assert cfg['issue_context']['current_physics_repair_ref']==previous['approved_physics_repair_ref']
    assert cfg['issue_context']['physics_dt_seconds']==cfg['issue_context']['rendering_dt_seconds']==1/120
    assert len(calls)==1 and goal_fields(calls[0][2])==goal_fields(template['goal'])
    assert str(cfg['output_directory']).endswith('2026-11-17_G05\\runner-01')


@pytest.mark.parametrize('fault',['reasoning','allowance','caps','recovery'])
def test_next_goal_rejects_unapproved_approval_or_legacy_recovery_mismatch(fault):
    h=pure_helper();previous=json.loads(TEMPLATE.read_bytes())
    if fault=='reasoning':previous['reasoning_enabled']=False
    elif fault=='allowance':previous['allowances']['model_tests']=51
    elif fault=='caps':previous['per_test_caps']['motor_dispatches']=161
    else:
        # This fixture checks the pinned historical template itself stays
        # ordinary: its actual hash already rejects an altered recovery field.
        h['REVIEWED_TEMPLATE_SHA256']='0'*64
    with pytest.raises(ValueError):h['next_config'](previous,TEMPLATE,NS(goal_date='2026-11-17'),{})


def test_supervisor_accepts_only_fresh_ordinary_G05_inputs(tmp_path):
    s,c,cp,cr,rp,rr=supervisor_inputs(tmp_path)
    result=s._inputs(cp,rp,rr['sha256'],tmp_path)
    assert result[-1].name=='large-G05-20261116-01.json'
    assert result[-2]==tmp_path/'docs/astra-trails/2026-11-17_G05/runner-01'
    argv=s.launcher_argv(tmp_path,cp,rp,rr['sha256'])
    assert argv[-6:]==['-Config',str(cp),'-Ready',str(rp),'-ReadySha256',rr['sha256']]


@pytest.mark.parametrize('fault',['G04','recovery','reasoning','old_output','claimed'])
def test_supervisor_rejects_prior_goal_recovery_or_consumed_inputs(tmp_path,fault):
    s,c,cp,cr,rp,rr=supervisor_inputs(tmp_path)
    if fault=='G04':c['goal']['case_id']='G04'
    elif fault=='recovery':c['recovery']={'kind':'G04_exact_state_accuracy_continuation_v1'}
    elif fault=='reasoning':c['reasoning_enabled']=False
    elif fault=='old_output':c['output_directory']=str(tmp_path/'docs/astra-trails/2026-11-17_G04/runner-accuracy-repair-01')
    else:write(tmp_path/'logs/astra-goal-experiments/claims'/s.CLAIM_NAME,{'consumed':True})
    cr=write(cp,c);ready=json.loads(rp.read_bytes());ready['config_sha256']=cr['sha256'];rr=write(rp,ready)
    with pytest.raises((ValueError,FileExistsError)):s._inputs(cp,rp,rr['sha256'],tmp_path)


@pytest.mark.parametrize('old_goal',[None,'ready_G04','claim_G04'])
def test_actual_model_handle_requires_G05_ready_and_claim(tmp_path,old_goal):
    s,c,cp,cr,rp,rr=supervisor_inputs(tmp_path)
    identity={'pid':43210,'native_creation':'134000000000000000','instance_id':'SYNTHETIC_ID'}
    runtime={'identity':identity,'experiment_id':s.EXPERIMENT,'goal_id':'G05','checkpoint':c['checkpoint'],
        'allowances':c['allowances'],'reasoning_enabled':True}
    claim={'identity':identity,'experiment_id':s.EXPERIMENT,'goal_id':'G05','config_sha256':cr['sha256'],
        'output_directory':c['output_directory'],'allowances':c['allowances']}
    if old_goal=='ready_G04':runtime['goal_id']='G04'
    if old_goal=='claim_G04':claim['goal_id']='G04'
    runtime_path=tmp_path/'runtime-ready.json';claim_path=tmp_path/'claim.json'
    write(runtime_path,runtime);write(claim_path,claim)
    calls=[]
    handle=NS(identity={'pid':identity['pid'],'native_creation':identity['native_creation']},close=lambda:None)
    api=NS(open=lambda pid,expected_creation:(calls.append((pid,expected_creation)),handle)[1])
    if old_goal:
        with pytest.raises(ValueError):s._model_handle(api,runtime_path,claim_path,c,cr,Path(c['output_directory']))
        assert not calls
    else:
        result=s._model_handle(api,runtime_path,claim_path,c,cr,Path(c['output_directory']))
        assert result[0] is handle and result[1]==identity
        assert calls==[(identity['pid'],identity['native_creation'])]


def test_supervisor_core_lifetime_unchanged_except_ordinary_G05_binding_and_record_tags():
    old=M/'recovery/G04-accuracy-model-supervisor.py'
    def functions(path):
        tree=ast.parse(path.read_text())
        class Normalize(ast.NodeTransformer):
            def visit_Constant(self,node):
                if isinstance(node.value,str):node.value=node.value.replace('G05','G04')
                return node
        tree=Normalize().visit(tree)
        return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a,b=functions(old),functions(SUP)
    assert set(a)==set(b)
    assert all(a[name]==b[name] for name in a if name!='_inputs')
