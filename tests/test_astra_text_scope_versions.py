"""CPU-only checks for the user-approved internal-language editing scope."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from src.astra_loop.run_logs import read_reference, reference

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "milestones/astra-large-goals-20261116/staged-stop-priority"
ALIAS = "src.astra_loop._stop_priority_cpu"
PREFIX = "backbone.base_model.model.model.language_model.layers."


def staged(name):
    if ALIAS not in sys.modules:
        package = ModuleType(ALIAS)
        package.__package__ = ALIAS
        package.__path__ = [str(STAGE), str(ROOT / "src/astra_loop")]
        sys.modules[ALIAS] = package
    return importlib.import_module(ALIAS + "." + name)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Module()
        self.mlp.down_proj.base_layer = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Module()
        self.self_attn.q_proj.base_layer = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        self.self_attn.q_proj.lora_A = nn.ModuleDict({"default": nn.Linear(4, 2, bias=False, dtype=torch.float32)})
        self.linear_attn = nn.Module()
        self.linear_attn.conv1d = nn.Conv1d(4, 4, 3, groups=4, bias=False, dtype=torch.bfloat16)
        self.input_layernorm = nn.LayerNorm(4, dtype=torch.float32)
        self.post_attention_layernorm = nn.LayerNorm(4, dtype=torch.bfloat16)


class TextScopeRuntime:
    """24 tiny text blocks with real parameter paths, ranks and native dtypes."""
    def __init__(self):
        self.model = nn.Module()
        cursor = self.model
        for component in ("backbone", "base_model", "model", "model", "language_model"):
            child = nn.Module()
            setattr(cursor, component, child)
            cursor = child
        cursor.layers = nn.ModuleList([Block() for _ in range(24)])
        cursor.embed_tokens = nn.Embedding(8, 4, dtype=torch.float32)
        cursor.norm = nn.LayerNorm(4, dtype=torch.float32)
        self.model.head = nn.Linear(4, 9, dtype=torch.float32)
        self.model.visual = nn.Linear(4, 4, dtype=torch.bfloat16)
        self.model.lm_head = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(1.)
                parameter.requires_grad_(False)
        self.identity = {"checkpoint": {"path": "CPU_DISPOSABLE_ORIGINAL", "manifest_sha256": "fixture-original"},
                         "weight_only": True, "training_state_deserialized": False}
        self.version_id, self.clear_calls = "baseline", 0

    def architecture(self):
        parameters = dict(self.model.named_parameters())
        return {"language_layer_count": 24,
                "layers": [{"index": index, "mlp_outgoing_parameter": PREFIX + str(index) + ".mlp.down_proj.base_layer.weight",
                            "shape": list(parameters[PREFIX + str(index) + ".mlp.down_proj.base_layer.weight"].shape),
                            "dtype": "torch.bfloat16", "output_width": parameters[PREFIX + str(index) + ".mlp.down_proj.base_layer.weight"].shape[0],
                            "intermediate_units": parameters[PREFIX + str(index) + ".mlp.down_proj.base_layer.weight"].shape[1]}
                           for index in range(24)],
                "parameters": [{"name": name, "shape": list(p.shape), "dtype": str(p.dtype), "numel": p.numel(), "alias_of": None}
                               for name, p in self.model.named_parameters()], "action_head": {"editable": False}}

    def read_weight(self, name):
        return dict(self.model.named_parameters())[name].detach().cpu().float().numpy().copy()

    def _clear_positions(self):
        self.clear_calls += 1


class TextScopeVersionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1")
        self.assertFalse(torch.cuda.is_initialized())
        self.temp = tempfile.TemporaryDirectory(prefix="astra-text-scope-cpu-")
        self.addCleanup(self.temp.cleanup)
        self.root, self.index = Path(self.temp.name), 0
        for target in ("socket.socket", "subprocess.Popen", "subprocess.run"):
            guard = patch(target, side_effect=AssertionError("No network/process starts in text-scope fixtures"))
            guard.start()
            self.addCleanup(guard.stop)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    @staticmethod
    def bits(runtime):
        return {name: p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                for name, p in runtime.model.named_parameters()}

    def manager(self):
        self.index += 1
        runtime = TextScopeRuntime()
        manager = staged("goal_runner").GoalCandidateManager(runtime, self.root / f"candidates-{self.index}", "FULL",
                                                              analysis_admitted=lambda: True)
        return runtime, manager

    def store(self,runtime,manager):
        self.index+=1
        value=staged("weight_versions").WeightVersionStore(runtime,manager,self.root/f"versions-{self.index}",
                                                          original_checkpoint=runtime.identity["checkpoint"])
        manager.weight_versions=value
        return value

    def test_attention_norm_convolution_and_lora_edit_in_native_dtypes_without_new_model(self):
        runtime,manager=self.manager()
        original=self.bits(runtime)
        names=[PREFIX+"0.self_attn.q_proj.base_layer.weight",PREFIX+"1.input_layernorm.weight",
               PREFIX+"2.linear_attn.conv1d.weight",PREFIX+"23.self_attn.q_proj.lora_A.default.weight"]
        replacements={name:runtime.read_weight(name) for name in names}
        for index,(name,array) in enumerate(replacements.items()):array.flat[0]=1.0001 if index in (1,3) else 1.25
        pointers={name:p.data_ptr() for name,p in runtime.model.named_parameters()}
        model=runtime.model
        proposal=manager.propose_tensors("native-mixed",replacements)
        self.assertEqual(proposal["effective_changes"],4)
        self.assertEqual(self.bits(runtime),original)
        proof=manager.apply("native-mixed")
        self.assertIs(runtime.model,model)
        self.assertEqual({name:p.data_ptr() for name,p in runtime.model.named_parameters()},pointers)
        self.assertTrue(proof["in_place_reload"])
        self.assertFalse(proof["second_model_allocated"])
        for name,values in replacements.items():
            parameter=dict(runtime.model.named_parameters())[name]
            expected=torch.tensor(values,dtype=parameter.dtype).float().numpy()
            np.testing.assert_array_equal(runtime.read_weight(name),expected)
        self.assertEqual(runtime.read_weight(names[1]).view(np.uint32).flat[0],replacements[names[1]].view(np.uint32).flat[0])
        for name,bits in original.items():
            if name not in replacements:self.assertEqual(self.bits(runtime)[name],bits)

    def test_every_actual_text_block_is_editable_but_protected_families_and_fake25th_block_are_denied(self):
        runtime,manager=self.manager()
        edited={PREFIX+str(index)+".input_layernorm.weight":np.full(4,1.25,dtype=np.float32) for index in range(24)}
        manager.propose_tensors("all24",edited)
        manager.apply("all24")
        for name in edited:np.testing.assert_array_equal(runtime.read_weight(name),edited[name])
        protected=("head.weight","head.bias","visual.weight","lm_head.weight",
                   "backbone.base_model.model.model.language_model.embed_tokens.weight",
                   "backbone.base_model.model.model.language_model.norm.weight",
                   PREFIX+"24.input_layernorm.weight")
        before=self.bits(runtime)
        for index,name in enumerate(protected):
            with self.subTest(name=name),self.assertRaises(ValueError):
                manager.propose_tensors(f"protected-{index}",{name:np.ones(4,dtype=np.float32)})
        self.assertEqual(self.bits(runtime),before)

    def test_wrong_shape_nonfinite_and_protected_mixed_payloads_fail_before_manifest_or_weights(self):
        runtime,manager=self.manager()
        name=PREFIX+"0.input_layernorm.weight"
        before=self.bits(runtime)
        for index,payload in enumerate(({name:np.zeros((2,2),dtype=np.float32)},
                                        {name:np.array([1.,float('nan'),1.,1.],dtype=np.float32)},
                                        {name:np.full(4,1.25,dtype=np.float32),"head.weight":np.zeros((9,4),dtype=np.float32)})):
            with self.subTest(index=index),self.assertRaises(ValueError):manager.propose_tensors(f"bad-{index}",payload)
            self.assertNotIn(f"bad-{index}",manager.candidates)
            self.assertFalse((manager.directory/f"bad-{index}.json").exists())
        self.assertEqual(self.bits(runtime),before)

    def test_complete_goal_overlay_omits_local_edits_but_selecting_baseline_restores_all_native_bits(self):
        runtime,manager=self.manager()
        original=self.bits(runtime)
        attention=PREFIX+"0.self_attn.q_proj.base_layer.weight"
        norm=PREFIX+"1.input_layernorm.weight"
        manager.propose_tensors("attention",{attention:np.full((4,4),1.25,dtype=np.float32)})
        manager.propose_tensors("norm",{norm:np.full(4,1.0001,dtype=np.float32)})
        manager.apply("attention")
        manager.apply("norm")
        self.assertEqual(self.bits(runtime)[attention],original[attention])
        self.assertNotEqual(self.bits(runtime)[norm],original[norm])
        manager.apply("baseline")
        self.assertEqual(self.bits(runtime),original)
        for identifier in ("attention","norm"):
            with self.assertRaises(ValueError):manager.discard(identifier)
            self.assertTrue((manager.directory/f"{identifier}.json").exists())

    def test_mixed_native_snapshot_roundtrip_is_bit_exact_and_keeps_incoming_edits(self):
        runtime,manager=self.manager();store=self.store(runtime,manager)
        attention=PREFIX+"0.self_attn.q_proj.base_layer.weight"
        norm=PREFIX+"1.input_layernorm.weight"
        conv=PREFIX+"2.linear_attn.conv1d.weight"
        manager.propose_tensors("first",{attention:np.full((4,4),1.25,dtype=np.float32),norm:np.full(4,1.0001,dtype=np.float32)})
        manager.apply("first")
        final=store.snapshot("first-final","first",final_selected=True)
        first_bits=self.bits(runtime)
        manifest=read_reference(final)
        self.assertEqual(manifest["kind"],"astra-complete-native-weight-version-v2")
        dtypes={t["name"]:np.load(t["blob_ref"]["path"],allow_pickle=False).dtype for t in manifest["tensors"]}
        self.assertEqual(dtypes[attention],np.dtype("uint16"))
        self.assertEqual(dtypes[norm],np.dtype("float32"))
        next_runtime,next_manager=self.manager();next_store=self.store(next_runtime,next_manager)
        pointers={name:p.data_ptr() for name,p in next_runtime.model.named_parameters()}
        next_store.restore_incoming(final)
        self.assertEqual(self.bits(next_runtime),first_bits)
        self.assertEqual({name:p.data_ptr() for name,p in next_runtime.model.named_parameters()},pointers)
        next_manager.propose_tensors("new-conv",{conv:np.full((4,1,3),1.5,dtype=np.float32)})
        next_manager.apply("new-conv")
        self.assertEqual(self.bits(next_runtime)[attention],first_bits[attention])
        self.assertEqual(self.bits(next_runtime)[norm],first_bits[norm])
        second=next_store.snapshot("second-final","new-conv",final_selected=True)
        third,third_manager=self.manager();third_store=self.store(third,third_manager)
        third_store.restore_incoming(second)
        self.assertEqual(self.bits(third),self.bits(next_runtime))
        self.assertEqual({t["name"] for t in read_reference(second)["tensors"]},{attention,norm,conv})
        next_manager.apply("baseline")
        self.assertEqual(self.bits(next_runtime),first_bits)

    def test_explicit_reversal_removes_inherited_delta_without_losing_other_inherited_parameters(self):
        runtime,manager=self.manager();store=self.store(runtime,manager)
        a=PREFIX+"0.input_layernorm.weight";b=PREFIX+"1.self_attn.q_proj.base_layer.weight"
        manager.propose_tensors("incoming",{a:np.full(4,1.0001,dtype=np.float32),b:np.full((4,4),1.25,dtype=np.float32)})
        manager.apply("incoming");ref=store.snapshot("incoming-final","incoming",final_selected=True)
        fresh,new=self.manager();future=self.store(fresh,new);future.restore_incoming(ref)
        new.propose_tensors("revert-one",{a:np.ones(4,dtype=np.float32)})
        new.apply("revert-one")
        np.testing.assert_array_equal(fresh.read_weight(a),np.ones(4,dtype=np.float32))
        np.testing.assert_array_equal(fresh.read_weight(b),np.full((4,4),1.25,dtype=np.float32))
        result=future.snapshot("reverted","revert-one",final_selected=True)
        self.assertEqual([t["name"] for t in read_reference(result)["tensors"]],[b])

    def test_legacy_v1_bf16_snapshot_loads_then_new_native_edits_remain_cumulative(self):
        runtime=TextScopeRuntime()
        from src.astra_loop.goal_runner import GoalCandidateManager as PriorManager
        from src.astra_loop.weight_versions import WeightVersionStore as PriorStore
        old=PriorManager(runtime,self.root/"old-candidates","FULL",analysis_admitted=lambda:True)
        old_store=PriorStore(runtime,old,self.root/"old-versions",original_checkpoint=runtime.identity["checkpoint"])
        name=PREFIX+"23.mlp.down_proj.base_layer.weight"
        old.propose("old",[{"name":name,"column":0,"rows":[0,1],"deltas":[.25,.25]}]);old.apply("old")
        ref=old_store.snapshot("old-run","old")
        self.assertEqual(read_reference(ref)["kind"],"astra-complete-bf16-weight-version-v1")
        fresh,manager=self.manager();store=self.store(fresh,manager);store.restore_saved_version(ref)
        self.assertEqual(self.bits(fresh),self.bits(runtime))
        norm=PREFIX+"0.input_layernorm.weight"
        manager.propose_tensors("native-plus-old",{norm:np.full(4,1.0001,dtype=np.float32)})
        manager.apply("native-plus-old")
        np.testing.assert_array_equal(fresh.read_weight(name),runtime.read_weight(name))
        saved=store.snapshot("native-run","native-plus-old")
        self.assertEqual({t["name"] for t in read_reference(saved)["tensors"]},{name,norm})

    def test_failed_native_application_stays_unverified_and_blocks_following_selection(self):
        runtime,manager=self.manager()
        name=PREFIX+"0.input_layernorm.weight"
        manager.propose_tensors("native",{name:np.full(4,1.0001,dtype=np.float32)})
        real_writer=manager.tensor_writer
        def broken_writer(parameter,values):
            real_writer(parameter,values)
            with torch.no_grad():dict(runtime.model.named_parameters())[parameter].view(-1)[-1]=7.
        manager.tensor_writer=broken_writer
        with self.assertRaises(ValueError):manager.apply("native")
        self.assertFalse(manager.weights_verified)
        with self.assertRaises(ValueError):manager.apply("baseline")

    def test_snapshot_write_failure_blocks_further_saves_and_preserves_existing_refs(self):
        runtime,manager=self.manager();store=self.store(runtime,manager)
        prior=store.snapshot("original","baseline")
        before=Path(prior["path"]).read_bytes()
        module=staged("weight_versions");writer=module.write_new_json
        def fail_manifest(path,value):
            if Path(path).name=="failed.json":raise OSError("CPU fixture disk full")
            return writer(path,value)
        with patch.object(module,"write_new_json",side_effect=fail_manifest),self.assertRaises(OSError):
            store.snapshot("failed","baseline")
        self.assertTrue(store.blocked)
        self.assertTrue(manager.frozen)
        self.assertEqual(Path(prior["path"]).read_bytes(),before)
        self.assertEqual(reference(prior["path"]),prior)
        with self.assertRaises(ValueError):store.snapshot("cannot-retry","baseline")

    def test_new_tensor_api_is_available_only_inside_counted_analysis_and_cached_without_refill(self):
        from tests.test_astra_goal_runner import FastRobot
        from tests.test_astra_loop_robot import fixture_spec
        root=self.root/"counted-service"
        runtime=TextScopeRuntime()
        manager=staged("goal_runner").GoalCandidateManager(runtime,root/"candidates","FULL")
        self.store(runtime,manager)
        spec=fixture_spec(root/"assets")
        robot=FastRobot(root/"runs",spec)
        config=json.loads((ROOT/"milestones/astra-large-goals-20261116/configs/G01-stop-priority-upgrade.draft.json").read_bytes())
        config["project_root"]=str(self.root)
        service=staged("goal_runner").GoalService(config,runtime,robot,manager,root/"service")
        norm=PREFIX+"0.input_layernorm.weight"
        self.assertIn(norm,service.namespace["EDITABLE_NAMES"])
        self.assertNotIn("head.weight",service.namespace["EDITABLE_NAMES"])
        with self.assertRaises(ValueError):manager.propose_tensors("uncounted",{norm:np.full(4,1.0001,dtype=np.float32)})
        code=f"copied=load({norm!r}); copied[0]+=np.float32(.0001); save_tensor_edit('counted', {{{norm!r}:copied}})"
        reply=service.request("counted-python","analysis",{"code":code})
        self.assertTrue(reply["ok"],reply)
        self.assertEqual(service.counts,{"python_executions":1,"model_tests":0})
        self.assertEqual(service.request("counted-python","analysis",{"code":code}),reply)
        self.assertEqual(service.counts,{"python_executions":1,"model_tests":0})
        self.assertTrue(service.request("select-counted","select",{"id":"counted"})["ok"])
        self.assertEqual(runtime.read_weight(norm)[0],np.float32(1.)+np.float32(.0001))
        self.assertEqual(robot.calls,[])

    def test_generic_tensor_edit_has_no2048_or_column_count_cap(self):
        runtime=TextScopeRuntime()
        language=runtime.model.backbone.base_model.model.model.language_model
        language.layers[0].self_attn.q_proj.base_layer=nn.Linear(64,64,bias=False,dtype=torch.bfloat16)
        with torch.no_grad():language.layers[0].self_attn.q_proj.base_layer.weight.fill_(1.)
        language.layers[0].self_attn.q_proj.base_layer.weight.requires_grad_(False)
        manager=staged("goal_runner").GoalCandidateManager(runtime,self.root/"large-generic","FULL",analysis_admitted=lambda:True)
        name=PREFIX+"0.self_attn.q_proj.base_layer.weight"
        candidate=manager.propose_tensors("all4096",{name:np.full((64,64),1.25,dtype=np.float32)})
        self.assertEqual(candidate["effective_changes"],4096)
        manager.apply("all4096")
        np.testing.assert_array_equal(runtime.read_weight(name),np.full((64,64),1.25,dtype=np.float32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
