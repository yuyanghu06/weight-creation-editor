"""Independent full-window Phase2 prompt oracle; processor only, no Qwen model.

The oracle renders an actual complete saved TRAIN conversation with the original
template, then stops at its assistant answer. It is not a truncated-conversation
render with the inference generation flag reused on both sides.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.astra_loop import model_runtime
from src.astra_loop.head_observation import with_head_observation
from src.astra_loop.run_logs import RunLog
from src.pretraining.encoding import load_processor
from test_astra_loop_head_observation import FixtureModel, FixtureProcessor


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def body(message):
    return "".join(part["text"] for part in message["content"] if part["type"] == "text")


class TrainingPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.cuda.is_initialized():
            raise AssertionError("Processor-only tests must not initialize CUDA")
        source = json.loads((ROOT / "data/pretraining/models/model-source.json").read_bytes())
        acceptance = json.loads((ROOT / "milestones/pretraining-stage2-extend10-20261116/final-acceptance.json").read_bytes())
        selected = Path(acceptance["best_checkpoint"]["path"])
        if not selected.is_absolute():
            selected = ROOT / selected
        cls.processor_directory = selected / "processor"
        cls.processor_before = {p.name: digest(p) for p in cls.processor_directory.iterdir() if p.is_file()}
        config = json.loads((ROOT / "config/pretraining-phase2-extend10.json").read_bytes())
        cls.processor = load_processor(source["snapshot_path"], config, cls.processor_directory)
        cls.original = cls.processor.chat_template
        if hashlib.sha256(cls.original.encode()).hexdigest() != "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80":
            raise AssertionError("The actual saved training template changed")
        prepared = ROOT / config["prepared_directory"]
        manifest = json.loads((prepared / "manifest.json").read_bytes())
        raw = (prepared / "windows.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["windows_sha256"]:
            raise AssertionError("The actual prepared windows changed")
        windows = [json.loads(line) for line in raw.splitlines()]
        cls.window = next(w for w in windows if w["split"] == "train" and w["example_id"] == "phase2-push-target-008"
                          and len([m for m in w["messages"] if m["role"] == "assistant" and m.get("stage2_supervise")]) >= 3)
        cls.target_indices = [i for i, message in enumerate(cls.window["messages"])
                              if message["role"] == "assistant" and message.get("stage2_supervise")]
        cls.full_render = cls.processor.apply_chat_template(cls.window["messages"], tokenize=False,
            chat_template=cls.original, add_generation_prompt=False, enable_thinking=False)
        cls.full_encoded = cls.processor.apply_chat_template(cls.window["messages"], tokenize=True,
            chat_template=cls.original, add_generation_prompt=False, enable_thinking=False,
            return_dict=True, return_tensors="pt")

    @classmethod
    def tearDownClass(cls):
        if cls.processor.chat_template != cls.original:
            raise AssertionError("The processor template was mutated")
        if {p.name: digest(p) for p in cls.processor_directory.iterdir() if p.is_file()} != cls.processor_before:
            raise AssertionError("The saved processor files changed")
        if torch.cuda.is_initialized():
            raise AssertionError("Processor-only tests initialized CUDA")

    def setUp(self):
        self.no_network = patch("socket.socket", side_effect=AssertionError("No network permitted"))
        self.no_process = patch("subprocess.run", side_effect=AssertionError("No process permitted"))
        self.no_network.start()
        self.no_process.start()
        self.addCleanup(self.no_network.stop)
        self.addCleanup(self.no_process.stop)

    def test_first_and_middle_prefix_equal_actual_full_training_window(self):
        effective = model_runtime.training_aligned_template(self.original)
        for index in (self.target_indices[0], self.target_indices[len(self.target_indices) // 2]):
            with self.subTest(window=self.window["window_id"], assistant_index=index):
                teacher = body(self.window["messages"][index])
                self.assertEqual(self.full_render.count(teacher), 1, "Oracle must use an unambiguous actual answer boundary")
                expected = self.full_render[:self.full_render.index(teacher)]
                messages = deepcopy(self.window["messages"][:index])
                live_render = self.processor.apply_chat_template(messages, tokenize=False,
                    chat_template=effective, add_generation_prompt=True, enable_thinking=False)
                self.assertEqual(live_render, expected)
                old_render = self.processor.apply_chat_template(messages, tokenize=False,
                    chat_template=self.original, add_generation_prompt=True, enable_thinking=False)
                self.assertNotEqual(old_render, expected)
                self.assertEqual(old_render, expected + "<think>\n\n</think>\n\n")
                for future in self.window["messages"][index:]:
                    if future["role"] == "assistant":
                        self.assertNotIn(body(future), live_render)

    def test_token_ids_and_actual_image_pipeline_match_full_training_prefix(self):
        for index in (self.target_indices[0], self.target_indices[len(self.target_indices) // 2]):
            with self.subTest(assistant_index=index):
                live = {"messages": deepcopy(self.window["messages"][:index])}
                with patch.object(self.processor, "apply_chat_template", wraps=self.processor.apply_chat_template) as call:
                    encoded = model_runtime.encode_live_input(self.processor, live)
                options = call.call_args.kwargs
                self.assertEqual(options["chat_template"], model_runtime.training_aligned_template(self.original))
                self.assertEqual(options["add_generation_prompt"], True)
                self.assertEqual(options["enable_thinking"], False)
                self.assertNotIn("padding", options)
                self.assertNotIn("truncation", options)
                length = encoded["input_ids"].shape[1]
                for key, value in encoded.items():
                    if key in {"input_ids", "attention_mask", "mm_token_type_ids"}:
                        self.assertTrue(torch.equal(value, self.full_encoded[key][:, :length]), key)
                    else:
                        self.assertTrue(torch.equal(value, self.full_encoded[key]), key)
                self.assertEqual(encoded["image_grid_thw"].shape[0], 2)
                self.assertLess(length, self.full_encoded["input_ids"].shape[1])

    def test_only_generation_empty_thinking_suffix_changes_and_bad_footer_rejects(self):
        footer = ("{%- if add_generation_prompt %}\n"
                  "    {{- '<|im_start|>assistant\\n' }}\n"
                  "    {%- if enable_thinking is defined and enable_thinking is true %}\n"
                  "        {{- '<think>\\n' }}\n"
                  "    {%- else %}\n"
                  "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
                  "    {%- endif %}\n"
                  "{%- endif %}")
        self.assertTrue(self.original.endswith(footer))
        effective = model_runtime.training_aligned_template(self.original)
        removed = "    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
        self.assertEqual(self.original.count(removed), 1)
        self.assertEqual(effective, self.original.replace(removed, "", 1))
        changed = self.original.replace("{{- '<think>\\n\\n</think>\\n\\n' }}", "{{- 'ALTERED FOOTER' }}")
        with self.assertRaises(ValueError):
            model_runtime.training_aligned_template(changed)
        with self.assertRaises(ValueError):
            model_runtime.training_aligned_template("UNSUPPORTED TEMPLATE")
        self.assertEqual(self.processor.chat_template, self.original)

    def test_runtime_records_original_and_effective_hashes_with_unchanged_caps(self):
        self.assertEqual(model_runtime.TOTAL_TOKEN_CAP, 131072)
        self.assertEqual(model_runtime.NEW_TOKEN_CAP, 20480)
        processor = FixtureProcessor()
        processor.chat_template = self.original
        model = FixtureModel()
        runtime = with_head_observation(model_runtime.InferenceRuntime(model, processor, {"fixture": True}))
        live = {"messages": [{"role": "user", "content": [{"type": "text", "text": "CPU fixture"}]}],
                "turn_id": 1, "provenance": {"manuals": [], "images": [], "history": [], "history_identity": None}}
        with tempfile.TemporaryDirectory(prefix="astra-prefix-log-cpu-") as directory:
            log = RunLog(Path(directory) / "decision", "prefix-only", runtime.identity)
            result = runtime.decide(live, log, "d1")
        self.assertEqual(result["processor_template_sha256"], hashlib.sha256(self.original.encode()).hexdigest())
        self.assertEqual(result["original_processor_template_sha256"], result["processor_template_sha256"])
        self.assertEqual(result["effective_template_sha256"], hashlib.sha256(model_runtime.training_aligned_template(self.original).encode()).hexdigest())
        self.assertTrue(result["training_aligned_generation_prefix"])
        self.assertNotEqual(result["processor_template_sha256"], result["effective_template_sha256"])
        self.assertEqual(processor.chat_template, self.original)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main(verbosity=2)
