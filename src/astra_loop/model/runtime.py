"""Keep one loaded Qwen and give each trial fresh reasoning history."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

from src.pretraining.reasoning_format import FORMAT_VERSION, reasoning_template
from ..records import canonical, checked_reference, reference
from .observation import HeadObserver
from .reasoning import ReasoningRuntime


CONTRACT = (
    "Follow the task and actual observations. Produce reasoning inside <think>, then request numerical actions. "
    "The numerical head supplies six relative-radian movements, two separate stop controls and a separate return-to-reasoning choice. "
    "Continue directly in motor mode when return is false. Do not produce a separate final written answer.\n\n"
)
MOVEMENT_RULE = """Robot movement rule: You may request any finite motor target within the current measured joint ranges, using any or all six joints. The simulator governs native motor speeds and timing. The original manuals' old control-challenge step-size and speed bounds are historical for this benchmark; they do not limit your valid Run 2 movement requests."""


class WeightRuntime(HeadObserver):
    """Share editable weights; give each rollout one complete reasoning history."""

    supports_reasoning_sessions = True
    inference_format = FORMAT_VERSION
    movement_rules = MOVEMENT_RULE

    def __init__(self, model, processor, identity, version_id="baseline", *, max_new_tokens=None, context_limit=None):
        super().__init__(model, processor, identity, version_id)
        self.session = None
        self.max_new_tokens, self.context_limit = max_new_tokens, context_limit

    def architecture(self):
        result = super().architecture()
        result.update(inference_format=FORMAT_VERSION, full_reasoning_history=True,
                      numerical_continuation=True, final_answer_generated=False)
        result["action_head"]["input_source"] = (
            "Final model feature at the model-emitted or controller-supplied action marker; "
            "the head casts it to float32.")
        return result

    def release_unused_cuda_cache(self):
        """Give Isaac unused allocator memory before the next scene load."""
        device = next(self.model.parameters()).device
        if device.type != "cuda":
            return None

        import torch

        allocated_before = torch.cuda.memory_allocated(device)
        reserved_before = torch.cuda.memory_reserved(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        return {"device": str(device), "allocated_bytes_before": allocated_before,
                "reserved_bytes_before": reserved_before, "allocated_bytes_after": torch.cuda.memory_allocated(device),
                "reserved_bytes_after": torch.cuda.memory_reserved(device)}

    def start_session(self, manual_refs, task, observation, observation_root, run_id):
        manuals, parts = [], []
        for supplied in manual_refs:
            path = checked_reference(supplied)
            manuals.append(reference(path))
            parts.append("Original manual: " + path.name + "\n" + path.read_text(encoding="utf-8"))
        if not manuals:
            raise ValueError("Bind the original training manuals before a Qwen trial")
        text_config = getattr(self.base.config, "text_config", self.base.config)
        native = getattr(text_config, "max_position_embeddings", None)
        allowance = self.max_new_tokens
        if allowance is None:
            allowance = self.context_limit if self.context_limit is not None else native
        if allowance is None:
            raise ValueError("The model's context capacity is unavailable. Bind generation settings.")
        self.session = ReasoningRuntime(self.model, self.processor, max_new_tokens=allowance,
                                        context_limit=self.context_limit)
        self.session.start(CONTRACT + "\n\n".join(parts) + "\n\n" + MOVEMENT_RULE,
                           task, observation, observation_root=observation_root)
        self.session_run_id, self.session_version_id = run_id, self.version_id
        self.session_manuals, self.session_images, self.session_history = manuals, {}, []
        self.task_hash = hashlib.sha256(task.encode()).hexdigest()
        self._register_images(observation, observation_root)

    def _register_images(self, observation, observation_root):
        for image in observation["image_refs"]:
            path = Path(image["path"])
            if not path.is_absolute():
                path = Path(observation_root) / path
            path = path.resolve()
            ref = reference(path)
            if image.get("sha256") and image["sha256"] != ref["sha256"]:
                raise ValueError("A confirmed observation frame changed")
            self.session_images[str(path)] = {**ref, "camera": image["camera"]}

    def _check_session(self, run_id=None):
        if (self.session is None or self.session_version_id != self.version_id
                or run_id is not None and self.session_run_id != run_id):
            raise ValueError("Reasoning history belongs to another run or weight version")

    def prepare_session_input(self, log):
        self._check_session(log.run_id)
        observation = self.session.observation
        return {"messages": deepcopy(self.session.messages), "turn_id": observation["turn_id"],
                "observation": deepcopy(observation), "reasoning_mode": self.session.mode,
                "provenance": {"manuals": deepcopy(self.session_manuals),
                    "images": deepcopy(list(self.session_images.values())),
                    "history": deepcopy(self.session_history),
                    "history_identity": [log.run_id, self.version_id] if self.session_history else None,
                    "format_version": FORMAT_VERSION, "reasoning_enabled": True,
                    "observation_sha256": hashlib.sha256(canonical(observation).encode()).hexdigest(),
                    "state_sha256": hashlib.sha256(canonical(observation["state"]).encode()).hexdigest(),
                    "task_sha256": self.task_hash}}

    def decide(self, live_input, log, decision_id, *, stop_event=None):
        import torch
        self._check_session(log.run_id)
        if log.version_id != self.version_id or log.model_identity != self.identity:
            raise ValueError("Decision records belong to another model version")
        expected = self.prepare_session_input(log)
        if live_input != expected:
            raise ValueError("The decision input must contain this complete reasoning session")
        context = log.start_decision(decision_id, live_input)
        captures = []

        def capture(prompt, generated):
            rows = [("last_prompt", prompt.shape[1] - 1), ("marker", generated.shape[1] - 1)]
            return self._capture(rows, generated[0].tolist(), captures)

        device = next(self.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        result = self.session.decide(messages=context["input"]["messages"], capture=capture,
                                     stop_event=stop_event, fit_generation=True, record_incomplete=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result.update(reasoning_enabled=True, inference_format=FORMAT_VERSION,
            processor_template_sha256=hashlib.sha256(self.processor.chat_template.encode()).hexdigest(),
            original_processor_template_sha256=hashlib.sha256(self.processor.chat_template.encode()).hexdigest(),
            effective_template_sha256=hashlib.sha256(reasoning_template(self.processor.chat_template).encode()).hexdigest(),
            training_aligned_generation_prefix=True, parameters_unchanged=True,
            cache_retained_between_decisions=False,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        if any(parameter.requires_grad or parameter.grad is not None for parameter in self.model.parameters()):
            raise ValueError("Inference must leave every parameter frozen without gradients")
        recorded = log.finish_decision(context, result, captures)
        self.pending_decision_ref = recorded["decision_ref"]
        return recorded

    def record_session_feedback(self, feedback, observation=None, *, observation_root=None, feedback_ref=None):
        self._check_session()
        result = self.session.record_feedback(feedback, observation, observation_root=observation_root)
        if observation is not None:
            self._register_images(observation, observation_root)
        self.session_history.append({"decision_ref": deepcopy(self.pending_decision_ref),
                                     "feedback_ref": deepcopy(feedback_ref)})
        return result
