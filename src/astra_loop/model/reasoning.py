"""Inference-only reasoning/action sessions, separate from historical pilots.

This module never transports robot commands. A caller executes a returned
proposal and supplies its actual completed feedback and confirmed observations.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import nullcontext
import hashlib
import math
import time

from src.pretraining.reasoning_format import (
    ACTION_TOKEN, FORMAT_VERSION, assistant_message, canonical, feedback_message,
    observation_message, reasoning_template,
)


KNOWN_MODEL_STOP_REASONS = frozenset({
    "eos", "total_context_cap", "new_token_cap", "generation_stopped_without_marker",
    "invalid_reasoning_format", "invalid_head_output",
})


def encode_session(processor, messages, mode, context_limit=None):
    import torch
    encoded = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        chat_template=reasoning_template(processor.chat_template), robot_mode=mode,
        return_dict=True, return_tensors="pt")
    tensors = {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}
    ids = tensors["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("One complete robot session is required")
    if context_limit is not None and ids.shape[1] > context_limit:
        raise ValueError("The complete session exceeds its explicit/model context length; nothing was truncated")
    return tensors


def _parsed_reasoning(generated_text):
    ending = "\n</think>\n\n" + ACTION_TOKEN
    if not generated_text.endswith(ending):
        raise ValueError("A reasoning decision must close thinking and emit its action marker, with no final answer")
    reasoning = generated_text[:-len(ending)]
    # This validates delimiters and requires the same meaningful group text used
    # by preparation. Words outside the closed thinking block are not accepted.
    assistant_message(reasoning, mode="reasoning")
    return reasoning


class ReasoningRuntime:
    """Keep all earlier reasoning and actual feedback across observation turns."""

    def __init__(self, model, processor, *, max_new_tokens, context_limit=None):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Supply the generation allowance explicitly")
        if context_limit is not None and (type(context_limit) is not int or context_limit < 1):
            raise ValueError("An explicit context length must be a positive integer")
        self.model, self.processor = model, processor
        self.max_new_tokens = max_new_tokens
        self.base = model.backbone.get_base_model()
        config = getattr(self.base, "config", None)
        text_config = getattr(config, "text_config", config)
        native = getattr(text_config, "max_position_embeddings", None)
        if context_limit is not None and native is not None and context_limit > native:
            raise ValueError("Requested context length exceeds the model's actual "
                             f"config.text_config.max_position_embeddings={native}")
        self.context_limit = context_limit if context_limit is not None else native
        self.context_limit_source = "caller" if context_limit is not None else "model.max_position_embeddings"
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.messages, self.records = [], []
        self.mode, self.pending, self.ended = "reasoning", None, False

    def start(self, system, instruction, observation, *, observation_root=None):
        if self.messages:
            raise ValueError("Create a new runtime session instead of replacing its history")
        system_message = deepcopy(system) if isinstance(system, dict) else {
            "role": "system", "content": [{"type": "text", "text": system}]}
        if system_message.get("role") != "system":
            raise ValueError("Use the same system message as the prepared training history")
        self.messages = [system_message,
                         observation_message(observation, observation_root=observation_root, instruction=instruction)]
        self.observation = deepcopy(observation)
        return self

    def decide(self, *, messages=None, capture=None, stop_event=None,
               fit_generation=False, record_incomplete=False):
        """Predict once, optionally recording/cancelling an instrumented runner call.

        Supplied messages are the caller's immutable snapshot of this session.
        The ordinary standalone API keeps its original explicit generation fit
        check; a runner may fit the same allowance into its remaining context.
        """
        import torch
        if not self.messages or self.ended:
            raise ValueError("A live started session is required")
        if self.pending is not None:
            raise ValueError("Record actual completed feedback before another decision")
        mode = self.mode
        inputs = encode_session(self.processor, self.messages if messages is None else messages,
                                mode, self.context_limit)
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        prompt = inputs["input_ids"]
        marker = int(self.model.marker_id)
        versions = {name: parameter._version for name, parameter in self.model.named_parameters()}
        new_ids, reasoning, raw, format_error = [], "", None, None
        generated = prompt
        criterion, options = None, {}

        def cancellation_reason():
            if criterion is not None and criterion.triggered:
                return criterion.reason
            if stop_event is not None and stop_event.is_set():
                reason = getattr(stop_event, "reason", None)
                reason = reason() if callable(reason) else reason
                return reason if isinstance(reason, str) and reason else "requested"
            return None

        if stop_event is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class CancelAtTokenBoundary(StoppingCriteria):
                triggered, reason = False, None

                def __call__(self, input_ids, scores, **kwargs):
                    reason = cancellation_reason()
                    if reason is not None:
                        self.triggered, self.reason = True, reason
                    return torch.full((input_ids.shape[0],), reason is not None,
                                      dtype=torch.bool, device=input_ids.device)

            criterion = CancelAtTokenBoundary()
            options["stopping_criteria"] = StoppingCriteriaList([criterion])
        allowed = self.max_new_tokens
        if self.context_limit is not None and prompt.shape[1] + allowed > self.context_limit:
            if not fit_generation and mode == "reasoning":
                raise ValueError("Requested generation does not fit the explicit/model context length; choose it explicitly")
            allowed = max(0, self.context_limit - prompt.shape[1])
        eos = getattr(getattr(self.base, "generation_config", None), "eos_token_id", None)
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        started, generation_seconds, replay_completed = time.monotonic(), 0., False
        reason = "action_marker"
        try:
            if hasattr(self.base.model, "rope_deltas"):
                self.base.model.rope_deltas = None
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
                if mode == "reasoning" and cancellation_reason() is None and allowed:
                    generated = self.model.backbone.generate(**inputs, max_new_tokens=allowed,
                        do_sample=False, use_cache=True, eos_token_id=list(dict.fromkeys([*eos, marker])),
                        return_dict_in_generate=False, output_scores=False, output_logits=False,
                        output_hidden_states=False, output_attentions=False, logits_to_keep=1, **options)
                generation_seconds = time.monotonic() - started
                if (generated.ndim != 2 or generated.shape[0] != 1
                        or not torch.equal(generated[:, :prompt.shape[1]], prompt)
                        or not 0 <= generated.shape[1] - prompt.shape[1] <= allowed):
                    raise ValueError("Generation changed the supplied session prefix or exceeded its allowance")
                new_ids = generated[0, prompt.shape[1]:].tolist()
                if cancellation_reason() is not None:
                    reason = "cancelled"
                elif mode == "reasoning":
                    if not new_ids or new_ids[-1] != marker or any(token in [*eos, marker] for token in new_ids[:-1]):
                        if not record_incomplete:
                            raise ValueError("Reasoning generation ended without exactly one final action marker")
                        reason = ("eos" if new_ids and new_ids[-1] in eos else
                                  "total_context_cap" if not allowed or allowed < self.max_new_tokens and len(new_ids) == allowed else
                                  "new_token_cap" if len(new_ids) == allowed else "generation_stopped_without_marker")
                    else:
                        try:
                            reasoning = _parsed_reasoning(self.processor.tokenizer.decode(
                                new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
                        except ValueError as error:
                            if not record_incomplete:
                                raise
                            reason, format_error = "invalid_reasoning_format", str(error)
                elif int(prompt[0, -1]) != marker:
                    raise ValueError("Motor-only prefix must end in its controller-supplied action marker")
                if reason == "action_marker":
                    complete = dict(inputs)
                    complete["input_ids"] = generated
                    extra = generated.shape[1] - prompt.shape[1]
                    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
                        if key in complete and extra:
                            complete[key] = torch.cat([complete[key], torch.full((1, extra), fill,
                                dtype=complete[key].dtype, device=device)], dim=1)
                    if hasattr(self.base.model, "rope_deltas"):
                        self.base.model.rope_deltas = None
                    with capture(prompt, generated) if capture is not None else nullcontext():
                        hidden = self.base.model(**complete, use_cache=False, return_dict=True).last_hidden_state
                        replay_completed = True
                        if cancellation_reason() is None:
                            action = self.model.head(hidden[0, -1].unsqueeze(0))
                            raw = {"motors": action["motors"][0].float().cpu().tolist(),
                                   "stop_logits": action["stop_logits"][0].float().cpu().tolist(),
                                   "return_logit": float(action["return_logits"][0])}
                if cancellation_reason() is not None:
                    reason, raw = "cancelled", None
        finally:
            if hasattr(self.base.model, "rope_deltas"):
                self.base.model.rope_deltas = None
        if raw is not None and (len(raw["motors"]) != 6 or len(raw["stop_logits"]) != 2
                or not all(math.isfinite(v) for v in [*raw["motors"], *raw["stop_logits"], raw["return_logit"]])):
            if not record_incomplete:
                raise ValueError("The numerical head must return six finite motors and three finite control logits")
            # Preserve the actual invalid values and captures in the runner's
            # decision log; they cannot authorize movement or a next mode.
            reason, format_error = "invalid_head_output", "The numerical head did not return nine finite values"
        if versions != {name: parameter._version for name, parameter in self.model.named_parameters()}:
            raise ValueError("Inference changed model parameters")
        cancellation_source = cancellation_reason()
        if cancellation_source is not None:
            reason, raw = "cancelled", None
        kind = None if raw is None or reason != "action_marker" else "stop_movement" if raw["stop_logits"][1] >= 0 else "stop_turn" if raw["stop_logits"][0] >= 0 else "motor"
        result = {"format_version": FORMAT_VERSION, "mode": mode, "reasoning": reasoning,
                  "marker_origin": "model" if mode == "reasoning" else "controller",
                  "generated_token_ids": new_ids, "generated_tokens": len(new_ids), "raw_head": raw,
                  "kind": kind, "return_to_text": raw["return_logit"] >= 0 if kind is not None else None,
                  "final_answer": None, "prompt_tokens": prompt.shape[1],
                  "stop_reason": reason, "format_error": format_error,
                  "generated_text": self.processor.tokenizer.decode(new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                  "completed_prefix_tokens": generated.shape[1],
                  "completed_token_ids_sha256": hashlib.sha256(canonical(generated[0].tolist()).encode()).hexdigest(),
                  "generation_budget": {"new_token_cap": self.max_new_tokens, "total_token_cap": self.context_limit,
                                        "allowed_new_tokens": allowed if mode == "reasoning" else 0, "truncated": False},
                  "elapsed_seconds": time.monotonic() - started, "generation_seconds": generation_seconds,
                  "completed_prefix_replay_performed": replay_completed,
                  "cancellation_reason": cancellation_source, "cancellation_requested": reason == "cancelled",
                  "cancellation_granularity": "between_generated_tokens", "current_cuda_kernel_interruptible": False,
                  "natural_stop": False if reason == "cancelled" else None,
                  "template_sha256": hashlib.sha256(reasoning_template(self.processor.chat_template).encode()).hexdigest(),
                  "prompt_token_ids_sha256": hashlib.sha256(canonical(prompt[0].tolist()).encode()).hexdigest(),
                  "context_limit": self.context_limit, "context_limit_source": self.context_limit_source}
        if reason == "action_marker":
            self.messages.append(assistant_message(reasoning, mode=mode))
            self.pending = deepcopy(result)
            self.records.append({"decision": deepcopy(result)})
        return result

    def record_feedback(self, result, observation=None, *, observation_root=None, interruption=None):
        if self.pending is None or self.ended:
            raise ValueError("Feedback must belong to one pending action")
        feedback = feedback_message(result)
        pending = self.pending
        if (pending["kind"] in ("stop_turn", "stop_movement") and result["status"] == "issued"
                and result["tool"] != pending["kind"]):
            raise ValueError("Stop feedback belongs to another control")
        stopped = pending["kind"] == "stop_movement" and result["status"] == "issued"
        if not stopped:
            if observation is None:
                raise ValueError("A confirmed fresh observation is required before another action")
            observed = observation_message(observation, observation_root=observation_root)
            before_turn, next_turn = self.observation.get("turn_id"), observation.get("turn_id")
            if type(before_turn) is not int or type(next_turn) is not int or next_turn <= before_turn:
                raise ValueError("Feedback requires a freshly acquired observation turn after the previous one")
            if interruption is not None and (not isinstance(interruption, dict) or not interruption.get("reason")
                    or interruption.get("observation") != observation):
                raise ValueError("A reasoning interruption must reference this actual observation and its reason")
        self.messages.append(feedback)
        if not stopped:
            self.messages.append(observed)
            self.observation = deepcopy(observation)
        self.records[-1]["feedback"] = deepcopy(result)
        self.records[-1]["observation"] = deepcopy(observation)
        self.records[-1]["interruption"] = deepcopy(interruption)
        self.pending = None
        self.ended = stopped
        self.mode = "reasoning" if pending["return_to_text"] or interruption else "motor"
        return {"ended": self.ended, "next_mode": None if stopped else self.mode,
                "final_answer": None, "history_messages": len(self.messages)}
