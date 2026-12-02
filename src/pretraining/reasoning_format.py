"""One versioned robot reasoning history for training and live decisions.

Qwen's original multimodal content renderer is retained. Robot assistant turns
always keep their reasoning, including before a later observation/user message.
There is no final-answer portion: only reasoning followed by an action marker.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path


FORMAT_VERSION = "robot-reasoning-v1"
ACTION_TOKEN = "<|robot_action|>"
MODES = ("reasoning", "motor")


def _mode(mode):
    if mode not in MODES:
        raise ValueError("Robot mode must be reasoning or motor")
    return mode


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def generation_prefix(mode="reasoning"):
    """Formatting supplied by the controller, never a language target."""
    _mode(mode)
    prefix = "<|im_start|>assistant\n<think>\n"
    return prefix if mode == "reasoning" else prefix + "\n</think>\n\n" + ACTION_TOKEN


def assistant_message(reasoning, *, mode="reasoning", supervise=False):
    """Represent one head invocation; reasoning text is recorded exactly once."""
    _mode(mode)
    if not isinstance(reasoning, str) or type(supervise) is not bool:
        raise ValueError("Reasoning must be recorded text and supervise must be boolean")
    if mode == "motor" and reasoning:
        raise ValueError("Motor-only continuation cannot invent another explanation")
    if mode == "reasoning" and not reasoning.strip():
        raise ValueError("A reasoning group needs its recorded explanation")
    if any(token in reasoning for token in (ACTION_TOKEN, "<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        raise ValueError("Recorded reasoning cannot inject formatting or extra actions")
    return {"role": "assistant", "content": [{"type": "text", "text": ACTION_TOKEN}],
            "reasoning_content": reasoning, "reasoning_mode": mode, "stage2_supervise": supervise}


def observation_message(observation, *, observation_root=None, instruction=None):
    """Use only this confirmed observation and its original front/wrist frames."""
    if observation.get("status") != "confirmed" or "state" not in observation:
        raise ValueError("A confirmed actual observation is required")
    images = observation.get("image_refs", [])
    if [item["camera"] for item in images] != ["front", "wrist"]:
        raise ValueError("A robot observation needs front and wrist images in that order")
    parts = [] if instruction is None else [{"type": "text", "text": "Task: " + instruction}]
    parts.append({"type": "text", "text": "Confirmed observation: " + canonical(observation["state"])})
    for item in images:
        path = Path(item["path"])
        if observation_root is not None and not path.is_absolute():
            path = Path(observation_root) / path
        path = path.resolve()
        if not path.is_file():
            raise ValueError("An actual observation frame is missing: " + str(path))
        if item.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("An actual observation frame changed")
        parts.extend([{"type": "text", "text": item["camera"] + " camera:"},
                      {"type": "image", "image": str(path)}])
    return {"role": "user", "content": parts}


def feedback_message(result):
    """Append completed feedback after its action, never as a predicted target."""
    if not isinstance(result, dict) or not isinstance(result.get("tool"), str) or "status" not in result:
        raise ValueError("A completed tool result must name its tool and status")
    return {"role": "user", "content": [{"type": "text", "text": "Actual completed tool result: " + canonical(result)}]}


def reasoning_template(original_template, supervise=False, *, action_mask=False):
    """Keep Qwen vision handling while fixing robot history and target spans.

    ``supervise`` masks reasoning, closing delimiter and emitted markers.
    ``action_mask`` instead masks all supervised head positions, including
    controller-supplied motor markers. All three variants render identical text.
    The processor and its saved template are never mutated.
    """
    if type(supervise) is not bool or type(action_mask) is not bool or supervise and action_mask:
        raise ValueError("Choose one boolean language or action mask")
    newline = "\r\n" if "\r\n" in original_template else "\n"
    original = original_template.replace("\r\n", "\n")
    start = '{%- elif message.role == "assistant" %}'
    end = '{%- elif message.role == "tool" %}'
    footer = "{%- if add_generation_prompt %}"
    if (original.count(start) != 1 or original.count(end) != 1
            or original.count(footer) != 1 or "macro render_content" not in original):
        raise ValueError("The supported Qwen multimodal template boundaries changed")
    left, rest = original.split(start, 1)
    _, right = rest.split(end, 1)
    language = "{% generation %}{{- reasoning_content + '\\n</think>\\n\\n' + content }}{% endgeneration %}"
    marker = "{% generation %}{{- content }}{% endgeneration %}"
    plain = "{{- reasoning_content + '\\n</think>\\n\\n' + content }}"
    if supervise:
        body = "{%- if message.stage2_supervise|default(false) and mode == 'reasoning' %}" + language + "{%- else %}" + plain + "{%- endif %}"
    elif action_mask:
        body = "{{- reasoning_content + '\\n</think>\\n\\n' }}{%- if message.stage2_supervise|default(false) %}" + marker + "{%- else %}{{- content }}{%- endif %}"
    else:
        body = plain
    branch = """{%- elif message.role == "assistant" %}
        {%- set mode = message.reasoning_mode|default('reasoning') %}
        {%- set reasoning_content = message.reasoning_content|default('') %}
        {%- if mode not in ['reasoning', 'motor'] or content != '<|robot_action|>' %}
            {{- raise_exception('Robot assistant messages contain only reasoning and one action marker.') }}
        {%- endif %}
        {%- if mode == 'motor' and reasoning_content %}
            {{- raise_exception('Motor continuation cannot add reasoning.') }}
        {%- endif %}
        {{- '<|im_start|>assistant\\n<think>\\n' }}
        """ + body + """
        {{- '<|im_end|>\\n' }}
    """
    patched = left + branch + end + right
    before, _ = patched.split(footer, 1)
    patched = before + """{%- if add_generation_prompt %}
    {%- set mode = robot_mode|default('reasoning') %}
    {%- if mode not in ['reasoning', 'motor'] %}
        {{- raise_exception('Robot mode must be reasoning or motor.') }}
    {%- endif %}
    {{- '<|im_start|>assistant\\n<think>\\n' }}
    {%- if mode == 'motor' %}
        {{- '\\n</think>\\n\\n<|robot_action|>' }}
    {%- endif %}
{%- endif %}"""
    return patched.replace("\n", newline)
