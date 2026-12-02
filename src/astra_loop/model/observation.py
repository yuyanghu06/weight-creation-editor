"""Read-only language-layer and movement-head observations."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

from ..simulator.joint_targets import QWEN_JOINTS


class LayerObserver:
    """Read the language layers and record their actual output for this model."""

    def __init__(self, model, processor, identity, version_id="baseline", *, reasoning_enabled=True):
        if type(reasoning_enabled) is not bool:
            raise ValueError("reasoning_enabled must be an explicit boolean")
        self.reasoning_enabled = reasoning_enabled
        self.model, self.processor = model, processor
        self.identity, self.version_id = deepcopy(identity), version_id
        self.base = model.backbone.get_base_model()
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        # Change only this new inference instance, never saved training settings.
        self.base.config.use_cache = True
        self.base.config.text_config.use_cache = True
        self._layers = []
        names = {id(module): name for name, module in self.model.named_modules()}
        parameters = {id(parameter): name for name, parameter in self.model.named_parameters()}
        for index, layer in enumerate(self.base.model.language_model.layers):
            outgoing = layer.mlp.down_proj
            weight = outgoing.get_base_layer().weight if hasattr(outgoing, "get_base_layer") else outgoing.weight
            self._layers.append({"index": index, "layer": layer, "name": names[id(layer)], "outgoing": outgoing,
                                 "outgoing_name": names[id(outgoing)], "weight": weight, "weight_name": parameters[id(weight)]})

    def architecture(self):
        parameters, unique = [], {}
        for name, parameter in self.model.named_parameters(remove_duplicate=False):
            original = unique.setdefault(id(parameter), name)
            parameters.append({"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype),
                               "numel": parameter.numel(), "alias_of": original if original != name else None})
        layers = [{"index": item["index"], "module": item["name"],
                            "layer_type": type(item["layer"]).__name__, "mlp_outgoing_module": item["outgoing_name"],
                            "attention_type": item["layer"].block_type,
                            "attention_module_type": type(item["layer"].linear_attn if item["layer"].block_type == "linear_attention" else item["layer"].self_attn).__name__,
                            "parameter_arrays": sum(1 for _ in item["layer"].parameters()),
                            "parameter_values": sum(parameter.numel() for parameter in item["layer"].parameters()),
                            "mlp_outgoing_parameter": item["weight_name"], "shape": list(item["weight"].shape),
                            "dtype": str(item["weight"].dtype), "output_width": item["weight"].shape[0],
                            "intermediate_units": item["weight"].shape[1],
                            "mapping": "Column j weights the captured MLP input unit j across all output rows."}
                           for item in self._layers]
        return {"layers": layers, "language_layer_count": len(layers), "reasoning_enabled": self.reasoning_enabled,
                "attention_type_counts": dict(Counter(item["attention_type"] for item in layers)),
                "parameters": parameters, "named_parameter_arrays": len(parameters),
                "unique_parameter_arrays": len(unique),
                "unique_parameter_values": sum(item["numel"] for item in parameters if item["alias_of"] is None),
                "source": deepcopy(self.identity)}

    @contextmanager
    def _capture(self, rows, token_ids, captures):
        handles = []
        def collect(item, kind, value):
            for label, position in rows:
                captures.append({"layer": item["index"], "module": item["name"] if kind == "layer_output" else item["outgoing_name"],
                                 "kind": kind, "row": label, "token_index": position, "token_id": int(token_ids[position]),
                                 "values": value[0, position].detach().cpu().clone()})
        try:
            for item in self._layers:
                def output_hook(_module, _args, output, item=item):
                    collect(item, "layer_output", output[0] if isinstance(output, tuple) else output)
                def input_hook(_module, args, item=item):
                    collect(item, "mlp_input", args[0])
                handles += [item["layer"].register_forward_hook(output_hook), item["outgoing"].register_forward_pre_hook(input_hook)]
            yield
        finally:
            for handle in handles:
                handle.remove()

class HeadObserver(LayerObserver):
    """Record the actual action-head call without changing its inputs or outputs."""

    def _head_parts(self):
        from torch import nn

        head = self.model.head
        stages = list(head.layers)
        if (len(stages) != 3 or not isinstance(stages[0], nn.Linear)
                or not isinstance(stages[1], nn.GELU) or not isinstance(stages[2], nn.Linear)
                or stages[0].out_features != stages[2].in_features or stages[2].out_features != 9):
            raise ValueError("Head observation requires the robot Linear/GELU/Linear nine-output head")
        names = {id(module): name for name, module in self.model.named_modules()}
        return head, stages, names

    def architecture(self):
        from src.pretraining.model import VECTOR_ORDER

        if tuple(VECTOR_ORDER[:6]) != QWEN_JOINTS:
            raise ValueError("The trained movement head and Isaac joint order differ")
        description = super().architecture()
        head, modules, names = self._head_parts()
        parameter_names = {id(parameter): name for name, parameter in self.model.named_parameters()}
        stages = []
        widths = ((modules[0].in_features, modules[0].out_features),
                  (modules[0].out_features, modules[0].out_features),
                  (modules[2].in_features, modules[2].out_features))
        for stage, module, (input_width, output_width) in zip(
                ("input_linear", "activation", "output_linear"), modules, widths):
            stages.append({"stage": stage, "module": names[id(module)], "module_type": type(module).__name__,
                           "input_width": input_width, "output_width": output_width,
                           "parameters": [{"name": parameter_names[id(parameter)], "shape": list(parameter.shape),
                                           "dtype": str(parameter.dtype), "numel": parameter.numel()}
                                          for parameter in module.parameters(recurse=False)]})
        output_mapping = [{"raw_index": index, "name": name, "returned_field": "motors", "field_index": index,
                           "transform": "multiply_by_motor_scale", "units": "relative_radians", "robot_command": True}
                          for index, name in enumerate(VECTOR_ORDER[:6])]
        output_mapping += [{"raw_index": index + 6, "name": name, "returned_field": "stop_logits", "field_index": index,
                            "transform": "identity", "units": "logit", "robot_command": True}
                           for index, name in enumerate(VECTOR_ORDER[6:])]
        output_mapping.append({"raw_index": 8, "name": "return_to_text", "returned_field": "return_logits",
                               "transform": "identity", "units": "logit", "robot_command": False})
        description["action_head"] = {
            "module": names[id(head)], "module_type": type(head).__name__, "editable": False,
            "input_width": modules[0].in_features, "hidden_width": modules[0].out_features,
            "output_width": modules[2].out_features, "motor_scale": float(head.motor_scale),
            "input_source": "Final model feature at the newly emitted action marker; the head casts it to float32.",
            "stages": stages, "raw_output_order": [*VECTOR_ORDER, "return_to_text"],
            "robot_command_order": list(VECTOR_ORDER), "output_mapping": output_mapping,
            "connection_mapping": "In each linear stage, weight[row, column] connects input column to output row. "
                                  "A hidden unit j feeds column j of the output linear weight, whose nine rows follow raw_output_order.",
        }
        return description

    @contextmanager
    def _capture(self, rows, token_ids, captures):
        rows = tuple(rows)
        marker_position = next((position for label, position in rows
                                if label == "marker" and int(token_ids[position]) == int(self.model.marker_id)), None)
        handles = []

        def collect(module_name, kind, stage, value):
            captures.append({"component": "action_head", "layer": None, "module": module_name,
                             "kind": kind, "stage": stage, "row": "marker", "token_index": marker_position,
                             "token_id": int(token_ids[marker_position]), "values": value.detach().cpu().clone()})

        try:
            with super()._capture(rows, token_ids, captures):
                if marker_position is not None:
                    head, modules, names = self._head_parts()

                    def head_input(_module, args):
                        collect(names[id(head)], "head_input", "input", args[0][0])

                    def head_output(_module, _args, output):
                        collect(names[id(head)], "head_motors", "motors", output["motors"][0])
                        collect(names[id(head)], "head_stop_logits", "stop_logits", output["stop_logits"][0])
                        collect(names[id(head)], "head_return_logit", "return_to_text", output["return_logits"][0])

                    handles.append(head.register_forward_pre_hook(head_input))
                    for module, kind, stage in zip(modules,
                                                   ("head_linear_output", "head_activation", "head_raw_output"),
                                                   ("input_linear", "activation", "output_linear")):
                        def stage_output(_module, _args, output, module_name=names[id(module)], kind=kind, stage=stage):
                            collect(module_name, kind, stage, output[0])
                        handles.append(module.register_forward_hook(stage_output))
                    handles.append(head.register_forward_hook(head_output))
                yield
        finally:
            for handle in handles:
                handle.remove()


