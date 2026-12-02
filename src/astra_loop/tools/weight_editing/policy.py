"""The weight-editing scope and any limits approved for the current study."""

from dataclasses import dataclass


SCOPE = "ordinary-language-block-parameters"


@dataclass(frozen=True)
class EditPolicy:
    store: str
    fraction: tuple[int, int] | None
    diagnostic_trial_ids: tuple[int | str, ...]
    editable_layer_count: int | None
    editable_layer_indices: tuple[int, ...] | None
    maximum_editable_layers: int | None = None

    @property
    def selection_required(self):
        return self.editable_layer_count is not None or self.maximum_editable_layers is not None

    def accepts_layer_count(self, count):
        if self.maximum_editable_layers is not None:
            return 1 <= count <= self.maximum_editable_layers
        return count == self.editable_layer_count

    def manifest_fields(self):
        fields = {
            "scope": SCOPE,
            "fraction": None if self.fraction is None else {
                "numerator": self.fraction[0], "denominator": self.fraction[1],
            },
            "diagnostic_trial_ids": list(self.diagnostic_trial_ids),
            "editable_layer_count": self.editable_layer_count,
            "editable_layer_indices": None if self.editable_layer_indices is None else list(self.editable_layer_indices),
        }
        if self.maximum_editable_layers is not None:
            fields["maximum_editable_layers"] = self.maximum_editable_layers
        return fields


def validate_edit_policy(config):
    options = config.get("edit_allowance")
    if options is None:
        return None
    if not isinstance(options, dict) or not isinstance(options.get("store"), str) or not options["store"]:
        raise ValueError("An editing study must supply an original-weight store")
    expected = {
        "schema_version": 1,
        "scope": SCOPE,
        "counting_rule": "current_differences_from_original_checkpoint",
        "adapters_editable": False,
        "movement_head_editable": False,
        "original_checkpoint_bound_on_load": True,
    }
    if options.get("scope") != SCOPE or any(
        key in options and (options[key] != value or type(options[key]) is not type(value))
        for key, value in expected.items()
    ):
        raise ValueError("The supplied edit policy must use ordinary language weights and count against the original checkpoint")

    fraction = None
    if "fraction_numerator" in options or "fraction_denominator" in options:
        numerator, denominator = options.get("fraction_numerator"), options.get("fraction_denominator")
        if type(numerator) is not int or type(denominator) is not int or not 0 <= numerator <= denominator or not denominator:
            raise ValueError("An approved edit fraction requires integer numerator and denominator with 0 <= numerator <= denominator and denominator > 0")
        fraction = numerator, denominator

    selection = options.get("layer_selection", {})
    if not isinstance(selection, dict) or type(selection.get("required", False)) is not bool:
        raise ValueError("Supply a valid layer-selection policy")
    if selection.get("selected_layers") is not None or selection.get("selection_manifest_ref") is not None:
        raise ValueError("Open a saved selection from the original-weight store")
    editable_layers = options.get("editable_layer_indices")
    maximum_layers = selection.get("maximum_editable_layers")
    evidence_ids, editable_count = (), None
    if selection.get("required"):
        editable_count, ids = selection.get("editable_layer_count"), selection.get("diagnostic_trial_ids")
        limit = editable_count if editable_count is not None else maximum_layers
        if ((editable_count is None) == (maximum_layers is None) or type(limit) is not int
                or limit < 1 or editable_layers is not None):
            raise ValueError("Evidence-based selection requires one approved exact layer count or maximum and an initially open layer choice")
        if (not isinstance(ids, list) or any(type(item) not in (int, str) or item == "" for item in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("List the distinct trial IDs required for evidence-based layer selection")
        available = config.get("selected_trial_ids")
        if available is not None and not set(ids).issubset(available):
            raise ValueError("Layer selection references trials that are unavailable to this study")
        evidence_ids = tuple(ids)
    elif maximum_layers is not None:
        raise ValueError("An editable layer maximum requires evidence-based selection")
    elif editable_layers is not None:
        if (not isinstance(editable_layers, list) or not editable_layers
                or any(type(index) is not int or index < 0 for index in editable_layers)
                or len(set(editable_layers)) != len(editable_layers)):
            raise ValueError("An explicit editable layer list must contain distinct language-block indices")
        editable_layers = tuple(sorted(editable_layers))

    return EditPolicy(options["store"], fraction, evidence_ids, editable_count, editable_layers, maximum_layers)
