"""Keep confirmed, model-visible observations separate from simulator records."""

from copy import deepcopy


CAMERA_MAPPING = {"front": "overhead", "wrist": "wrist"}


def model_projection(reply):
    projected = {}
    if reply.get("observation") is not None:
        observation = reply["observation"]
        projected["observation"] = {key: deepcopy(observation[key]) for key in
            ("status", "turn_id", "state", "image_refs", "camera_mapping", "frame_timing")}
    if reply.get("feedback") is not None:
        feedback = reply["feedback"]
        projected["feedback"] = {key: deepcopy(feedback[key]) for key in
            ("tool", "arguments", "status", "reason") if key in feedback}
    return projected
