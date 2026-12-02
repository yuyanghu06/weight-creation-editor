"""Inspect the implementation actually selected by Hugging Face's GDN wrapper."""

from __future__ import annotations

import inspect


def inspect_gdn_backend(function=None):
    """Report the callable in the decorated wrapper, rather than installed packages.

    The pinned Transformers wrapper closes over ``implementation`` and
    ``is_new_implementation``.  Follow its function closures as well as the
    normal ``__wrapped__`` chain because an outer decorator may hide those cells.
    """
    if function is None:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
        function = torch_chunk_gated_delta_rule
    pending, seen = [function], set()
    while pending:
        current = pending.pop(0)
        if id(current) in seen or not inspect.isfunction(current):
            continue
        seen.add(id(current))
        cells = {}
        for name, cell in zip(current.__code__.co_freevars, current.__closure__ or ()):
            try:
                cells[name] = cell.cell_contents
            except ValueError:
                pass
        implementation = cells.get("implementation")
        if callable(implementation) and "is_new_implementation" in cells:
            module = getattr(implementation, "__module__", "")
            selected_new = cells["is_new_implementation"] is True
            return {"implementation_module": module,
                    "implementation_name": getattr(implementation, "__qualname__", repr(implementation)),
                    "is_new_implementation": selected_new,
                    "is_fast_gdn": selected_new and (module == "fla" or module.startswith("fla.")),
                    "selection_verified": True}
        pending.extend(value for value in cells.values() if inspect.isfunction(value))
        wrapped = getattr(current, "__wrapped__", None)
        if wrapped is not None:
            pending.append(wrapped)
    return {"implementation_module": getattr(function, "__module__", ""),
            "implementation_name": getattr(function, "__qualname__", repr(function)),
            "is_new_implementation": None, "is_fast_gdn": False,
            "selection_verified": False}
