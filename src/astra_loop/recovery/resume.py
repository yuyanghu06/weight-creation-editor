"""Restore saved weights onto the model built from the original checkpoint."""

from .manifest import checked_file_reference, checked_model


def restore_model(manifest, *, original_checkpoint, restore_version, audit_current):
    """Apply an identified cumulative snapshot and confirm the exact resulting weights."""
    model = checked_model(manifest)
    if model["original_checkpoint"] != original_checkpoint:
        raise ValueError("Load the original checkpoint named in the resume record before restoring weights")

    snapshot = model["manifest_ref"]
    if snapshot is not None:
        restore_version(checked_file_reference(snapshot), model["version_id"])

    audit = audit_current()
    if not isinstance(audit, dict) or str(audit.get("current_state_sha256", "")).lower() != model["state_sha256"].lower():
        raise ValueError("The loaded weights do not match the saved model checksum")
    if audit.get("original_checkpoint", original_checkpoint) != original_checkpoint:
        raise ValueError("The model audit identifies a different original checkpoint")
    if audit.get("version_id", model["version_id"]) != model["version_id"]:
        raise ValueError("The model audit identifies a different saved weight version")
    return audit
