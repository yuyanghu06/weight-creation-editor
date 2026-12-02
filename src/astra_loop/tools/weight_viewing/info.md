# Weight inspection

`inspection.py` saves CPU copies of the loaded weights and reads recorded model
activity from a trial. Astra can request numerical analysis on saved inputs. The
runner counts the request, then `analysis_worker.py` reads the files in a separate
process and records its printed output and any saved candidate tensors. That
process receives file references and has no loaded robot model.

For a directly selected edited snapshot, current weights are available for
inspection. To use `load_original`, open the original checkpoint with the
study's approved editing policy and restore the saved version.
