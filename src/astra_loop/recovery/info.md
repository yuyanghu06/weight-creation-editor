# Runner restart

`manifest.py` writes one `resume.json` for the study. It records which original
model and saved weight version to load, as well as the experiment progress and
last recorded simulator details. It checks the study binding and the hashes of
the configuration and weight manifest files. A relative file reference starts
from the folder containing `resume.json`.

`resume.py` takes an already loaded original model, applies the saved weights
when present, and checks that the restored weights match the recorded checksum.
The runner handles attempt records, simulator checks, and any unresolved action.

## What goes in the saved directory

Put the restart record in the runner directory, for example
`data/astra_runs/<study>/<runner>/resume.json`. Keep its referenced files
available. The original checkpoint can be shared across studies.

| Record | What it identifies |
| --- | --- |
| `binding` | The study and its verified inputs, including the config supplied by the runner |
| `model` | The original checkpoint, current version, cumulative weight snapshot when needed, and exact weight checksum |
| `progress` | Used counts, completed and active attempts, trial and request records, and the runner's current study position |
| `simulator` | The attached session and any uncertainty about its last action |

Keep large inputs, outputs, images and native weights in their own files.
The runner's trial and request records are the evidence backing its saved
progress. Keep their paths with the saved run.

## What happens on restart

1. Verify the saved study and load the original checkpoint.
2. Apply the saved cumulative version once through the normal weight restore
   code and compare the loaded weight checksum.
3. Restore the saved run progress and expose it through runner status. An
   attempt interrupted in flight keeps its charge and an unknown outcome.
4. Give control back to Astra. It selects the next trial or edit through the
   runner's tools. Isaac loads the next saved scene when asked.

The loader resumes at an attempt boundary. Continuing the same physical
attempt would require a simulator snapshot that Isaac can restore and the
matching Qwen session. Older archived runs retain their original recovery
paths. Convert their records into the common format if they need to use
this loader.

[Run 2 restart commands](../../../docs/astra-trials/run-2/scripts/info.md)
