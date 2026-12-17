# Trained checkpoints

Obtain the original authorized InspectAI research package from the project maintainer and copy the following files into this directory. The public Git repository contains the architecture, registry, and original SHA-256 values. Public model downloads are pending verification of redistribution rights for the baseline and its derived checkpoints. Keep the exact original names.

| File | Use | SHA-256 |
| --- | --- | --- |
| `HR_DPGS_E3.pt` | Default high-resolution model | `9cca58c848d432dfafff1778253609e1f3c726a942a9fcb7b749b44359e1e0f6` |
| `Original_C.pt` | Ungated baseline | `b6b7ce974a5cdf233b9ac015ef5c6aa396e3532397584c7e349d0a645f7faab5` |
| `Progressive_E3.pt` | Progressive fine-tuned comparison | `4428ff333d7ba6a056d227b44636c7248ed83b5ce1cbf285bcf6bc9f32409bbc` |
| `End_to_End_E1.pt` | End-to-end fine-tuned comparison | `b2c6c2f8bf7fa078da91b37d76edd4c8f5b63debaf3f891d41d9b268b5686445` |

```powershell
Get-FileHash -Algorithm SHA256 -Path models\*.pt
.\.venv\Scripts\python.exe scripts\verify_model.py
```

The API checks the hash, strictly loads the state dict with `weights_only=True`, and verifies checkpoint metadata and parameter count. The loader uses the packaged weights and requires no pretraining download. The four files total approximately 203 MiB. An authorized future GitHub Release can distribute the same files without adding that payload to Git history. [Data and artifact provenance](../docs/research/provenance.md)
