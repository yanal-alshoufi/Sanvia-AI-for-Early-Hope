# Stage 3 corrective implementation

## Runtime

The failing [job](https://github.com/yanal-alshoufi/Sanvia-AI-for-Early-Hope/actions/runs/52326797757) reached the HRNet class definition during timm import. Its torch.jit.interface decorator was unavailable with torch 2.16.0+cpu. The unbounded CPU install permitted this incompatible upgrade. CI now installs Python 3.12 and pinned direct requirements, including torch 2.8.0+cpu, torchvision 0.23.0+cpu and timm 1.0.22. It probes the decorator, loaded versions, compiled NMS and actual model import before running all tests in one process.

Use requirements-cpu.txt on Linux CPU. Colab installs requirements-colab.txt with constraints generated from its installed binary pair. A failed check stops before model construction. Restart the runtime, rerun all cells and, if still incompatible, choose a runtime with matching CUDA builds supporting the tested APIs. Avoid installing CPU requirements in Colab. No runtime replacement or real backup is automatic.

## Recommended sequence

1. CHECK on CPU with the default P0, seed 42 and all approvals false. Review aggregate counts, protected data conditions and available SSD. Run RECOVERY_TEST for a temporary synthetic interruption drill.
2. PREPROCESS for a quick inspection. Run SPATIAL_AUDIT with P2 and the chosen input policy. Follow [annotation validation](STAGE3_ANNOTATION_VALIDATION.md) and [spatial supervision](STAGE3_SPATIAL_SUPERVISION.md). The original AUDIT mode inspects staged inputs only.
3. When authorized, benchmark P0 on the intended GPU and train it explicitly. Measure P1 separately. Keep classification available while alignment remains unresolved.
4. After spatial verification, evaluate P2 vs P3 and P2 vs P2_K3. SCREEN and full P4 each require a separate choice. Retain private predictions for paired inference. COMPARE before CONFIRM. Seed 42 is exploratory. Repeat a single candidate and P0 at 123 and 2026 after selection. EXPORT replays the requested checkpoint on validation.
5. Keep real backups off until both private backup controls are approved. Never share executed notebooks, per-image records, predictions or weights publicly.

## Identity and validation

The protocol binds the named study, sealed dataset, split and source digest. Changing only the projection leaves P0 and P1 identities intact. Full configuration, code revision, pretrained weights, precision and hardware remain recorded. Local arms add the geometry version, exact manifest digest and reviewed report ID. A local resume requires the exact identity. Use a separate named protocol for an incompatible replacement. CHECK lists historical protocols. Use analysis.records with a prior protocol to authenticate and recover its aggregate results. Compare selected records with analysis.comparison only when dataset, split, software, hardware, selection endpoint and controlled settings match. Localization comparisons further require identical geometry, review and preprocessing. Preserve older overall-selected results separately.

BI-RADS Macro F1 selects the primary checkpoint. Compare two-sided study swaps using this endpoint. Use 2,000 paired study resamples for marginal and difference intervals. Holm families separate seed-42 exploration from the two confirmation seeds. Results are conditional on the available paired predictions. Report missing comparisons and avoid interpreting an incomplete family as confirmation. Report class 3–5 correct counts and supports, suspicious-group counts, specificity, density, missed high-suspicion cases, absolute errors of at least two grades and cost. With only 13 class-5 cases, one case shifts recall by 7.69 percentage points. Review uncertainty and counts before any conclusion.

## Implementation evidence

The metadata replay and 32 training views are described in the validation report. The synthetic interruption drill uses CPU BF16 and an enabled scaler, restores the checkpoint from a separate local directory and compares model, optimizer, scheduler, scaler, RNG and three best states to uninterrupted execution. Real Colab, mounted Drive recovery, GPU precision, pretrained downloads, full staging and training remain unvalidated here. There is no promotion or clinical claim.
