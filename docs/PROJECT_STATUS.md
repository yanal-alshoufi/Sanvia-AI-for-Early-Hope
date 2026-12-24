# SANVIA project status

Current branch `stage2-clean-three-backbones`. Use [the clean registry and recovery guide](clean_transfer.md) and [implementation ledger](stage2_implementation_status.md). The public repository carries procedures and decisions only. Keep audit identifiers, mapping files, validation rows, models and the private analysis elsewhere.

## Lineage and decisions

- Historical Stage 1 remains at `050eae24f2d4ee5be9d9f9f3f929e3fa672f6a3a`. The prior transfer implementation at `c5aa2d84a1f195647a73555020794a6d49ce430e` is already an ancestor of the clean branch base `42eb33ba1ac3232b091e652175a308f1f8ddaf53`.
- The separate clean benchmark used the pinned revision `bd307cc3d78e457409f27f4d735b87ba70022529`. Preserve its selection, V2 label policy and split. The new roster and single training seed are post-results research decisions.
- Import the three clean references only after strict runtime and target matching. The archived reports support paired comparisons. Missing historical weights prevent model recovery from reports alone. Preserve the best newly adapted model for each backbone even if a different model wins.
- The previous source-only pilot completed four FP32 exports. Its CMMD mapping has a documented single-investigator exception. Keep the prior and clinical holds, exclude unlabeled breasts from pathology supervision and preserve source-specific label spaces. No FULL authorization exists.

## Roadmap

| Step | State | Verified work and next gate |
|---|---|---|
| 1 | COMPLETED | Replayed 24 clean records, 96 file digests and validation evidence. Keep training variability and validation uncertainty separate. |
| 2 | COMPLETED | Recorded literature review and methodological limitations in the private report. |
| 3 | COMPLETED | Implemented the nine-cell design, strict imports, paired analyses and portable classifier export. Colab CHECK matched all three references at `a014da0`. Repeat on the selected training revision. |
| 4 | COMPLETED | Source evidence, annotation hashes, file lists and partitions matched. Colab AUDIT on 125125c matched all 8,715 source files and the three reference scores. |
| 5 | COMPLETED | [Storage and recovery](stage2_storage.md) tested with synthetic interruptions. Local storage and all six pilot exports passed on the T4 runtime. |
| 6 | PILOT PASSED | Six source-only FP32 arms on 125125c passed. Keep the original evidence. The subsequent budget review retained 216 updates per arm and changed source allocation and transfer to stage endpoints. |
| 7 | READY FOR REVIEW | Source updates 104/80/32 and final-stage transfer implemented. Six source fits and six target fits require separate FULL authorization and three valid reference imports. Verify the local ZIP. |
| 8 | PENDING | Report six baseline contrasts and three strategy contrasts, errors, support, negative transfer and resource use. |
| 9 | OPTIONAL | Predefine and authorize any ablations separately. |
| 10 | PENDING | Lock selection, weights, calibration and thresholds using development evidence. |
| 11 | PENDING | Evaluate explanations and errors on development data. |
| 12 | REQUIRES APPROVAL | Keep official test images locked until the final evaluation decision. |
| 13–15 | PENDING | Scientific report, research prototype and final research delivery. |

## Evidence limits

The previous audit had no unresolved similarity decisions. The saved eligible training and validation groups were disjoint by patient within each source. No exact file or decoded-pixel hash overlap appeared across those partitions or against the saved VinDr development inventory. These checks depend on the saved inventories. Anonymized identifiers cannot rule out the same person across independently released collections. INbreast lacks reliable study identifiers and validation support for BI-RADS 4b. CBIS-DDSM finding supervision uses positive-only masks. The source tasks and target heads remain separate.
