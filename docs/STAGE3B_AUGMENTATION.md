# Online augmentation and geometry

AUG1 samples independent geometry and photometry switches with probability 0.5 each. Rotation is bounded by ±3°, translation by 1.5% per axis, scale by 0.97–1.00, and brightness and gamma multipliers by 0.95–1.05. Contrast defaults to unity. Restrict an isolated contrast trial to 0.95–1.05. Apply intensity changes to positive pixels, leaving black padding black before standardization. No vertical or unverified horizontal flips, aggressive crops, elastic warps, erasing, blur, CutMix, MixUp, pixel SMOTE or synthetic lesions.

Seed each draw from global seed, epoch, sample identity, view and occurrence. A shared option substitutes a pair key and protects both view extents. Default independent transforms respect different acquisition geometry. Each worker receives the epoch in its sample request. Validation, frozen screens and inference disable randomness.

Let M map the PNG to letterbox coordinates and A represent the sampled affine about the image center with rounded pixel translations. Use AM for all four box corners and (AM)⁻¹ for native localization. Reduce angle, translation and scale as needed to enclose image corners. After 12 unsuccessful attempts disable geometry. Reject supervision when boxes fall outside the valid extent. Unknown localization receives no loss. Never persist augmented replicas.

AUG0 is the deterministic ablation. AUG2 samples the historical policy with the current boundary guard. AUG3 adds low Gaussian noise (σ=.003, probability .15) under a documented advanced gate. Select one policy per protocol. Review private PNG, resized, letterboxed, normalized and online panels before fitting.

A smoke check over 32 training views and 14 synthetic epoch draws per view used the image key as an audit seed. 233/448 geometric transforms were nonidentity, with finite in-range output. This is a boundary and numerical check. Actual training uses the paired sample ID. Check the entire preparation report on CPU before training.
