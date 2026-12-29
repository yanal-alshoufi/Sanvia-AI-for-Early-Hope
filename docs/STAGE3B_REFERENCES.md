# Sources and boundaries of evidence

1. Dang et al. (2022), *Impact of artificial intelligence in breast cancer screening with mammography*. [DOI](https://doi.org/10.1007/s12282-022-01375-9) · [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9587927/). Secondary three-category analysis groups 1+2, 3, 4+5. It motivates the endpoint and does not demonstrate superiority of direct three-way training.
2. Hoang et al. (2026), *LENS*. [PLOS ONE](https://doi.org/10.1371/journal.pone.0350720). Mammography-specific hybrid design, combined 4+5 and excluded 3 on VinDr. Here 3 remains separate.
3. *A Comprehensive Study of Transfer Learning, Resolution Reduction, and Multi-View Classification for Breast Cancer Detection in Mammograms*. [DOI](https://doi.org/10.1002/ima.70436) · [Preprint](https://arxiv.org/abs/2503.19945). Publisher metadata checked via Crossref. The binary 1+2 versus 3–5 claim was checked in the accessible preprint. The journal full text was inaccessible.
4. Cui et al. (2019), [Class-Balanced Loss Based on Effective Number of Samples](https://arxiv.org/abs/1901.05555). Effective support weighting.
5. Lin et al. (2017), [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). Focal modulation. Classification performance here is an empirical question.
6. Ren et al. (2020), [Balanced Meta-Softmax for Long-Tailed Visual Recognition](https://arxiv.org/abs/2007.10740). G4 uses the Balanced Softmax component.
7. Menon et al. (2021), [Long-tail learning via logit adjustment](https://arxiv.org/abs/2007.07314). Training-time prior adjustment and inference correction are distinct choices.
8. Nguyen et al. (2023), [VinDr-Mammo dataset paper](https://doi.org/10.1038/s41597-023-02100-7) · [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/). Underlying resource. All counts in this implementation come from the accepted project manifest.
9. Mammo-CLIP [VinDr PNG conversion](https://github.com/batmanlab/Mammo-CLIP/blob/main/src/preprocessing/preprocess_image_to_png_vindr.py) and [pinned annotation reference](https://github.com/batmanlab/Mammo-CLIP/blob/0d68563352c06784400080e140ae3d447e779283/src/codebase/data_csv/vindr_detection_v1_folds.csv). These motivate image-specific geometric checks. A reference row by itself cannot establish provenance of a local image.

The grouping, loss coefficients, safety margins, native patch settings and promotion thresholds are SANVIA hypotheses and protocol choices. No external study supplies a promised performance gain.
