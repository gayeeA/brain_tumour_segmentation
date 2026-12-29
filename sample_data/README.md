# Sample data (for demonstration only)

## slices/
Five axial slices, one from each of five **test** patients (never used for training or model selection),
with the expert masks (`*_mask.tif`). For each patient the slice with the largest annotation was taken, so
these are favourable examples and not a fair picture of average performance.
Source: TCGA lower-grade glioma segmentation data, M. Buda, A. Saha, M. A. Mazurowski,
"Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a
deep learning algorithm", Computers in Biology and Medicine, 2019 (imaging from The Cancer Imaging Archive).
The public release is distributed under CC BY-NC-SA 4.0: academic, non-commercial use.

## volume_case/
One multimodal case (MSD Task01 BrainTumour, BRATS_013): `image.nii.gz` (channels FLAIR, T1, T1ce, T2) and
`label.nii.gz` (1 oedema, 2 non-enhancing, 3 enhancing). Medical Segmentation Decathlon, CC BY-SA 4.0.
This case is probably part of the pretrained model's training pool.

No full dataset is included.
