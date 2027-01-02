# Deep Learning-Based Brain Tumour Segmentation Using Attention U-Net for MRI Images

Academic research prototype. **Not a medical device.**

## Setup (Windows)
You need Python 3.10 or later, 8 GB RAM and about 3 GB of free disk space. No GPU is needed.

**1. Get the code**
```
git clone https://github.com/gayeeA/brain_tumour_segmentation.git
cd brain_tumour_segmentation
```

**2. Add the models.** They are too large for the repository and are shared as four zip files. Extract each zip and
copy the model file into the `models` folder, without renaming it:

| Zip | File to copy into `models/` |
|---|---|
| unet.zip | unet.pth |
| attention_unet.zip | attention_unet.pth |
| res_attention_unet.zip | res_attention_unet.pth |
| segresnet_3d.zip | finetuned_segresnet_brats.pt |

**3. Install and check** (Linux/macOS: `source venv/bin/activate`)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -c "from models.architecture import *; [load_slice_model(n) for n in ('unet','attention_unet','res_attention_unet')]; load_volume_model(); print('All 4 models loaded')"
```
**4. Run**
```
streamlit run app.py
```
Open http://localhost:8501. "Model weights not found" means a file from step 2 is missing or in the wrong folder.

## Try the samples
- **2D:** choose *Use a bundled test-patient slice*, pick a sample and press *Segment tumour*. The app shows the predicted
  mask, an overlay, the expert's annotation and the Dice score (1.0 = perfect match).
- **3D:** choose *3D multimodal*, then *Use the bundled sample case*. Teal is oedema, red is the necrotic or
  non-enhancing core and yellow is enhancing tumour.

## Inputs
| Mode | Input | Output |
|---|---|---|
| 2D models (trained here) | 256x256 3-channel TIFF/PNG (T1, FLAIR, T1 post-contrast), or T1, FLAIR, T1ce NIfTI volumes | whole tumour (FLAIR abnormality) |
| 3D (pretrained, fine-tuned here) | FLAIR, T1, T1ce, T2 NIfTI, skull-stripped, co-registered, 1 mm | WT, TC, ET |

## Models
| File | Origin |
|---|---|
| models/unet.pth, attention_unet.pth, res_attention_unet.pth | trained in this project (TCGA-LGG, ImageNet-pretrained encoder, 40 epochs, seed 42) |
| models/finetuned_segresnet_brats.pt | MONAI Model Zoo brats_mri_segmentation 0.4.0 (Apache-2.0, BraTS 2018), **fine-tuned in this project** on BraTS 2020 |
| models/pretrained_segresnet_brats.pt | the same model before fine-tuning; only needed to repeat the 3D training or evaluation |

## 3D model: 40 unseen BraTS 2020 patients
The test patients were not in BraTS 2018 (the original training data) and were not used for fine-tuning.

| Dice | WT | TC | ET | Mean |
|---|---|---|---|---|
| Pretrained | 0.912 | 0.928 | 0.879 | 0.906 |
| **Fine-tuned here** | **0.934** | **0.930** | **0.898** | **0.920** |
| IEEE base paper (BraTS 2023) | 0.927 | 0.908 | 0.871 | 0.902 |

Mean gain from fine-tuning +0.014 (95% CI 0.006 to 0.023). The result is comparable to the base paper, but the datasets
differ, so it is not a head-to-head comparison. The fine-tuned scores use 8-flip averaging (the "Higher accuracy" box in
the app, off by default because it is slow on a CPU). Details: `evaluation/results_3d/`.

## Improved 2D models: same 22 test patients
Retrained with an ImageNet-pretrained ResNet-34 encoder, 256x256 input and stronger augmentation (40 epochs, seed 42).
Threshold 0.5; the improved models average the prediction with its left-right flip.

| Model | Original Dice | Improved Dice | Change (95% CI) | IoU | Precision | Recall | HD95 px |
|---|---|---|---|---|---|---|---|
| U-Net | 0.814 | **0.867** | +0.053 (0.014 to 0.105) | 0.779 | 0.900 | 0.851 | 9.4 |
| Attention U-Net | 0.813 | **0.873** | +0.060 (0.016 to 0.118) | 0.788 | 0.889 | 0.867 | 9.3 |
| Residual Attention U-Net | 0.812 | **0.871** | +0.059 (0.023 to 0.103) | 0.782 | 0.891 | 0.861 | 9.6 |
| Average of all three | 0.826 | **0.874** | +0.048 (0.008 to 0.102) | 0.787 | 0.897 | 0.864 | 9.0 |

The zip files contain the improved weights. The original weights are not distributed. Details:
`evaluation/improved_results/`.

## Original 2D models: 22 unseen test patients (FLAIR abnormality)
| Model | Val Dice | Test Dice | IoU | Precision | Recall | HD95 px |
|---|---|---|---|---|---|---|
| U-Net | 0.821 | 0.814 | 0.701 | 0.809 | 0.848 | 14.4 |
| Attention U-Net | 0.817 | 0.813 | 0.700 | 0.818 | 0.836 | 14.0 |
| Residual Attention U-Net | 0.828 | 0.812 | 0.696 | 0.820 | 0.831 | 13.3 |

In both versions, the difference between the Attention U-Net and the plain U-Net is not statistically reliable.

**Do not use the 2D models on skull-stripped BraTS-style data;** they were not trained on it. Use the 3D mode there.

## Reproduce
Training data is not included. Download the TCGA-LGG segmentation set ("kaggle_3m" folder), then:
```
python training/prepare_data.py --root path/to/kaggle_3m --out work
python training/train_pretrained.py --model unet --data work/lgg.npz --split training/split.json --out runs_pre
python evaluation/compare_before_after.py --data work/lgg.npz --after runs_pre
```
Repeat the training line for `attention_unet` and `res_attention_unet`. An NVIDIA GPU is strongly recommended.
`training/train.py` and `evaluation/evaluate_2d.py` belong to the original models.

3D model, with BraTS 2020 downloaded:
```
curl -L -o models/pretrained_segresnet_brats.pt https://huggingface.co/MONAI/brats_mri_segmentation/resolve/main/models/model.pt
python training/prepare_brats.py --root path/to/brats20 --out work3d
python training/finetune_3d.py --data work3d --out runs3d
python evaluation/evaluate_3d.py --data work3d --weights runs3d/best.pt
```
The published 3D weights are from epoch 9; training was stopped after epoch 10 because validation Dice had levelled off.
Small differences between machines are expected.

## Folders
app.py, models/, utils/, training/, evaluation/ (CSV results and figures), documentation/, sample_data/, tests/
