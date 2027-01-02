# Deep Learning-Based Brain Tumour Segmentation Using Attention U-Net for MRI Images

Academic research prototype. **Not a medical device.**

## setup 
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -c "from models.architecture import *; [load_slice_model(n) for n in ('unet','attention_unet','res_attention_unet')]; load_volume_model(); print('All 4 models loaded')"
streamlit run app.py

```

## Run the application
```
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. Python 3.10 or later, 8 GB RAM; no GPU. All weights are included.

## Inputs
| Mode | Input | Output |
|---|---|---|
| 2D models (trained here) | 256x256 3-channel TIFF/PNG (T1, FLAIR, T1 post-contrast), or T1, FLAIR, T1ce NIfTI volumes | whole tumour (FLAIR abnormality) |
| 3D (pretrained) | FLAIR, T1, T1ce, T2 NIfTI, skull-stripped, co-registered, 1 mm | WT, TC, ET |

## Models
| File | Origin |
|---|---|
| models/unet.pth, attention_unet.pth, res_attention_unet.pth | trained in this project (TCGA-LGG, ImageNet-pretrained encoder, 40 epochs, seed 42) |
| models/pretrained_segresnet_brats.pt | **pretrained**, MONAI Model Zoo brats_mri_segmentation 0.4.0, Apache-2.0; not trained here |

## Improved 2D models: same 22 test patients
Retrained with an ImageNet-pretrained ResNet-34 encoder, 256x256 input and stronger augmentation (40 epochs, seed 42).
Threshold 0.5; the improved models average the prediction with its left-right flip.

| Model | Original Dice | Improved Dice | Change (95% CI) | IoU | Precision | Recall | HD95 px |
|---|---|---|---|---|---|---|---|
| U-Net | 0.814 | **0.867** | +0.053 (0.014 to 0.105) | 0.779 | 0.900 | 0.851 | 9.4 |
| Attention U-Net | 0.813 | **0.873** | +0.060 (0.016 to 0.118) | 0.788 | 0.889 | 0.867 | 9.3 |
| Residual Attention U-Net | 0.812 | **0.871** | +0.059 (0.023 to 0.103) | 0.782 | 0.891 | 0.861 | 9.6 |
| Average of all three | 0.826 | **0.874** | +0.048 (0.008 to 0.102) | 0.787 | 0.897 | 0.864 | 9.0 |

These weights are in `models/`; the originals are kept in `models/original/`. Details: `evaluation/improved_results/`.
Reproduce: `python training/train_pretrained.py --model unet --data work/lgg.npz --split training/split.json`, then
`python evaluation/compare_before_after.py --data work/lgg.npz`.

## Original 2D models: 22 unseen test patients (FLAIR abnormality)
| Model | Val Dice | Test Dice | IoU | Precision | Recall | HD95 px |
|---|---|---|---|---|---|---|
| U-Net | 0.821 | 0.814 | 0.701 | 0.809 | 0.848 | 14.4 |
| Attention U-Net | 0.817 | 0.813 | 0.700 | 0.818 | 0.836 | 14.0 |
| Residual Attention U-Net | 0.828 | 0.812 | 0.696 | 0.820 | 0.831 | 13.3 |

Contrary to the expectation stated in the project abstract, the Attention U-Net did not outperform the conventional U-Net in this experiment; the two are statistically indistinguishable.

## Pretrained 3D model, 6 verification cases (likely overlap with its training data; not an accuracy estimate)
| Region | Dice | IoU | Precision | Recall | HD95 mm |
|---|---|---|---|---|---|
| WT | 0.930 | 0.869 | 0.959 | 0.903 | 2.75 |
| TC | 0.916 | 0.851 | 0.949 | 0.894 | 3.65 |
| ET | 0.826 | 0.711 | 0.933 | 0.750 | 2.14 |

IEEE base paper (published, BraTS 2023, different protocol): WT 0.9268, TC 0.9081, ET 0.8707, mean 0.9018.
**It was not reached by the models trained in this project.**

**Do not use the 2D models on skull-stripped BraTS-style data.** Mean whole-tumour Dice on the 6 verification cases was only 0.33-0.52; use the 3D mode there.

## Reproduce
Training data is not included. Download the TCGA-LGG segmentation set ("kaggle_3m" folder), then:
```
python training/prepare_data.py --root path/to/kaggle_3m --out work
python training/train.py --model unet --data work/lgg.npz --split training/split.json --epochs 25
python training/train.py --model attention_unet --data work/lgg.npz --split training/split.json --epochs 25
python training/train.py --model res_attention_unet --data work/lgg.npz --split training/split.json --epochs 25
python evaluation/evaluate_2d.py --data work/lgg.npz
```
Small differences between machines are expected.

## Folders
app.py, models/, utils/, training/, evaluation/ (CSV results and figures), documentation/, sample_data/, tests/
