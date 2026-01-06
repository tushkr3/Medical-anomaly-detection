
# Medical Anomaly Detection using Masked Autoencoders

A comprehensive implementation of masked autoencoders for unsupervised anomaly detection in medical imaging. This repository provides a robust framework for detecting anomalies in medical images using state-of-the-art deep learning techniques.

## 🎯 Key Features

- **Unsupervised Learning**: Train using only healthy samples
- **Masked Autoencoder Architecture**: Advanced reconstruction-based anomaly detection
- **Multi-Dataset Support**: Compatible with BraTS2020 and LUNA16 datasets
- **Pseudo-Abnormal Generation**: Novel approach for creating synthetic anomalous samples
- **High Performance**: Achieves competitive AUROC scores on medical imaging benchmarks

## 🔬 Methodology

This implementation leverages Masked Autoencoders (MAE) to learn the structure of normal medical images. The framework consists of:

1. **Pretraining Phase**: MAE learns to reconstruct masked regions of healthy samples
2. **Reconstruction Extraction**: Generate reconstructions for training data
3. **Anomaly Classification**: Train classifier on reconstruction differences
4. **Pseudo-Abnormal Module**: Creates synthetic anomalous samples by altering reconstructions

### 🌟 Overview

We tackle anomaly detection in medical images training our framework using only healthy samples. We propose to use the Masked Autoencoder model to learn
the structure of the normal samples, then train an anomaly classifier on top of the difference between the original image and the reconstruction provided by the masked autoencoder. We train the anomaly classifier in a supervised manner using as negative
samples the reconstruction of the healthy scans, while as positive samples, we use pseudo-abnormal scans obtained via our novel
pseudo-abnormal module. The pseudo-abnormal module alters the reconstruction of the normal samples by changing the intensity of several regions.

## 📊 Supported Datasets

### BraTS2020 Brain Tumor Dataset
- Download from [Kaggle BraTS2020](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data)
- Contains multi-modal brain MRI scans
- Optimized for brain tumor anomaly detection

### LUNA16 Lung Nodule Dataset  
- Download from [LUNA16 Grand Challenge](https://luna16.grand-challenge.org/Data/)
- CT scan dataset for lung nodule detection
- Includes candidate annotations for training

## 📁 Dataset Organization

The dataset splits are provided in the `dataset/` folder:
- **BraTS2020**: Slice-level splits with individual image names
- **LUNA16**: Region-level splits using candidate.csv row numbers

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch torchvision timm==0.3.2 tensorboard pillow numpy
```

### Environment Setup
```bash
git clone https://github.com/tushkr3/Medical-anomaly-detection.git
cd Medical-anomaly-detection
```


## � Training tPipeline

### Step 1: Pretrain the Masked Autoencoder

```bash
python main_pretrain.py \
    --batch_size 128 \
    --model mae_vit_base_patch16 \
    --mask_ratio 0.75 \
    --epochs 1600 \
    --warmup_epochs 40 \
    --output_dir ./checkpoints/mae_pretrained \
    --blr 1.5e-4 \
    --weight_decay 0.05 \
    --data_path /path/to/normal/samples
```

### Step 2: Extract Reconstructions

```bash
python extract_reconstructions.py \
    --dataset brats \
    --mask-ratio 0.85 \
    --model-path ./checkpoints/mae_pretrained/checkpoint-1599.pth \
    --batch-size 64 \
    --num-trials 4 \
    --output-folder ./reconstructions
```

**Note**: Update dataset paths in `extract_reconstructions.py` and run for train/val/test splits.

### Step 3: Train Anomaly Classifier

```bash
python main_finetune.py \
    --batch_size 128 \
    --model vit_base_patch16 \
    --finetune ./checkpoints/mae_pretrained/checkpoint-1599.pth \
    --epochs 100 \
    --weight_decay 0.05 \
    --drop_path 0.1 \
    --nb_classes 2 \
    --output_dir ./checkpoints/anomaly_classifier \
    --data_path ./reconstructions
```

### Step 4: Model Evaluation

```bash
python evaluate_sup.py \
    --dataset brats \
    --model-path ./checkpoints/anomaly_classifier/best_model.pth \
    --batch-size 64
```

## � Perfuormance Results

| Dataset | AUROC Score | Model Architecture | Training Epochs |
|---------|-------------|-------------------|-----------------|
| BraTS2020 | **0.899** | MAE + ViT-Base | 1600 + 100 |
| LUNA16 | **0.634** | MAE + ViT-Base | 1600 + 100 |

## 🏗️ Architecture Details

- **Encoder**: Vision Transformer (ViT) with patch-based processing
- **Decoder**: Lightweight reconstruction network
- **Mask Ratio**: 75% for pretraining, 85% for reconstruction
- **Patch Size**: 16x16 pixels
- **Input Channels**: 1 (grayscale medical images)

## 📝 Project Structure

```
Medical-anomaly-detection/
├── dataset/                 # Dataset splits and configurations
│   └── split/
│       ├── brats/          # BraTS2020 splits
│       └── luna16/         # LUNA16 splits
├── util/                   # Utility functions and helpers
│   ├── datasets.py         # Dataset loading utilities
│   ├── misc.py            # Miscellaneous helper functions
│   └── pos_embed.py       # Positional embedding utilities
├── models_mae.py          # Masked Autoencoder implementation
├── models_vit.py          # Vision Transformer models
├── main_pretrain.py       # Pretraining script
├── main_finetune.py       # Fine-tuning script
├── extract_reconstructions.py  # Reconstruction extraction
├── evaluate_sup.py        # Model evaluation
└── README.md             # This file
```

## 🔧 Configuration Options

### Hyperparameters
- **Learning Rate**: 1.5e-4 (base learning rate)
- **Batch Size**: 128 (adjustable based on GPU memory)
- **Weight Decay**: 0.05
- **Warmup Epochs**: 40
- **Drop Path**: 0.1 (for regularization)

### Model Variants
- `mae_vit_base_patch16`: Base model (recommended)
- `mae_vit_large_patch16`: Large model (higher capacity)
- `mae_vit_huge_patch14`: Huge model (maximum performance)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built upon the foundational work of [Facebook's MAE](https://github.com/facebookresearch/mae)
- Inspired by advances in self-supervised learning for medical imaging
- Thanks to the medical imaging community for providing valuable datasets
