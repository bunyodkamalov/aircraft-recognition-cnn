# Aircraft-type recognition from synthetic to real satellite imagery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25463969.svg)](https://doi.org/10.5281/zenodo.25463969)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aircraft-recognition-cnn.streamlit.app/)

**Team Pioneers:** Bunyod Kamalov, Ece Yanar

This project sorts civil aircraft in satellite image crops into three size classes: **small**, **medium** and **large civil**. We compare a CNN trained from scratch with a transfer-learning model, EfficientNetB0 pretrained on ImageNet. We also test how well a model trained **only on synthetic images** works on real satellite imagery.

**Links:** [Live web app](https://aircraft-recognition-cnn.streamlit.app/) · [Kaggle notebook](https://www.kaggle.com/code/bunyodkamalov1/aircraft-recognition-cnn-rareplanes) · [Kaggle dataset](https://www.kaggle.com/datasets/bunyodkamalov1/rareplanes) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25463969)

## Repository structure

```
.
├── .streamlit/
│   └── config.toml                      # web app theme
├── app/
│   ├── app.py                           # Streamlit web app (front end)
│   ├── requirements.txt                 # app dependencies
│   └── samples/                         # 9 real test crops (3 per class)
├── models/
│   ├── custom_cnn.keras                 # trained custom CNN
│   └── efficientnetb0.keras             # fine-tuned EfficientNetB0
├── notebooks/
│   └── aircraft-recognition-cnn.ipynb   # full pipeline: data, training, evaluation
├── figures/                             # all plots and the results table
│   ├── model_comparison.csv
│   └── *.png
├── LICENSE
└── README.md
```

## Dataset

We use aircraft crops from the [RarePlanes](https://registry.opendata.aws/rareplanes/) dataset (CosmiQ Works / AI.Reverie, CC BY-SA 4.0). Our 128×128 crops are on Kaggle: [RarePlanes Aircraft Crops](https://www.kaggle.com/datasets/bunyodkamalov1/rareplanes).

| Split | Images | Use |
|---|---|---|
| Real train | 10,375 | split 85/15 into train (8,819) and validation (1,556) |
| Real test | 3,404 | official test set, kept untouched for final evaluation |
| Synthetic train | 9,275 | synthetic-to-real experiment |

The real data is very imbalanced: `large_civil` has only about 500 training images. For this reason we use **class weights** in the loss and report **macro-F1** as the main metric.

![Class distribution](figures/01_class_distribution.png)

![Sample images](figures/02_sample_images.png)

**Augmentation.** Satellite images have no fixed "up". During training we apply random horizontal and vertical flips, rotation (±90°), zoom (10%) and contrast changes (20%).

![Augmentation examples](figures/03_augmentation_examples.png)

## Models

### 1. Custom CNN (baseline, trained from scratch)
- 4 convolutional blocks (32, 64, 128 and 256 filters). Each block has two 3×3 conv layers with Batch Normalization and ReLU, followed by 2×2 max pooling
- Global Average Pooling, then Dropout 0.4, Dense 128 (ReLU), Dropout 0.3 and a softmax output
- About 1.2M parameters
- Adam (lr = 1e-3), early stopping, learning-rate reduction on plateau, best checkpoint by validation loss

### 2. EfficientNetB0 (transfer learning)
- ImageNet-pretrained backbone with a new head (GAP, Dropout 0.3, softmax), about 4.05M parameters
- **Phase 1, feature extraction:** frozen backbone; only the head is trained (lr = 1e-3, 8 epochs)
- **Phase 2, fine-tuning:** the top 40 backbone layers are unfrozen (lr = 1e-5, up to 20 epochs, early stopping). BatchNorm layers stay frozen for stability
- Same augmentation and class weights as the custom CNN, to keep the comparison fair

### 3. EfficientNetB0, synthetic only
- Same architecture with a frozen backbone. The head is trained for 8 epochs **only on synthetic images**, then evaluated on the real test set

## Results

All results are on the real test set (3,404 images).

| Model | Test accuracy | Macro-F1 | Parameters (M) | Training time (min) |
|---|---|---|---|---|
| Custom CNN | 63.5% | 0.57 | 1.21 | 7.7 |
| **EfficientNetB0 (TL)** | **83.5%** | **0.77** | 4.05 | 8.1 |
| EfficientNetB0 (synthetic only) | 65.1% | 0.60 | 4.05 | n/a |

Recall per class, from the confusion matrices:

| Model | small_civil | medium_civil | large_civil |
|---|---|---|---|
| Custom CNN | 0.88 | 0.31 | 1.00 |
| EfficientNetB0 (TL) | 0.92 | 0.74 | 0.91 |
| EfficientNetB0 (synthetic only) | 0.67 | 0.60 | 0.79 |

One-vs-rest ROC AUC:

| Model | small_civil | medium_civil | large_civil |
|---|---|---|---|
| Custom CNN | 0.976 | 0.791 | 0.932 |
| EfficientNetB0 (TL) | 0.988 | 0.931 | 0.968 |

### Key findings
- **Transfer learning wins clearly.** EfficientNetB0 beats the custom CNN by 20 points of accuracy (83.5% vs 63.5%) and 0.20 macro-F1, at almost the same training time. Pretrained features help a lot when labelled data is limited and imbalanced.
- **Medium vs large is the hard pair.** The custom CNN classifies 62% of `medium_civil` aircraft as `large_civil`. EfficientNetB0 cuts that to 22%, but it is still its main error. The two classes look alike from above, and the high class weight on `large_civil` pulls predictions toward it.
- **Synthetic data alone does not close the domain gap.** The synthetic-only model reaches 65.1% accuracy, about 18 points below the model trained on real data.

### Training curves

| Custom CNN | EfficientNetB0 |
|---|---|
| ![Custom CNN curves](figures/custom_cnn_curves.png) | ![EfficientNetB0 curves](figures/efficientnetb0_curves.png) |

### Confusion matrices

**Custom CNN**
![Custom CNN confusion matrix](figures/custom_cnn_confusion_matrix.png)

**EfficientNetB0 (TL)**
![EfficientNetB0 confusion matrix](figures/efficientnetb0_confusion_matrix.png)

**EfficientNetB0 (synthetic only)**
![Synthetic-only confusion matrix](figures/synthetic-only_efficientnetb0_confusion_matrix.png)

### ROC curves
![ROC curves](figures/roc_curves.png)

### Error analysis
Misclassified test images from EfficientNetB0. Besides the medium/large confusion, errors come from aircraft that are partly cropped, shadowed or blurry, or that sit on low-contrast backgrounds.

![Error analysis](figures/error_analysis.png)

## Web app

**Live demo:** https://aircraft-recognition-cnn.streamlit.app/

A Streamlit front end lets anyone try the trained models in the browser, with no installation.

1. **Choose a model:** the fine-tuned EfficientNetB0 or the custom CNN.
2. **Choose an image:** click one of 9 real RarePlanes test crops (3 per class), or upload your own JPG/PNG.
3. **Result:** the predicted class with its confidence and a probability bar for each class. For the samples, the app also shows whether the prediction is correct.

A second tab, **How the models perform**, shows the results table, confusion matrices, training curves, ROC curves and error analysis.

Preprocessing matches training exactly: RGB, bilinear resize to 128×128, pixel values kept in the 0–255 range. Both models do their own normalization internally (a `Rescaling(1/255)` layer in the custom CNN, built-in preprocessing in EfficientNetB0).

![Web app screenshot](figures/web_app.png)

## How to run

### Training notebook (Kaggle)

The notebook was built for Kaggle with a GPU. The easiest way is to open the [Kaggle notebook](https://www.kaggle.com/code/bunyodkamalov1/aircraft-recognition-cnn-rareplanes), which already has the dataset attached.

1. Add the [RarePlanes crops dataset](https://www.kaggle.com/datasets/bunyodkamalov1/rareplanes) to the notebook. It needs a folder with `real/train`, `real/test` and `synthetic/train`, each with `small_civil`, `medium_civil` and `large_civil` subfolders. The notebook finds that folder under `/kaggle/input` by itself.
2. Open `notebooks/aircraft-recognition-cnn.ipynb` and run all cells.
3. Figures and `model_comparison.csv` are saved to `/kaggle/working/figures`, and models to `/kaggle/working/models`.

**Requirements:** Python 3, TensorFlow / Keras, NumPy, pandas, scikit-learn, matplotlib, seaborn.

> Results can vary by a few percentage points between runs, because GPU training is not fully deterministic, even with a fixed seed (42).

### Web app (locally)

Requires Python 3.10–3.12.

```bash
git clone https://github.com/bunyodkamalov/aircraft-recognition-cnn.git
cd aircraft-recognition-cnn
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/app.py
```

Then open http://localhost:8501 in your browser.

## Future work
- Train on a mix of synthetic and real data
- Domain adaptation methods (for example DANN)
- Higher input resolution
- Tune the class weights to reduce medium-to-large errors
- Grad-CAM to see what the models look at

## Citation

If you use this work, please cite:

> Bunyod Kamalov. (2026). bunyodkamalov/aircraft-recognition-cnn: v1.0.0 – Phase 2 submission (Version v1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25463969

## License

The code is released under the MIT License (see `LICENSE`). The RarePlanes data is licensed under CC BY-SA 4.0.
