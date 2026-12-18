# Vehicle Image Classification: Custom CNN vs Transfer Learning

Classifies small 32×32 images as **airplane**, **automobile** or **truck**, and compares two approaches:

1. A **custom CNN** built from scratch
2. **Transfer learning** with a pre-trained **MobileNetV2**, fine-tuned on this dataset

Built for the ADL (deep learning) module of the Diploma in AI & Data Engineering (Nanyang Polytechnic), by **Ryan Yong**.

## Results

| Model | Best validation accuracy | Best validation loss | Epochs (early stopping) |
|---|---|---|---|
| Custom CNN | 88.5% | 0.305 | 18 (best weights from epoch 13) |
| **MobileNetV2 (fine-tuned)** | **94.3%** | **0.173** | 10 (best weights from epoch 7) |

Transfer learning reached **about 6 percentage points higher accuracy** and **lower loss**, and converged in fewer epochs.

---

## Dataset

[`dataset_transport/`](dataset_transport): 7,500 RGB images, 32×32 pixels, in 3 balanced classes.

| Split | Airplane | Automobile | Truck | Total |
|---|---|---|---|---|
| Train | 2,000 | 2,000 | 2,000 | 6,000 |
| Test | 500 | 500 | 500 | 1,500 |

The test set is also used as the validation set during training.

## Model 1: Custom CNN

Designed for small 32×32 images:

- **Two convolution blocks**, each with 2 × Conv2D (32 then 64 filters, ReLU) → BatchNorm → MaxPooling → Dropout (0.25)
- **Classifier:** Flatten → Dense (512, ReLU) → BatchNorm → Dropout (0.5) → Dense (3, softmax)
- **2,167,587 parameters**
- **Data augmentation:** rotation (20°), width/height shifts (10%), horizontal flips
- **Training:** Adam, categorical cross-entropy, batch size 32
- **Callbacks:** EarlyStopping (patience 5, restores best weights) and ReduceLROnPlateau (halves the learning rate after 3 epochs without improvement)

![CNN training curves](docs/cnn_training_curves.png)

## Model 2: Transfer learning with MobileNetV2

- **Base model:** MobileNetV2 pre-trained on ImageNet, chosen for efficient feature extraction
- **Input:** 32×32 images upscaled to 96×96
- **Stage 1:** base layers frozen, with a custom classification head (with dropout) trained on top
- **Stage 2 (fine-tuning):** the **last 30 layers** unfrozen and trained with a low learning rate (Adam, 5e-5)
- **Callbacks:** EarlyStopping (patience 3) and ReduceLROnPlateau (halves the learning rate after 2 epochs)

## Comparison

| | Custom CNN | MobileNetV2 transfer learning |
|---|---|---|
| Accuracy | ~88.5% | ~94.3% |
| Training | Needed careful tuning and more epochs | Converged faster |
| Model size | Simpler and lighter | Slightly more resource-intensive |
| Generalisation | Can struggle with complex features on limited data | Stronger, thanks to features learned from large-scale data |

**Conclusion:** the custom CNN is simpler and lighter, but transfer learning gives better accuracy, lower loss and more reliable generalisation, so it's the better choice for harder image classification tasks.

---

## Running it

```bash
pip install -r requirements.txt
jupyter notebook vehicle_classification.ipynb
```

The notebook reads images from `dataset_transport/` in the repo folder.

> **Note:** the cells that set up MobileNetV2 and train its first stage aren't in this notebook. It starts at the fine-tuning step (`Cell TL-6`), so the transfer learning section won't run from top to bottom as-is. The custom CNN section runs on its own.

## Tech stack

Python · TensorFlow / Keras · MobileNetV2 · Matplotlib · Jupyter
