# Pneumonia Classification on TPU

How do you get the most out of a TPU when training an image classifier? This project measures what keeps a TPU busy, using pneumonia chest X-rays as the test problem.

It began as an IIT Bombay EdTech internship project (April to September 2024). The speed results below come from a separate rerun in December 2026.

**Full report:** [Pneumonia_TPU_Report_2026.pdf](Pneumonia_TPU_Report_2026.pdf)

## Speed (2026 rerun, one TPU v5e chip)

| Step | Images/s | Compared with baseline | Share of speed limit |
|---|---|---|---|
| Baseline: simple pipeline, batch 32 | 709 | 1.0x | 31% |
| + parallel decode, cache, prefetch | 2,299 | 3.2x | 100% |
| + batch size 128 | 3,380 | 4.8x | 100% |
| + mixed precision | 6,480 | 9.1x | 100% |

- The baseline is the unoptimised setup on the same TPU, not a GPU.
- "Speed limit" is the same model fed one repeated batch, so it never waits for images.
- These are benchmark speeds, measured without image augmentation. The full EfficientNet training run was much slower, at about 33 images/s. The report covers this.

## Accuracy (624 test images)

| Model | Year | Trained on TPU | Accuracy | Recall | AUC |
|---|---|---|---|---|---|
| CNN from scratch | 2024 | Yes (8 cores) | 79.8% | 97.9% | not measured |
| EfficientNet-B0 | 2024 | Not set up to | 85.4% | 93.3% | 0.94 |
| EfficientNet-B0, cutoff 0.5 | 2026 | Yes (1 chip) | 84.6% | 99.2% | 0.970 (95% CI 0.957-0.980) |
| EfficientNet-B0, cutoff 0.15 | 2026 | Yes (1 chip) | 79.8% | 99.7% | same model |

The 2024 rows use a cutoff of 0.5. For 2026, the 0.15 cutoff was picked on validation data, not test data. Specificity was 60.3% at 0.5 and 46.6% at 0.15. The 2026 CNN run failed (validation AUC stuck at 0.50), so its scores in the results files are not valid.

## What is in this repo

| File | What it is |
|---|---|
| `2026 rerun/v1.ipynb` | 2026 rerun, with its saved output (Keras with JAX, tf.data input) |
| `2026 rerun/results.json` | All measured speeds, scores and training history |
| `2026 rerun/test_predictions_*.csv` | Label and predicted probability for each test image |
| `2026 rerun/charts.png` | Charts saved by the notebook |
| `Classification on tensorflow dataset/` | 2024 CNN, trained on 8 TPU cores with TensorFlow TPUStrategy |
| `Classification on Kaggle dataset/` | 2024 EfficientNet-B0 |
| `Pneumonia_TPU_Report_2026.pdf` | Current report. It replaces the earlier project PDF |

## Run it

1. Open `2026 rerun/v1.ipynb` in Google Colab.
2. Choose **Runtime > Change runtime type > TPU**.
3. Choose **Run all**. The dataset downloads by itself.

## Credits

- The CNN design and TPU setup follow the Keras tutorial [Pneumonia Classification on TPU](https://keras.io/examples/vision/xray_classification_with_tpus/).
- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney on Kaggle.

This is a study of training speed, not a medical tool.
