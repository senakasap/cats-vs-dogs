# Cats vs. Dogs Classification with CNNs

Final project for the course **EEE443 Neural Networks**  in Bilkent University. Group project, January 2024.

We trained convolutional neural networks to classify images from the
[Microsoft Cats and Dogs dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765)
(25,000 images, 80/20 train/validation split), with the goal of reaching over 85% validation accuracy.

## What we did

- **Grid search** over 32 CNN configurations (loss, pooling type, batch size, kernel size, number of filters)
- **Optimization** of the two best models with dropout, L2 regularization, momentum and early stopping
- **Grayscale vs. RGB** comparison
- **Transfer learning** with a pretrained MobileNetV2
- **Convolutional autoencoder** for image reconstruction

## Results

| Model | Validation accuracy |
|---|---|
| Best CNN from scratch (MSE loss, max pooling, 3×3 kernels, L2 = 0.001) | 87.19% |
| Same CNN on grayscale images | 85.43% |
| MobileNetV2 (transfer learning) | 88.74% |

Full results and discussion are in the [report](report/EEE443 FINAL PROJECT REPORT.pdf).

## Repository structure

```
notebooks/
├── 01_grid_search_bce.ipynb              # grid search, binary cross-entropy models
├── 02_grid_search_mse.ipynb              # grid search, mean squared error models
├── 03_optimization_and_transfer.ipynb    # momentum/dropout runs and MobileNetV2
├── 04_regularization_and_grayscale.ipynb # L2 = 0.001 runs and grayscale experiment
└── 05_autoencoder.ipynb                  # convolutional autoencoder
report/
└── EEE443_final_report.pdf
```

## Notes

- Built with TensorFlow / Keras and run in Google Colab. The notebooks expect the dataset on Google Drive.
- The notebooks keep their original outputs and were not re-run. Some runs from the report were not saved,
  so a few results appear only in the report.

