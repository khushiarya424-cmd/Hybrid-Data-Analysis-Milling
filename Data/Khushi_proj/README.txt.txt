TOOL WEAR DETECTION USING PCA AND AUTOENCODER

Author: Khushi Arya

## Project Overview

This project investigates tool wear detection using vibration signals obtained from a milling process. The objective is to distinguish healthy and worn tool conditions by analyzing signal reconstruction performance using Principal Component Analysis (PCA) and an Autoencoder-based model.

## Dataset

File Used:

* Tool3DataOrdered.mat

Signal Length:

* 180 samples per signal

Total Signals:

* 64 healthy signals used for model development
* Additional signals used for testing and evaluation

## Methodology

1. Data Preprocessing

   * Healthy signals (Part 1 and Part 2) were selected.
   * Signals were converted into cell arrays for training.

2. PCA Basis Construction

   * PCA was performed on healthy signals.
   * The first six principal components were selected.
   * PCA basis matrix size: 180 x 6.

3. Autoencoder Training

   * Training/Test split: 80% / 20%.
   * Latent dimension: 2.
   * Number of epochs: 20.
   * Encoder neurons: 50.

4. Signal Reconstruction

   * PCA reconstruction was performed using the selected basis functions.
   * Autoencoder reconstruction was performed using the trained model.
   * Reconstruction quality was evaluated using relative reconstruction error.

## Results

PCA Reconstruction Error:

* Relative Error ≈ 0.2246

Autoencoder Reconstruction Error:

* Relative Error ≈ 0.2870

Both approaches successfully reconstructed the original vibration signals while preserving the main signal characteristics.

## Tool Wear Detection

Reconstruction errors were computed for healthy and worn tool conditions. Higher reconstruction errors indicate a larger deviation from healthy operating behavior and can therefore be used as an indicator of tool wear.

## Conclusion

The project demonstrates the feasibility of using PCA and Autoencoders for tool condition monitoring. PCA provided slightly better reconstruction performance on the evaluated dataset, while the Autoencoder offered a compact latent representation that can be further explored for anomaly detection and predictive maintenance applications.
