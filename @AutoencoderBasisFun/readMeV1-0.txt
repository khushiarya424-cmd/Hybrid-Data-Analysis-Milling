"AutoencoderDeep" is an abstract class which provides the framework forimplementing various types of autoencoders 
for mulit-channel time series data with varying length with resampling of samples only in the mini-batches and
not the whole data set to one lenght.

The hyperparamteres are stored in a hyperparameter struct and can be changed to change the architecture and learning
settings of the machine learning object. 
The following layers which can be combined and stacked to form the neural networks which form the encoder and decoder
are available:
- LSTM (Long-short term memory layers)
- Bi-LSTM (Bi-directional long-short term memory layers)
- FC with ReLU (Fully connected layers followed by a rectified linear unit)

There are two types of autoencoders available:
- AE - autoencoders which use the minimization of the reconstruction error as their cost function
- VAE - variationa autoencoders which use the minimization of the evidence lower bound (ELBO)
as their cost function.

The class AutoencoderDeep contains the following functions:



This code can also be considered as supplemental Material to the Paper:
"Hybrid Machine Learning for Anomaly Detection in Industrial {Time-Series}
Measurement Data" 

by: Anika Terbuch, Paul O'Leary and Peter Auer

Mai 2022

This paper presents a parallel hybrid machine learning system for the
identification of anomalies in large sets of multivariate time-series
(MVTS) measurement data. The goal is to achieve a more reliable detection
of anomalies in safety relevant applications. Key performance indicators
(KPI) are used as a measure for predicted possible sources of error.
Whereas, a long short term memory variational autoencoder (LSTM-VAE) is
used to implement a data-driven model for the system behavior. Combined in
a parallel hybrid manner they provide a more reliable anomaly detection.
The proposed structure is validated with a case study relating to a ground
improvement process for building foundations. The data consists of large
sets of real-time multi-variate time-series sensor data, emanating from the
instrumented drilling rig. The performance of the LSTM-VAE is optimized
using a genetic algorithm to select the optimal values for the
hyperparameters. The implemented framework will also support future
research into hybrid learning systems applied to real-time machine data
analysis.

cite as:
@INPROCEEDINGS{Terbuch2022,
AUTHOR="Anika Terbuch and Paul O'Leary and Peter Auer",
TITLE="Hybrid Machine Learning for Anomaly Detection in Industrial {Time-Series}
Measurement Data",
BOOKTITLE="2022 IEEE International Instrumentation and Measurement Technology
Conference (I2MTC) (I2MTC 2022)",
ADDRESS="Ottawa, Canada",
DAYS=16,
MONTH=may,
YEAR=2022,
}
