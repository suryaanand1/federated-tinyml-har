# Attribution and data access

## Implementation

Surya Anand developed the participant-based wearable experiments in this repository. The work adapts [Vaibhav Gollapalli’s IoMT implementation](https://github.com/Vaibhav100968/Federated-TinyML-for-Lightweight-Anomaly-Detection-in-IoMT-Using-MQTT-Enabled-Edge-Deployment/tree/2553297b37d5c80a95d50c2b6d4209b1d49f1c01) with permission to adapt and publish. The upstream README references MIT, but that revision contains no license file. No blanket MIT license is asserted here.

[har/lite.py](../har/lite.py) adapts the Keras builder, conversion and warm interpreter loop from upstream iomt_pipeline.py. The original environmental classifier used two inputs, four hidden units and one binary output. This version changes the input representation and network dimensions, loads learned weights from the simulation, calibrates the integer converter and checks interpreter tensors.

The signal features, participant partitions, weighted client updates, comparison arms, selection protocol, evaluation, analysis, tests and loopback demo were developed for this project. All reported measurements come from the wearable experiments. No upstream dataset, pretrained model, figure or reported accuracy is included.

**Original publication**
Vaibhav Gollapalli, Seema G. Aarella, Saraju P. Mohanty and Elias Kougianos. [Federated TinyML for Lightweight Anomaly Detection in IoMT Using MQTT-Enabled Edge Deployment](https://doi.org/10.1109/iSES67504.2025.00086). IEEE iSES 2025, pp. 411–416.

**Federated averaging**
B. McMahan et al. [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS 2017.

## Dataset

J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra. [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository, 2013.

D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN, Bruges, 2013.

The [UCI catalog](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both the archive’s .names file and the nested README prohibit commercial use. This noncommercial research release distributes code and experimental summaries only. Obtain the archive directly from UCI and check terms for your intended use. Contact the data providers for clarification before commercial use.

The experiment computes new window statistics from the supplied inertial signals. It reports scores grouped by the original numeric participant IDs. No signal windows, labels, feature arrays, fitted scaler, checkpoints or model binaries are distributed.
