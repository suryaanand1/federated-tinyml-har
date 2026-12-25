# Federated TinyML for Wearable Activity Recognition

This project trains a six-activity classifier across 17 simulated smartphone clients and exports a 4,480-byte INT8 model.

## Overview

A model trained on one person’s walking patterns can struggle with someone else’s. Can a shared model generalize better when each participant trains on their own accelerometer and gyroscope data?

Each client trains a local copy of the same network. A central process combines the updated weights using federated averaging (FedAvg). The entire simulation runs on one CPU.

## Key results

**FedAvg reached 85.61% accuracy on nine unseen participants**, 13.82 percentage points above local-only training and 1.41 points below centralized training. INT8 quantization cut the model file size by **41.8%** with a 0.08-point drop in accuracy.

| Model | Accuracy | Macro-F1 | TFLite size |
|---|---:|---:|---:|
| Local only | 71.80% | 0.7012 | — |
| Centralized | 87.03% | 0.8678 | — |
| FedAvg · float32 | 85.61% | 0.8538 | 7,692–7,696 bytes |
| FedAvg · INT8 | 85.53% | 0.8530 | 4,480 bytes |

Scores average three training repetitions on the same [UCI HAR](https://doi.org/10.24432/C54S4K) split. Local-only averages the scores of 17 separately trained models on the same test participants. Macro-F1 was the primary metric.

![Development macro-F1 by round and test macro-F1 by participant](results/performance.png)

FedAvg led on development data but trailed centralized training on the test set. Individual FedAvg accuracy ranged from **56.01% to 97.55%**. The [participant intervals](results/accuracy_intervals.csv) leave the gap with centralized training uncertain.

## How it works

```mermaid
flowchart LR
    A[17 training participants] --> B[One local pass per client]
    B --> C[Weighted FedAvg]
    C -->|Next round| B
    C -->|Round 40| D[Global classifier]
    D --> E[Float32 TFLite]
    D --> F[INT8 TFLite]
```

- **Extract features.** Each 2.56-second window becomes 40 features, including acceleration magnitude and changes in angular velocity. Only training participants contribute to normalization.
- **Combine updates.** Each client starts from the global weights and trains a 32-unit ReLU layer and a six-way softmax output. A client with twice as many windows gets twice the weight in the average.
- **Select and export.** Four separate development participants guided checkpoint selection. The converter calibrated the 1,510-parameter network on 544 training windows. Interpreter checks verified INT8 inputs, outputs, weights and activations with INT32 biases.

A separate MQTT loopback demo transferred the INT8 model and checked its SHA-256. Training used no network. Host benchmarks do not establish microcontroller performance, clinical validity or privacy guarantees.

## Quick start

Inspect the recorded export sizes and tensor types using only Python’s standard library. No training or dataset download is needed.

```bash
git clone https://github.com/suryaanand1/federated-tinyml-har.git
cd federated-tinyml-har
python3 - <<'PY'
import json
from pathlib import Path

exports = json.loads(Path("results/deployment.json").read_text())["exports"]
for name, model in exports.items():
    print(name, model["bytes"], "bytes", sorted(set(model["tensors"])))
PY
```

The first two lines show the exports for seed 17.

```text
17-fp32.tflite 7696 bytes ['float32']
17-int8.tflite 4480 bytes ['int32', 'int8']
```

## Repository structure

```text
har/
  data.py                    Signal features and participant splits
  model.py, train.py         Network, SGD and weighted FedAvg
  lite.py, evaluate.py       TFLite conversion and held-out scoring
  report.py, errors.py       Learning curves and confusion matrix
  uncertainty.py             Paired participant bootstrap
mqtt_demo.py                 Local model transfer
results/                     Recorded scores, figures and export metadata
tests/                       Synthetic models and consistency checks
```

## Documentation

- [Setup and full reproduction](docs/architecture.md#reproduce-the-experiment) · [MQTT demo](docs/architecture.md#optional-loopback-check)
- [Experiment protocol](docs/protocol.md) · [Frozen configuration](results/lock.json) · [Per-participant scores](results/summary.csv)
- [Confusion matrix, timing and limitations](docs/architecture.md#interpreting-the-results)

Built with Python, NumPy and TensorFlow Lite. Adapted with permission from [Vaibhav Gollapalli’s IoMT implementation](https://github.com/Vaibhav100968/Federated-TinyML-for-Lightweight-Anomaly-Detection-in-IoMT-Using-MQTT-Enabled-Edge-Deployment), associated with the [IEEE iSES 2025 paper](https://doi.org/10.1109/iSES67504.2025.00086) by Gollapalli, Aarella, Mohanty and Kougianos. The wearable experiments are new. [Full citations and dataset terms](docs/provenance.md).
