# Federated TinyML for Wearable Activity Recognition

How well does a compact activity classifier generalize to unseen people when each participant trains locally?

**FedAvg reached 85.61% accuracy on nine unseen participants**, 13.82 percentage points above local-only training and 1.41 points below centralized training. Converting the federated classifier to INT8 reduced its file size by **41.8%** with a **0.08-point** mean accuracy loss.

[Protocol](docs/protocol.md) · [Architecture](docs/architecture.md) · [Experimental records](results/) · [Attribution and data access](docs/provenance.md)

## Cross-participant results

The experiment uses waist-mounted smartphone accelerometer and gyroscope signals from [UCI HAR](https://doi.org/10.24432/C54S4K). The official training set supplied 17 simulated clients and four development participants. The official test set supplied 2,947 windows from nine other people.

| Method | Accuracy (%) | Macro-F1 |
|---|---:|---:|
| Centralized | 87.03 ± 1.02 | 0.8678 ± 0.0106 |
| Local only | 71.80 ± 0.48 | 0.7012 ± 0.0070 |
| FedAvg | 85.61 ± 0.94 | 0.8538 ± 0.0101 |
| FedAvg · float32 TFLite | 85.61 ± 0.94 | 0.8538 ± 0.0101 |
| FedAvg · INT8 TFLite | 85.53 ± 0.75 | 0.8530 ± 0.0081 |

Values are means ± sample SD across three training repetitions on the same split. Macro-F1 was the primary endpoint. Each repetition pools test windows. Local-only averages the scores of 17 separate single-person models evaluated on the same targets, without ensembling or target adaptation.

![Development macro-F1 and test macro-F1 for each unseen participant](results/performance.png)

Bands show the range across seeds. Squares denote centralized training, circles FedAvg and triangles local-only. FedAvg led on development at round 40 but trailed centralized training on test. [Individual FedAvg accuracy](results/summary.csv) ranged from **56.01% to 97.55%**.

A post-hoc [paired participant bootstrap](results/accuracy_intervals.csv) gave a 95% interval of **77.26–91.60%** for FedAvg accuracy. Its advantage over local-only was 11.43 to 15.84 points by the same interval method. The contrast with centralized training spanned −5.11 to +2.61 points. Nine people provide limited precision and these intervals cannot establish equivalence.

![Recorded versus predicted activities, row percentages for FedAvg](results/confusion.png)

Averaged across repetitions, the model classified 17.5% of sitting windows as standing and 16.2% of standing windows as sitting. Descending stairs had the lowest recall at 78.5%.

## Experiment design

- **Signal processing.** Each 2.56-second window yields 40 time-domain features. All arms share normalization fitted on the 5,962 training windows. No participant crosses partitions.
- **Comparison.** The same 1,510-parameter network, initialization per seed and example exposure are used across methods. Each round starts every federated client from the global model, runs one local pass and averages parameters by client window count.
- **Selection.** A shared [development sweep](results/development.csv) selected 40 rounds and a learning rate of 0.1. The [configuration and checkpoint hashes](results/lock.json) were frozen before test scoring. Shared settings may favor some methods. The arms differ in sequential optimizer steps and data available to each model.

## Deployment measurements

The float32 classifier occupied 7,692–7,696 bytes. Every INT8 export occupied 4,480 bytes. Calibration used 544 training windows. Interpreter checks verified INT8 input, output, weights and activations with INT32 biases. File sizes exclude the scaler, signal processing and runtime memory.

Across the [initial run](results/deployment.json) and [repeat](results/deployment-repeat.json), warm batch-one median latency ranged from 0.792–1.833 µs for float and 0.750–1.792 µs for INT8 on an arm64 Mac. Timing covers set, invoke and get only. Run variability makes speedup uncertain.

Training ran in one CPU process. Full-model transfers would total **8,214,400 bytes** per 40-round run before transport overhead. A separate MQTT loopback check delivered one INT8 file and verified its checksum. The study did not test microcontrollers, secure aggregation, privacy guarantees or clinical outcomes. Controlled activities on one sensor placement limit generalization.

## Reproduce

Python 3.12, tested on arm64 macOS. Tests use synthetic signals, synthetic model exports and published score tables. They require no UCI download.

~~~sh
git clone https://github.com/suryaanand1/federated-tinyml-har.git
cd federated-tinyml-har
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
~~~

For the full experiment, review [UCI access terms](docs/provenance.md) first. The following commands fetch the archive directly from UCI. The loader verifies its SHA-256. Use a fresh output directory for each run.

~~~sh
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip' -o data/uci.zip
export VECLIB_MAXIMUM_THREADS=1
python -m har.train runs/replay
python -m har.evaluate runs/replay
python -m har.report runs/replay
python -m har.errors runs/replay
python -m har.uncertainty runs/replay
~~~

Compare runs/replay/summary.csv with the [reference summary](results/summary.csv). Exact hashes can vary across platforms. To regenerate the participant intervals alone, run `python -m har.uncertainty results`. See [architecture and verification notes](docs/architecture.md) for timing, the optional MQTT check and experiment provenance.

## Credit

Adapted with permission from [Vaibhav Gollapalli’s IoMT implementation](https://github.com/Vaibhav100968/Federated-TinyML-for-Lightweight-Anomaly-Detection-in-IoMT-Using-MQTT-Enabled-Edge-Deployment) associated with the [IEEE iSES 2025 paper](https://doi.org/10.1109/iSES67504.2025.00086) by Gollapalli, Aarella, Mohanty and Kougianos. The participant-based training pipeline and wearable experiments are new. [Full citations and scope of reuse](docs/provenance.md).
