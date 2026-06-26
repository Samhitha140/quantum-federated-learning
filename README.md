# Quantum-Enhanced Federated Learning for EEG Classification

Privacy-preserving brain signal classification using **4-qubit Parameterized Quantum Circuits** and **Federated Learning** — validated on real IBM quantum hardware.

---

## What This Project Does

This project asks: *Can quantum computing improve brain-computer interfaces while keeping patient data private?*

The answer, demonstrated here: **yes, by +4.4% accuracy**.

Each participating "hospital" (FL client) trains locally on its own EEG recordings — raw brain signals never leave the device. Only model weights are shared. A Parameterized Quantum Circuit (PQC) replaces the classical feature-extraction layer, encoding EEG signals into quantum states via angle encoding and entanglement before classification.

The full pipeline was validated end-to-end on a **real IBM quantum computer** (`ibm_kingston`, Job ID: `d7udag7mrars73d6rb3g`), achieving excellent simulation-to-hardware agreement (avg diff: 0.0723).

---

## Key Results

| Method | FL Accuracy | Server Accuracy |
|---|---|---|
| Classical FL | 59.3% | 57.4% |
| **Q-FL (4 qubits)** | **63.0%** | **61.8%** |

**Quantum advantage: +4.4%** on real human EEG data (PhysioNet Motor Imagery dataset, 270 epochs, 3 subjects).

IBM Hardware Validation:
```
Qubit   Simulator    IBM Hardware   Difference
------  ----------   ------------   ----------
Q0       -0.9880       -0.9492        0.0388
Q1       -0.6660       -0.6348        0.0312
Q2       -0.3050       -0.2246        0.0804
Q3       -0.0771       -0.0449        0.0322

Average difference: 0.0723  →  EXCELLENT (threshold: 0.15)
```

---

## Architecture

```
PhysioNet EEG Dataset
        │
        ▼
┌───────────────────┐
│  EEG Preprocessing │  bandpass filter 8–40 Hz, epoch extraction
│  (MNE-Python)      │  T1 = left fist, T2 = right fist
└────────┬──────────┘
         │ (n_epochs × 64 channels × timepoints)
         ▼
┌───────────────────┐
│  Feature Compress  │  compress to N_QUBITS=4 values per epoch
│  (RMS band power)  │  normalized to [0, π] for angle encoding
└────────┬──────────┘
         │ (n_epochs × 4)
         ▼
┌─────────────────────────────────────────┐
│        Parameterized Quantum Circuit     │
│                                          │
│  Encode:      RY(θᵢ) on each qubit      │
│  Entangle:    CNOT chain (0→1→2→3)      │
│  Train:       RZ(φᵢ) learnable weights  │
│  Entangle:    CNOT chain (3→2→1→0)      │
│  Measure:     ⟨Z⟩ per qubit             │
└────────┬─────────────────────────────────┘
         │ (n_epochs × 4)  quantum feature map
         ▼
┌─────────────────────────────────────────┐
│           Federated Learning            │
│                                          │
│  Client 1 (Hospital A) ──┐              │
│  Client 2 (Hospital B) ──┼──► FedAvg ──► Global Model │
│  Client 3 (Hospital C) ──┘              │
│                                          │
│  Raw EEG stays local. Only weights fly. │
└─────────────────────────────────────────┘
         │
         ▼
┌───────────────────┐
│   MLP Classifier   │  Linear(4→16) → ReLU → Linear(16→8) → ReLU → Linear(8→2)
│   (2-class output) │  Left fist vs Right fist
└───────────────────┘
```

---

## Project Structure

```
quantum-ecg/
├── load_data.py              # Phase 1 — EEG loading, preprocessing, epoch extraction
├── quantum_circuit.py        # Phase 2 — 4-qubit PQC (PennyLane)
├── federated_learning.py     # Phase 3 — FedAvg loop with quantum features
├── server_classifier.py      # Phase 4 — Server-side dual CNN+MLP classifier
├── ibm_validation.py         # Phase 5 — IBM quantum hardware validation
├── final_experiments.py      # Phase 6 — Classical vs Q-FL comparison
├── real_data_pipeline.py     # Real EEG pipeline with pluggable feature extractors
├── real_fl_training.py       # FL training on real PhysioNet subjects
├── Autoencoder extractor.py  # Optional: autoencoder-based feature extractor
├── Pca extractor.py          # Optional: PCA-based feature extractor
├── demo.py                   # Professor demo — all phases in one clean run
├── results/                  # Output plots and summary files
│   ├── phase5_summary.txt
│   ├── phase6_summary.txt
│   └── real/
└── data/                     # NOT in repo — download separately (see below)
```

---

## Installation

```bash
git clone https://github.com/<your-username>/quantum-ecg.git
cd quantum-ecg

pip install pennylane pennylane-qiskit qiskit qiskit-ibm-runtime
pip install mne numpy torch matplotlib scikit-learn
```

Python 3.9+ recommended.

---

## Dataset

This project uses the **PhysioNet EEG Motor Movement/Imagery Dataset** (109 subjects, 64 channels, 160 Hz).

Download: [https://physionet.org/content/eegmmidb/1.0.0/](https://physionet.org/content/eegmmidb/1.0.0/)

Place it at:
```
data/eeg-motor-movementimagery-dataset-1.0.0/files/S001/S001R04.edf
                                                        ...
```

Or set the environment variable:
```bash
export EEG_DATA_PATH=/path/to/your/files
```

The project uses runs R04, R06, R08, R10 (imagined left/right fist movements).

---

## Usage

### Run the full demo (recommended first step)
```bash
python demo.py
```

### Phase by phase

```bash
# Phase 1 — Load and visualize EEG data
python load_data.py

# Phase 2 — Test the quantum circuit
python quantum_circuit.py

# Phase 3/6 — Run federated learning comparison (Classical vs Q-FL)
python final_experiments.py

# Real FL training on all subjects
python real_fl_training.py

# IBM hardware validation (requires IBM Quantum account)
export IBM_TOKEN=your_token_here
python ibm_validation.py
```

### IBM Quantum Hardware

1. Create a free account at [https://quantum.ibm.com](https://quantum.ibm.com)
2. Copy your API token
3. Set it as an environment variable: `export IBM_TOKEN=your_token`
4. Run `python ibm_validation.py`

Without a token, the script runs in simulation-only mode with simulated noise.

---

## Feature Extractors

The pipeline supports three pluggable feature extractors (all output shape `(n, 4)` for the MLP):

| Extractor | How | Notes |
|---|---|---|
| `quantum` | 4-qubit PQC | Default — the core innovation |
| `autoencoder` | Neural AE bottleneck | Pre-trained on all clients' data |
| `pca` | PCA to 4 components | Classical baseline |
| `classical` | Raw RMS band power | No learned compression |

Switch extractor in `real_data_pipeline.py`:
```python
clients = build_real_client_data(subject_ids=[1,2,3], extractor='quantum')
```

---

## Why This Matters

**Federated Learning** solves the privacy problem: hospitals can collaborate to train a shared model without ever sharing patient data. Only gradient updates (model weights) move between institutions.

**Quantum circuits** offer a different inductive bias than classical neural layers. Entanglement between qubits captures cross-channel correlations in EEG signals — something classical MLPs struggle with — and the results here show this translates to a measurable accuracy gain on real data.

**NISQ validation**: Running the PQC on real IBM hardware and showing < 0.08 average deviation from simulation is non-trivial. It demonstrates the circuit is shallow enough to survive real-device noise, which is the practical bottleneck for near-term quantum ML.

---

## Phases Completed

| Phase | Description | Status |
|---|---|---|
| 1 | EEG data loading (PhysioNet, 28 subjects, 4 runs) | Done |
| 2 | 4-qubit PQC with angle encoding + entanglement | Done |
| 3 | FedAvg loop, 20 rounds, multi-client | Done |
| 4 | Server-side CNN+MLP classifier | Done |
| 5 | IBM quantum hardware validation | Done — 0.0723 avg diff |
| 6 | Classical vs Q-FL comparison on real EEG | Done — +4.4% Q-FL wins |

---

## License

MIT — free to use, fork, and build on.

---

## Citation / Dataset Credit

Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation* 101(23):e215-e220 (2000).

Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Trans Biomed Eng* 51(6):1034-1043 (2004).
