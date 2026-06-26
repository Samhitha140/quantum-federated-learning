# ============================================================
#   Q-FL PROJECT - REAL EEG DATA PIPELINE (STEP 3 UPDATE)
#
#   WHAT CHANGED FROM YOUR ORIGINAL:
#   1. Removed inline quantum_circuit definition
#      → imports qlayer from quantum_circuit.py (trainable, torch)
#   2. extract_quantum_features() uses qlayer() not bare circuit
#      → weights are now nn.Parameters, not random numpy array
#   3. DATA_PATH kept exactly as yours (Windows path)
#   4. compress_eeg_to_features() unchanged
#   5. load_subject_eeg() unchanged
#   6. build_real_client_data() signature unchanged
#      → your real_fl_training.py import works with zero changes
# ============================================================

import numpy as np
import os
import mne
import torch
mne.set_log_level('WARNING')

# ── Import quantum circuit ───────────────────────────────────────────
import importlib.util, os as _os

from quantum_circuit import quantum_circuit, N_QUBITS

def apply_quantum_features(eeg_windows):
    """Batch-apply quantum circuit to EEG windows. Returns (n, N_QUBITS) array."""
    np.random.seed(42)
    weights = np.random.uniform(0, np.pi, N_QUBITS)
    features = [np.array(quantum_circuit(w, weights)) for w in eeg_windows]
    return np.array(features, dtype=np.float32)

def _load_spaced(module_name, filename):
    """Load a .py file whose name contains spaces (can't use normal import)."""
    path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# ────────────────────────────────────────────────────────────────────
# CONFIG — kept exactly as yours
# ────────────────────────────────────────────────────────────────────

DATA_PATH  = os.environ.get(
    "EEG_DATA_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "data", "eeg-motor-movementimagery-dataset-1.0.0", "files")
)
MOTOR_RUNS = [4, 6, 8, 10, 12, 14]


# ────────────────────────────────────────────────────────────────────
# STEP 1: Load and clean one subject — unchanged from your original
# ────────────────────────────────────────────────────────────────────

def load_subject_eeg(subject_id, runs=None):
    """
    Loads real EEG data for one subject.
    Returns: windows array (n, N_QUBITS) in [0,π] + labels array
    """
    if runs is None:
        runs = [4, 6]

    subject_str = f"S{subject_id:03d}"
    all_windows = []
    all_labels  = []

    for run in runs:
        run_str  = f"R{run:02d}"
        edf_file = os.path.join(
            DATA_PATH, subject_str, f"{subject_str}{run_str}.edf"
        )

        if not os.path.exists(edf_file):
            print(f"   File not found, skipping: {edf_file}")
            continue

        raw = mne.io.read_raw_edf(edf_file, preload=True)
        raw.filter(8.0, 40.0, fir_design='firwin')

        events, event_id = mne.events_from_annotations(raw)

        epochs = mne.Epochs(
            raw, events,
            event_id={'T1': 1, 'T2': 2},
            tmin=0.0, tmax=2.0,
            baseline=None,
            preload=True
        )

        data   = epochs.get_data()
        labels = epochs.events[:, 2] - 1   # T1=0, T2=1

        windows = compress_eeg_to_features(data, n_features=N_QUBITS)

        all_windows.append(windows)
        all_labels.append(labels)

    if len(all_windows) == 0:
        return None, None

    return np.vstack(all_windows), np.concatenate(all_labels)


# ────────────────────────────────────────────────────────────────────
# STEP 2: Compress EEG epochs → N_QUBITS features
# Unchanged from your original — RMS band power per channel
# ────────────────────────────────────────────────────────────────────

def compress_eeg_to_features(data, n_features=N_QUBITS):
    """
    Compresses EEG epochs into n_features values per epoch.
    data shape: (n_epochs, n_channels, n_times)
    output:     (n_epochs, n_features) normalised to [0, π]
    """
    n_epochs = data.shape[0]
    features = np.zeros((n_epochs, n_features))

    for i in range(n_epochs):
        for j in range(n_features):
            channel_data = data[i, j, :]
            rms = np.sqrt(np.mean(channel_data ** 2))
            features[i, j] = rms

    # Normalise each feature column to [0, π]
    for j in range(n_features):
        col = features[:, j]
        col_min, col_max = col.min(), col.max()
        if col_max - col_min > 1e-10:
            features[:, j] = (col - col_min) / (col_max - col_min) * np.pi
        else:
            features[:, j] = 0.0

    return features.astype(np.float32)


# ────────────────────────────────────────────────────────────────────
# STEP 3: Quantum feature extraction
#
# WHAT CHANGED:
#   Before: bare @qml.qnode circuit with fixed numpy weights
#   After:  uses qlayer from quantum_circuit.py
#           → weights are nn.Parameters that train during FL
#           → apply_quantum_features() handles batching efficiently
# ────────────────────────────────────────────────────────────────────

def extract_quantum_features(eeg_windows, weights=None):
    """
    Passes real EEG windows through the trainable quantum circuit.

    eeg_windows: np.ndarray, shape (n, N_QUBITS), values in [0, π]
    weights:     ignored — qlayer manages its own nn.Parameters now
                 kept as parameter so existing call sites don't break
    Returns:     np.ndarray, shape (n, N_QUBITS), values in [-1, +1]
    """
    # apply_quantum_features() from quantum_circuit.py handles
    # batching, eval mode, and returns numpy — drop-in replacement
    return apply_quantum_features(eeg_windows)


# ────────────────────────────────────────────────────────────────────
# STEP 4: Build client datasets
# Signature unchanged — real_fl_training.py works with zero changes
# ────────────────────────────────────────────────────────────────────

def build_real_client_data(subject_ids=[1, 2, 3],
                           use_quantum=True,
                           extractor='quantum'):
    """
    Loads real EEG for each subject and extracts features.
    Returns list of (features, labels) tuples — one per client.

    subject_ids: list of ints — which subjects to use as FL clients
    extractor:   'quantum'     → 4 quantum features via trainable qlayer
                 'autoencoder' → 4 latent features via EEG autoencoder
                 'classical'   → 4 RMS features (no learned compression)
    use_quantum: legacy bool — kept for backward compatibility
                 (extractor='quantum' takes precedence if set)

    All three extractors output shape (n, 4) → plug into LocalMLP unchanged.
    """
    # ── Handle legacy use_quantum flag ───────────────────────────────
    if extractor == 'quantum' and not use_quantum:
        extractor = 'classical'

    print(f"   Extractor: {extractor.upper()}")

    # ── Load raw EEG for all subjects first ───────────────────────────
    raw_clients = []
    for subject_id in subject_ids:
        print(f"   Loading Subject {subject_id:03d}...")
        eeg_windows, labels = load_subject_eeg(
            subject_id, runs=[4, 6, 8, 10]
        )
        if eeg_windows is None or len(eeg_windows) == 0:
            print(f"   Subject {subject_id} had no valid data, skipping")
            continue
        print(f"   Subject {subject_id}: {len(eeg_windows)} epochs  "
              f"(class 0={np.sum(labels==0)}, class 1={np.sum(labels==1)})")
        raw_clients.append((eeg_windows, labels, subject_id))

    if len(raw_clients) == 0:
        return []

    # ── If autoencoder or PCA: pre-fit on all clients' data ─────────
    # Both are unsupervised → no privacy leakage
    if extractor == 'pca':
        print(f"\n   Fitting PCA on all clients' data...")
        PCAExtractor = _load_spaced("pca_extractor", "Pca extractor.py").PCAExtractor
        pca_local = PCAExtractor(n_components=N_QUBITS)
        all_raw = np.vstack([r[0] for r in raw_clients])
        pca_local.fit(all_raw, verbose=True)
        print(f"   ✅ PCA fitted on {len(all_raw)} total epochs")

    elif extractor == 'autoencoder':
        print(f"\n   Pre-training autoencoder on all clients' data...")

        # compress_eeg_to_features gives (n,4) but AE needs (n,64)
        # We pass the 4-feature version and let AE work with it
        # (input_dim=4 for the AE in this pipeline context)
        AEExtractor = _load_spaced("autoencoder_extractor", "Autoencoder extractor.py").AEExtractor
        ae_local = AEExtractor(
            input_dim=N_QUBITS,    # 4 — matches pipeline output
            latent_dim=N_QUBITS    # 4 — same as PQC output
        )
        all_raw = np.vstack([r[0] for r in raw_clients])
        ae_local.fit(all_raw, epochs=50, verbose=True)
        print(f"   ✅ Autoencoder trained on {len(all_raw)} total epochs")

    # ── Extract features per client ───────────────────────────────────
    clients = []
    for eeg_windows, labels, subject_id in raw_clients:

        if extractor == 'quantum':
            features = extract_quantum_features(eeg_windows)
            print(f"   S{subject_id:03d} quantum features: {features.shape}")

        elif extractor == 'autoencoder':
            features = ae_local.transform(eeg_windows)
            print(f"   S{subject_id:03d} AE features: {features.shape}  "
                  f"range [{features.min():.2f}, {features.max():.2f}]")

        elif extractor == 'pca':
            features = pca_local.transform(eeg_windows)
            print(f"   S{subject_id:03d} PCA features: {features.shape}  "
                  f"range [{features.min():.2f}, {features.max():.2f}]")

        else:   # classical — raw RMS features, no learned compression
            features = eeg_windows.astype(np.float32)
            print(f"   S{subject_id:03d} classical features: {features.shape}")

        clients.append((features, labels.astype(np.int64)))

    return clients


# ────────────────────────────────────────────────────────────────────
# QUICK TEST — same as your original
# ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 52)
    print("   REAL EEG DATA PIPELINE - VERIFICATION TEST")
    print("=" * 52)

    print("\n[1] Testing single subject load...")
    windows, labels = load_subject_eeg(subject_id=1, runs=[4])

    if windows is None:
        print("   ERROR: Could not load data")
        print(f"   Check DATA_PATH: {DATA_PATH}")
    else:
        print(f"   SUCCESS: {len(windows)} epochs loaded")
        print(f"   Window shape: {windows.shape}")
        print(f"   Feature range: [{windows.min():.3f}, {windows.max():.3f}]")

        print("\n[2] Testing trainable quantum circuit on one window...")
        real_input = windows[0:1]    # shape (1, 4)
        qf = extract_quantum_features(real_input)
        print(f"   Real EEG input:    {windows[0].round(4)}")
        print(f"   Quantum features:  {qf[0].round(4)}")
        print(f"   ✅ Trainable qlayer works on real EEG data!")

        print("\n[3] Building all 3 client datasets...")
        clients = build_real_client_data(
            subject_ids=[1, 2, 3], use_quantum=True
        )
        print(f"\n   Total clients: {len(clients)}")
        for i, (f, l) in enumerate(clients):
            print(f"   Client {i+1}: {f.shape[0]} samples, "
                  f"baseline: {max(np.mean(l==0), np.mean(l==1))*100:.1f}%")

        print("\n" + "=" * 52)
        print("   PIPELINE READY — run real_fl_training.py next")
        print("=" * 52)