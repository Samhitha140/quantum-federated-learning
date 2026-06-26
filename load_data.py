import sys
sys.stdout.reconfigure(encoding='utf-8')

import mne
import numpy as np
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────────────────────────────
#  Q-FL PROJECT — PHASE 1 (EXTENDED): MULTI-SUBJECT EEG DATA LOADING
#
#  WHAT CHANGED FROM YOUR ORIGINAL:
#  1. load_subject()  → now loads 4 runs (R04,R06,R08,R10) not just R04
#  2. extract_epochs()→ NEW: extracts labelled T1/T2 epochs (left/right fist)
#  3. load_all_subjects() → NEW: loops S001–S028, returns per-subject data
#  4. get_client_split()  → NEW: splits into 20 train clients + 8 test subjects
#  5. make_windows()  → kept exactly as yours (still works for visualisation)
#  6. visualize()     → kept exactly as yours (unchanged)
# ─────────────────────────────────────────────────────────────────────

# ── CONFIG ────────────────────────────────────────────────────────────
DATA_PATH     = r"data/eeg-motor-movementimagery-dataset-1.0.0/files"
RUNS          = [4, 6, 8, 10]      # imagined movement runs
N_SUBJECTS    = 28                 # S001–S028 (expand to 109 later)
N_CLIENTS     = 20                 # first 20 subjects = FL clients
EPOCH_TMIN    = 0.0                # epoch start after event (seconds)
EPOCH_TMAX    = 2.0                # epoch end after event (seconds)
BANDPASS_LOW  = 8.0                # Hz
BANDPASS_HIGH = 40.0               # Hz
N_QUBITS      = 4                  # must match quantum_circuit.py

# ─────────────────────────────────────────────────────────────────────
# STEP 1: Load one subject — multiple runs
# WHY: R04,R06,R08,R10 all contain imagined left/right fist events.
#      Your original code only loaded R04 → ~30 epochs per subject.
#      Loading all 4 runs gives ~90 epochs per subject.
# ─────────────────────────────────────────────────────────────────────

def load_subject(subject_id, data_path=DATA_PATH):
    """
    Load and concatenate all 4 motor imagery runs for one subject.
    Returns: mne.Raw object (concatenated), or None if files missing.
    """
    subject_folder = f"S{subject_id:03d}"
    raws = []

    for run in RUNS:
        file_name = f"S{subject_id:03d}R{run:02d}.edf"
        file_path = os.path.join(data_path, subject_folder, file_name)

        if not os.path.exists(file_path):
            print(f"  ⚠️  Missing: {file_path} — skipping run {run}")
            continue

        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        raws.append(raw)

    if len(raws) == 0:
        print(f"  ❌ No files found for Subject {subject_id:03d}")
        return None

    # Concatenate all runs into one continuous recording
    raw_concat = mne.concatenate_raws(raws)
    print(f"  ✅ Subject {subject_id:03d}: loaded {len(raws)} runs "
          f"({raw_concat.times[-1]:.0f}s total)")
    return raw_concat


# ─────────────────────────────────────────────────────────────────────
# STEP 2: Clean the signal (same as your original)
# ─────────────────────────────────────────────────────────────────────

def preprocess(raw):
    raw.filter(BANDPASS_LOW, BANDPASS_HIGH,
               fir_design='firwin', verbose=False)
    return raw


# ─────────────────────────────────────────────────────────────────────
# STEP 3: Extract labelled epochs — T1 = left fist, T2 = right fist
# WHY: Your original make_windows() had no labels.
#      This function finds the event markers (T1/T2) in the EEG,
#      cuts a 2-second window around each one, and attaches the label.
#      Output plugs directly into your FL training loop.
# ─────────────────────────────────────────────────────────────────────

def extract_epochs(raw):
    """
    Extract labelled 2-second epochs around T1/T2 motor imagery events.

    Returns:
        features : np.ndarray, shape (n_epochs, N_QUBITS)  — normalised to [0, π]
        labels   : np.ndarray, shape (n_epochs,)            — 0=left, 1=right
    """
    # Find events in the EEG recording
    events, event_id = mne.events_from_annotations(raw, verbose=False)

    # Map annotation strings to integer codes
    # PhysioNet uses 'T1' = left fist, 'T2' = right fist
    target_events = {}
    for name, code in event_id.items():
        if 'T1' in name:
            target_events[name] = code
        elif 'T2' in name:
            target_events[name] = code

    if len(target_events) == 0:
        print("  ⚠️  No T1/T2 events found — check annotation names")
        return None, None

    # Cut epochs around each event
    epochs = mne.Epochs(
        raw,
        events,
        event_id=target_events,
        tmin=EPOCH_TMIN,
        tmax=EPOCH_TMAX,
        baseline=None,
        preload=True,
        verbose=False
    )

    # Get data array: shape (n_epochs, n_channels, n_times)
    data   = epochs.get_data()
    labels_raw = epochs.events[:, 2]   # event codes

    # Build label array: T1 → 0 (left), T2 → 1 (right)
    t1_codes = [v for k, v in target_events.items() if 'T1' in k]
    labels   = np.array([0 if c in t1_codes else 1 for c in labels_raw],
                        dtype=np.int64)

    # ── Feature extraction: compress 64ch × timepoints → N_QUBITS values ──
    # We take the mean absolute amplitude across time for the top N_QUBITS
    # channels (ranked by variance). This gives a fixed-size input for PQC.
    # Later: swap this with your autoencoder or CNN extractor (Phase B).
    channel_vars = data.var(axis=(0, 2))              # variance per channel
    top_ch = np.argsort(channel_vars)[-N_QUBITS:]     # top 4 channels

    raw_features = data[:, top_ch, :].mean(axis=2)    # (n_epochs, N_QUBITS)

    # Normalise to [0, π] — same normalisation your original code used
    f_min = raw_features.min(axis=1, keepdims=True)
    f_max = raw_features.max(axis=1, keepdims=True)
    denom = np.where((f_max - f_min) == 0, 1, f_max - f_min)
    features = (raw_features - f_min) / denom * np.pi

    features = features.astype(np.float32)

    print(f"     → {len(features)} epochs  "
          f"(class 0={np.sum(labels==0)}, class 1={np.sum(labels==1)})")

    return features, labels


# ─────────────────────────────────────────────────────────────────────
# STEP 4: Load ALL subjects — the main function your FL loop calls
# WHY: Replaces the 3-subject loop. Returns a list of (features, labels)
#      tuples — one per subject — in the same format as before.
# ─────────────────────────────────────────────────────────────────────

def load_all_subjects(n_subjects=N_SUBJECTS, data_path=DATA_PATH):
    """
    Load EEG data for subjects S001 to S{n_subjects}.

    Returns:
        all_data : list of (features, labels) tuples — one per subject
                   features shape: (n_epochs, N_QUBITS)
                   labels   shape: (n_epochs,)
        subject_ids : list of subject IDs that loaded successfully
    """
    print("=" * 55)
    print(f"  Loading {n_subjects} subjects — "
          f"runs {RUNS}")
    print("=" * 55)

    all_data    = []
    subject_ids = []

    for sid in range(1, n_subjects + 1):
        print(f"\n[Subject {sid:02d}/{n_subjects}]")

        raw = load_subject(sid, data_path)
        if raw is None:
            continue

        raw = preprocess(raw)
        features, labels = extract_epochs(raw)

        if features is None or len(features) == 0:
            print(f"  ⚠️  Skipping Subject {sid:03d} — no usable epochs")
            continue

        all_data.append((features, labels))
        subject_ids.append(sid)

    print(f"\n{'='*55}")
    print(f"  ✅ Loaded {len(all_data)} subjects successfully")
    total_epochs = sum(len(f) for f, _ in all_data)
    print(f"  Total epochs: {total_epochs}")
    print(f"  Avg per subject: {total_epochs // max(len(all_data), 1)}")
    print(f"{'='*55}\n")

    return all_data, subject_ids


# ─────────────────────────────────────────────────────────────────────
# STEP 5: Split into FL clients (train) + held-out test subjects
# WHY: Leave-subject-out is the gold standard for EEG evaluation.
#      Prevents data leakage between hospital clients and test set.
# ─────────────────────────────────────────────────────────────────────

def get_client_split(all_data, subject_ids, n_clients=N_CLIENTS):
    """
    Split loaded subjects into:
      - client_data  : first n_clients subjects → FL training clients
      - test_data    : remaining subjects        → held-out test set

    Returns:
        client_data  : list of (features, labels) — one per FL client
        test_data    : list of (features, labels) — held-out subjects
        client_ids   : subject IDs assigned to clients
        test_ids     : subject IDs in test set
    """
    n_available = len(all_data)
    n_clients   = min(n_clients, n_available)

    client_data = all_data[:n_clients]
    test_data   = all_data[n_clients:]
    client_ids  = subject_ids[:n_clients]
    test_ids    = subject_ids[n_clients:]

    print(f"  FL clients  : {n_clients} subjects → {client_ids}")
    print(f"  Test set    : {len(test_data)} subjects → {test_ids}")

    return client_data, test_data, client_ids, test_ids


# ─────────────────────────────────────────────────────────────────────
# STEP 6: Make pooled test set (combines all held-out subjects)
# WHY: Evaluation is done on subjects the model has never seen
# ─────────────────────────────────────────────────────────────────────

def make_test_set(test_data):
    """Concatenate all held-out subjects into one test array."""
    if len(test_data) == 0:
        return None, None
    X_test = np.concatenate([f for f, _ in test_data], axis=0)
    y_test = np.concatenate([l for _, l in test_data], axis=0)
    return X_test, y_test


# ─────────────────────────────────────────────────────────────────────
# STEP 7: make_windows() — kept exactly from your original
# (still useful for visualisation / Phase 2 quantum circuit testing)
# ─────────────────────────────────────────────────────────────────────

def make_windows(raw, window_size=160, step=80):
    data, times = raw[:]
    n_channels, n_times = data.shape

    windows = []
    start = 0
    while start + window_size <= n_times:
        window = data[:, start:start + window_size]
        windows.append(window)
        start += step

    windows = np.array(windows)
    print(f"✅ Chopped into {len(windows)} windows")
    print(f"   Each window shape: {windows[0].shape}")
    return windows


# ─────────────────────────────────────────────────────────────────────
# STEP 8: visualize() — kept exactly from your original
# ─────────────────────────────────────────────────────────────────────

def visualize(raw, subject_id):
    data, times = raw[:3, :1600]

    plt.figure(figsize=(14, 6))
    channel_names = raw.ch_names[:3]

    for i in range(3):
        plt.subplot(3, 1, i + 1)
        plt.plot(times, data[i] * 1e6, color='steelblue', linewidth=0.8)
        plt.ylabel(f'{channel_names[i]}\n(µV)', fontsize=9)
        plt.grid(True, alpha=0.3)
        if i == 0:
            plt.title(f'Real Human Brain Signals — Subject {subject_id}',
                      fontsize=12)
        if i == 2:
            plt.xlabel('Time (seconds)')

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f'results/eeg_subject_{subject_id}.png', dpi=150)
    plt.show()
    print(f"✅ Graph saved to results/eeg_subject_{subject_id}.png")


# ─────────────────────────────────────────────────────────────────────
# MAIN — test this file on its own before plugging into FL
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  Q-FL PROJECT — PHASE 1 (EXTENDED): DATA LOADING")
    print("=" * 55)

    # ── Quick single-subject test (same as your original) ──
    print("\n[Quick test: Single subject visualisation]")
    raw = load_subject(subject_id=1)
    if raw is not None:
        raw = preprocess(raw)
        visualize(raw, subject_id=1)

    # ── Full multi-subject load ──
    print("\n[Full load: all subjects for FL]")
    all_data, subject_ids = load_all_subjects(n_subjects=N_SUBJECTS)

    if len(all_data) == 0:
        print("\n⚠️  No data loaded. Check DATA_PATH at top of file.")
        print(f"   Current path: {DATA_PATH}")
    else:
        # Split into clients and test set
        client_data, test_data, client_ids, test_ids = get_client_split(
            all_data, subject_ids
        )

        # Show summary
        print("\n── Summary ──────────────────────────────────────")
        for i, (feats, labs) in enumerate(client_data):
            print(f"  Client {i+1:02d} (S{client_ids[i]:03d}): "
                  f"{len(feats)} epochs, "
                  f"class balance: {np.mean(labs):.2f}")

        X_test, y_test = make_test_set(test_data)
        if X_test is not None:
            print(f"\n  Test set: {len(X_test)} epochs from "
                  f"{len(test_data)} subjects")

        print("\n✅ PHASE 1 COMPLETE — data ready for FL loop")
        print(f"   Pass 'client_data' to real_fl_training.py")