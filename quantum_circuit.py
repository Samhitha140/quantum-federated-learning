import sys
sys.stdout.reconfigure(encoding='utf-8')

import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────
# WHAT IS THIS FILE?
# This builds the "quantum brain" of each hospital client
# Instead of a normal neural network layer, we use a
# Parameterized Quantum Circuit (PQC) to extract features
# from EEG windows
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# STEP 1: Create the quantum device
# WHY: PennyLane needs to know HOW MANY qubits to simulate
#      We use 4 qubits (small enough for IBM free tier later)
#      Think of qubits like neurons but quantum
# ─────────────────────────────────────────

N_QUBITS = 4
dev = qml.device("default.qubit", wires=N_QUBITS)
# "default.qubit" = simulate quantum computer on your laptop
# Later we swap this to real IBM hardware!


# ─────────────────────────────────────────
# STEP 2: Prepare EEG window for quantum input
# WHY: Quantum circuits need exactly N_QUBITS numbers as input
#      Our window is (64 channels x 160 timepoints) = too big
#      So we compress it down to just 4 numbers
# ─────────────────────────────────────────

def prepare_input(window):
    """
    Compress one EEG window (64x160) into 4 numbers
    that a 4-qubit circuit can process

    window shape: (64, 160)
    output shape: (4,)
    """
    # Step A: Average across time for each channel
    # (64 channels x 160 timepoints) → (64,) one number per channel
    channel_means = np.mean(window, axis=1)

    # Step B: Split 64 channels into 4 groups of 16
    # Average each group → 4 numbers
    # WHY: Like summarizing 64 sensors into 4 zone readings
    groups = np.array_split(channel_means, N_QUBITS)
    features = np.array([np.mean(g) for g in groups])

    # Step C: Normalize to range [0, π]
    # WHY: Quantum rotation angles must be between 0 and π
    #      Just like how you normalize images to [0,1]
    min_val = features.min()
    max_val = features.max()

    if max_val - min_val < 1e-10:
        return np.zeros(N_QUBITS)  # avoid division by zero

    features = (features - min_val) / (max_val - min_val) * np.pi
    return features


# ─────────────────────────────────────────
# STEP 3: Build the Quantum Circuit
# WHY: This IS the core innovation of your project!
#      Instead of a classical layer, quantum gates extract
#      features that classical networks might miss
#
# STRUCTURE:
#   Layer 1 - Encoding: rotate each qubit based on EEG value
#   Layer 2 - Entanglement: connect qubits with CNOT gates
#   Layer 3 - Trainable: learnable rotation angles (like weights)
#   Layer 4 - Measurement: read out quantum state as numbers
# ─────────────────────────────────────────

@qml.qnode(dev)
def quantum_circuit(inputs, weights):
    """
    inputs:  4 EEG features (rotation angles) shape (4,)
    weights: trainable parameters              shape (4,)
    returns: 4 expectation values (quantum features)
    """

    # ── ENCODING LAYER ──────────────────────
    # WHY: We "write" EEG data into the quantum system
    #      RY gate rotates qubit by the angle = EEG value
    #      This is called "angle encoding"
    for i in range(N_QUBITS):
        qml.RY(inputs[i], wires=i)

    # ── ENTANGLEMENT LAYER ───────────────────
    # WHY: This is the QUANTUM MAGIC!
    #      CNOT gates create "entanglement" between qubits
    #      Entangled qubits share information instantly
    #      This lets the circuit capture relationships
    #      between different brain regions
    #      (something classical networks struggle with)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])

    # ── TRAINABLE LAYER ──────────────────────
    # WHY: These are like "weights" in a neural network
    #      They get updated during training via gradient descent
    #      RZ rotates qubit around Z axis by learned angle
    for i in range(N_QUBITS):
        qml.RZ(weights[i], wires=i)

    # ── SECOND ENTANGLEMENT ──────────────────
    # WHY: Deeper circuits = richer feature extraction
    #      Like having 2 hidden layers instead of 1
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i + 1, i])

    # ── MEASUREMENT LAYER ────────────────────
    # WHY: We must "read" the quantum state to get numbers back
    #      PauliZ measurement gives value between -1 and +1
    #      This becomes your "quantum feature map"
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


# ─────────────────────────────────────────
# STEP 4: Process multiple windows
# WHY: We have 249 windows per subject
#      Each window goes through the quantum circuit
#      Output = 249 quantum feature vectors
#      These get passed to the classical FL server
# ─────────────────────────────────────────

def extract_quantum_features(windows, weights=None):
    """
    Run all EEG windows through the quantum circuit

    windows: shape (249, 64, 160)
    returns: shape (249, 4)  ← quantum feature maps
    """
    if weights is None:
        # Random initial weights (like random weight init in neural nets)
        weights = np.random.uniform(0, np.pi, N_QUBITS)

    quantum_features = []

    print(f"\n🔬 Running {len(windows)} windows through quantum circuit...")
    print(f"   Each window: (64×160) → compressed to 4 → quantum → 4 features")

    for idx, window in enumerate(windows):
        # Compress window to 4 numbers
        inputs = prepare_input(window)

        # Run through quantum circuit
        features = quantum_circuit(inputs, weights)

        # Convert to numpy array
        quantum_features.append(np.array(features))

        # Progress update every 50 windows
        if (idx + 1) % 50 == 0:
            print(f"   ✅ Processed {idx + 1}/{len(windows)} windows")

    quantum_features = np.array(quantum_features)
    print(f"\n✅ Quantum feature extraction complete!")
    print(f"   Input shape:  {windows.shape}  (windows × channels × timepoints)")
    print(f"   Output shape: {quantum_features.shape}  (windows × quantum features)")
    return quantum_features


# ─────────────────────────────────────────
# STEP 5: Visualize quantum features
# WHY: Always visualize to confirm circuit is working
#      Different windows should give different feature values
#      If all outputs are same → something is wrong
# ─────────────────────────────────────────

def visualize_quantum_features(quantum_features, subject_id=1):
    plt.figure(figsize=(12, 5))

    # Plot 1: Feature values across windows
    plt.subplot(1, 2, 1)
    for i in range(N_QUBITS):
        plt.plot(quantum_features[:, i],
                 label=f'Qubit {i}',
                 linewidth=0.8,
                 alpha=0.8)
    plt.title(f'Quantum Features — Subject {subject_id}')
    plt.xlabel('Window index')
    plt.ylabel('Expectation value (-1 to +1)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Feature distribution
    plt.subplot(1, 2, 2)
    plt.boxplot(quantum_features,
                labels=[f'Qubit {i}' for i in range(N_QUBITS)])
    plt.title('Feature Distribution Per Qubit')
    plt.ylabel('Expectation value')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    import os
    os.makedirs("results", exist_ok=True)
    plt.savefig(f'results/quantum_features_subject_{subject_id}.png', dpi=150)
    plt.show()
    print(f"✅ Graph saved to results/quantum_features_subject_{subject_id}.png")


# ─────────────────────────────────────────
# MAIN — Test the quantum circuit
# ─────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  Q-FL PROJECT — PHASE 2: QUANTUM CIRCUIT")
    print("=" * 50)

    # ── Quick test with fake data first ─────
    # WHY: Always test your circuit works before
    #      connecting it to real EEG data
    print("\n🧪 Testing circuit with one fake window...")
    fake_window = np.random.randn(64, 160)
    fake_weights = np.random.uniform(0, np.pi, N_QUBITS)

    test_input  = prepare_input(fake_window)
    test_output = quantum_circuit(test_input, fake_weights)

    print(f"   Input  (4 EEG features): {np.round(test_input, 3)}")
    print(f"   Output (4 quantum features): {np.round(test_output, 3)}")
    print(f"   ✅ Circuit works!")

    # ── Now load REAL EEG data ───────────────
    print("\n📂 Loading real EEG data from Phase 1...")
    import mne, os

    data_path = "data/eeg-motor-movementimagery-dataset-1.0.0/files"
    file_path = os.path.join(data_path, "S001", "S001R04.edf")
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    raw.filter(8., 40., fir_design='firwin', verbose=False)

    # Get windows
    data, _ = raw[:]
    windows = []
    window_size, step = 160, 80
    start = 0
    while start + window_size <= data.shape[1]:
        windows.append(data[:, start:start + window_size])
        start += step
    windows = np.array(windows)
    print(f"✅ Loaded {len(windows)} windows from Subject 1")

    # ── Run quantum circuit on first 50 windows──
    # WHY: 249 windows takes ~2 mins to simulate
    #      We test on 50 first to confirm it works
    print("\n⚡ Running first 50 windows through quantum circuit...")
    print("   (Takes ~30 seconds on simulation — real IBM hardware later!)")
    weights = np.random.uniform(0, np.pi, N_QUBITS)
    quantum_features = extract_quantum_features(windows[:50], weights)

    # ── Visualize results ────────────────────
    visualize_quantum_features(quantum_features, subject_id=1)

    print("\n" + "=" * 50)
    print("  PHASE 2 COMPLETE! ✅")
    print(f"  Quantum features shape: {quantum_features.shape}")
    print(f"  Each EEG window → 4 quantum features")
    print(f"  Next: Federated Learning loop! (Phase 3)")
    print("=" * 50)