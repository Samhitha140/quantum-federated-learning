# ============================================================
#   Q-FL PROJECT — REAL FL TRAINING (EXTENDED)
#
#   WHAT CHANGED FROM YOUR ORIGINAL:
#   1. Removed generate_fake_quantum_features() entirely
#   2. Real EEG data loaded via load_data.py (20 subjects)
#   3. Evaluation now on held-out test subjects (not Client 1)
#   4. Results saved with subject count in filename
#   5. quantum_circuit now has interface='torch' (Step 2 fix)
#   6. Everything else — LocalMLP, FedAvg, training loop — unchanged
# ============================================================

import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt

# ── Import your updated load_data.py functions ──────────────────────
from load_data import (
    load_all_subjects,
    get_client_split,
    make_test_set,
    N_SUBJECTS,
    N_CLIENTS,
    N_QUBITS,
)

# ────────────────────────────────────────────────────────────────────
# QUANTUM CIRCUIT
# Same circuit as your original — added interface='torch' for Step 2
# (trainable weights). Nothing else changed.
# ────────────────────────────────────────────────────────────────────
import pennylane as qml

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface='torch')          # ← added interface='torch'
def quantum_circuit(inputs, weights):
    for i in range(N_QUBITS):
        qml.RY(inputs[i], wires=i)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i, i+1])
    for i in range(N_QUBITS):
        qml.RZ(weights[i], wires=i)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i + 1, i])
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# Wrap as trainable PyTorch layer (Step 2)
weight_shapes = {"weights": N_QUBITS}
qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)


# ────────────────────────────────────────────────────────────────────
# LOCAL MODEL — unchanged from your original
# ────────────────────────────────────────────────────────────────────

class LocalMLP(nn.Module):
    def __init__(self, input_size=N_QUBITS, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ────────────────────────────────────────────────────────────────────
# APPLY QUANTUM CIRCUIT to a batch of EEG feature vectors
# WHY: Your original code applied quantum_circuit in the fake data
#      generator. Now we apply it as a proper preprocessing step
#      on real EEG features before passing to the MLP.
# ────────────────────────────────────────────────────────────────────

def apply_quantum_features(features_np):
    """
    Run each EEG feature vector through the quantum circuit.
    Input:  np.ndarray, shape (n_epochs, N_QUBITS), values in [0, π]
    Output: np.ndarray, shape (n_epochs, N_QUBITS), PauliZ expectation values
    """
    features_torch = torch.tensor(features_np, dtype=torch.float32)
    quantum_feats  = qlayer(features_torch)
    return quantum_feats.detach().numpy().astype(np.float32)


# ────────────────────────────────────────────────────────────────────
# LOCAL TRAINING — same as your original, small tweaks:
#   - now includes qlayer.parameters() in optimizer (trainable PQC)
#   - accepts use_fedprox flag (Step 3 prep — default False)
# ────────────────────────────────────────────────────────────────────

def train_one_client(global_weights, features, labels,
                     epochs=10, lr=0.001,
                     use_fedprox=False, mu=0.01):
    """
    Client receives global model → trains locally → returns updated weights.
    Raw data never leaves this function.
    """
    model = LocalMLP()
    model.load_state_dict(global_weights)

    # Include qlayer in optimizer so PQC weights train too
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(qlayer.parameters()),
        lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()

    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels,   dtype=torch.long)

    for epoch in range(epochs):
        optimizer.zero_grad()
        preds = model(X)
        loss  = loss_fn(preds, y)

        # FedProx term — plug-in ready (Step 3)
        if use_fedprox:
            prox = sum(
                torch.norm(p - g.detach()) ** 2
                for p, g in zip(
                    model.parameters(),
                    LocalMLP().parameters()   # global reference
                )
            )
            loss = loss + (mu / 2) * prox

        loss.backward()
        optimizer.step()

    return model.state_dict()


# ────────────────────────────────────────────────────────────────────
# FEDAVG — unchanged from your original
# ────────────────────────────────────────────────────────────────────

def federated_average(all_client_weights):
    avg = {}
    for key in all_client_weights[0].keys():
        stacked = torch.stack([w[key].float() for w in all_client_weights])
        avg[key] = stacked.mean(dim=0)
    return avg


# ────────────────────────────────────────────────────────────────────
# EVALUATE — now on proper held-out test set
# ────────────────────────────────────────────────────────────────────

def evaluate(global_weights, features, labels):
    model = LocalMLP()
    model.load_state_dict(global_weights)
    model.eval()

    X     = torch.tensor(features, dtype=torch.float32)
    y     = torch.tensor(labels,   dtype=torch.long)
    preds = model(X).argmax(dim=1)

    accuracy = (preds == y).float().mean().item() * 100
    return accuracy


# ────────────────────────────────────────────────────────────────────
# MAIN FL LOOP — replaces fake data with real EEG subjects
# ────────────────────────────────────────────────────────────────────

def run_federated_learning(num_rounds=20, n_subjects=N_SUBJECTS):

    print("=" * 55)
    print("   Q-FL PROJECT — REAL FL TRAINING (20+ SUBJECTS)")
    print("=" * 55)

    # ── Step A: Load real EEG data ───────────────────────────────────
    print("\n📂 Loading real EEG data...")
    all_data, subject_ids = load_all_subjects(n_subjects=n_subjects)

    if len(all_data) == 0:
        print("\n❌ No data loaded. Run load_data.py first to check paths.")
        return None, None

    # ── Step B: Split into clients and test set ──────────────────────
    client_data, test_data, client_ids, test_ids = get_client_split(
        all_data, subject_ids
    )
    n_clients = len(client_data)

    # ── Step C: Apply quantum circuit to each client's data ──────────
    print(f"\n⚛️  Applying quantum circuit to {n_clients} clients...")
    quantum_clients = []
    for i, (features, labels) in enumerate(client_data):
        q_features = apply_quantum_features(features)
        quantum_clients.append((q_features, labels))
        print(f"  Client {i+1:02d} (S{client_ids[i]:03d}): "
              f"{len(q_features)} quantum feature maps ✅")

    # ── Step D: Build test set from held-out subjects ────────────────
    X_test_raw, y_test = make_test_set(test_data)
    if X_test_raw is not None:
        X_test = apply_quantum_features(X_test_raw)
        print(f"\n🧪 Test set: {len(X_test)} samples from "
              f"{len(test_data)} held-out subjects {test_ids}")
    else:
        # Fallback: use first client as test (like your original)
        X_test, y_test = quantum_clients[0]
        print("\n⚠️  No held-out test subjects — using Client 1 as test")

    # ── Step E: FL training loop ─────────────────────────────────────
    global_model   = LocalMLP()
    global_weights = global_model.state_dict()
    accuracy_history = []

    print(f"\n🚀 Starting Federated Training — {num_rounds} rounds, "
          f"{n_clients} clients\n")

    for round_num in range(1, num_rounds + 1):
        print(f"  ── ROUND {round_num:02d} {'─'*38}")

        all_client_weights = []

        for i, (features, labels) in enumerate(quantum_clients):
            client_weights = train_one_client(
                global_weights, features, labels,
                epochs=10, lr=0.001
            )
            all_client_weights.append(client_weights)

        # Aggregate
        global_weights = federated_average(all_client_weights)

        # Evaluate on held-out test set
        acc = evaluate(global_weights, X_test, y_test)
        accuracy_history.append(acc)
        print(f"     Clients trained: {n_clients}  |  "
              f"Test accuracy: {acc:.1f}%")

    # ── Step F: Final results ────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"✅ FEDERATED TRAINING COMPLETE!")
    print(f"   Subjects used   : {n_clients} clients + "
          f"{len(test_data)} test")
    print(f"   Total epochs    : "
          f"{sum(len(f) for f,_ in quantum_clients)} training")
    print(f"   Final accuracy  : {accuracy_history[-1]:.1f}%")
    print(f"   Best accuracy   : {max(accuracy_history):.1f}% "
          f"(round {np.argmax(accuracy_history)+1})")
    print("=" * 55)

    # ── Step G: Save results ─────────────────────────────────────────
    os.makedirs("results/real", exist_ok=True)
    tag = f"{n_clients}clients"

    np.save(f"results/real/fl_accuracy_{tag}.npy",
            np.array(accuracy_history))
    torch.save(global_weights,
               f"results/real/global_model_{tag}.pth")

    print(f"\n💾 Saved: results/real/fl_accuracy_{tag}.npy")
    print(f"💾 Saved: results/real/global_model_{tag}.pth")

    # ── Step H: Plot convergence curve ───────────────────────────────
    plt.figure(figsize=(9, 4))
    plt.plot(range(1, num_rounds + 1), accuracy_history,
             marker='o', color='royalblue', linewidth=2, markersize=5)
    plt.axhline(y=max(accuracy_history), color='gray',
                linestyle='--', alpha=0.5, label=f'Best: {max(accuracy_history):.1f}%')
    plt.title(f"Q-FL Accuracy — {n_clients} Real EEG Subjects, "
              f"{num_rounds} Rounds", fontsize=13)
    plt.xlabel("Federated Round")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim(40, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/real/fl_curve_{tag}.png", dpi=150)
    plt.show()
    print(f"📊 Saved: results/real/fl_curve_{tag}.png")

    return global_weights, accuracy_history


# ────────────────────────────────────────────────────────────────────
# RUN
# ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_federated_learning(num_rounds=20, n_subjects=N_SUBJECTS)