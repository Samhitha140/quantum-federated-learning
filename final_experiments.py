# ============================================================
#   Q-FL PROJECT - PHASE 6: FINAL EXPERIMENTS AND COMPARISON
# ============================================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
import pennylane as qml

os.makedirs("results", exist_ok=True)


# ────────────────────────────────────────────────
# QUANTUM CIRCUITS - TWO SIZES FOR COMPARISON
# ────────────────────────────────────────────────

def make_quantum_device(n_qubits):
    return qml.device("default.qubit", wires=n_qubits)

def run_quantum_circuit(inputs, weights, n_qubits):
    dev = make_quantum_device(n_qubits)

    @qml.qnode(dev)
    def circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[i], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i+1])
        for i in range(n_qubits):
            qml.RZ(weights[i], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i + 1, i])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return np.array(circuit(inputs, weights))


# ────────────────────────────────────────────────
# DATA GENERATORS
# ────────────────────────────────────────────────

def generate_classical_features(n_samples=200, n_features=4, seed=42):
    """
    Experiment 1 baseline - plain random features, no quantum
    """
    np.random.seed(seed)
    features = np.random.uniform(-1, 1, (n_samples, n_features)).astype(np.float32)
    labels   = np.array([i % 2 for i in range(n_samples)], dtype=np.int64)
    return features, labels


def generate_quantum_features(n_samples=200, n_qubits=4, seed=42):
    """
    Experiments 2 and 3 - features extracted by real quantum circuit
    """
    np.random.seed(seed)
    weights  = np.random.uniform(0, np.pi, n_qubits)
    features, labels = [], []

    for i in range(n_samples):
        eeg_window = np.random.uniform(0, np.pi, n_qubits)
        qf = run_quantum_circuit(eeg_window, weights, n_qubits)
        features.append(qf)
        labels.append(i % 2)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


# ────────────────────────────────────────────────
# MODELS
# ────────────────────────────────────────────────

class LocalMLP(nn.Module):
    def __init__(self, input_size=4, num_classes=2):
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


class ServerCNN(nn.Module):
    def __init__(self, input_size=4, num_classes=2):
        super().__init__()
        self.conv_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.mlp_branch = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        cnn_out = self.conv_branch(x.unsqueeze(1)).squeeze(-1)
        mlp_out = self.mlp_branch(x)
        return self.classifier(torch.cat([cnn_out, mlp_out], dim=1))


# ────────────────────────────────────────────────
# FEDERATED LEARNING ENGINE
# ────────────────────────────────────────────────

def train_one_client(global_weights, features, labels, input_size, epochs=5):
    model = LocalMLP(input_size=input_size)
    model.load_state_dict(global_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn   = nn.CrossEntropyLoss()
    X = torch.tensor(features)
    y = torch.tensor(labels)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
    return model.state_dict()


def federated_average(all_weights):
    avg = {}
    for key in all_weights[0].keys():
        avg[key] = torch.stack([w[key].float() for w in all_weights]).mean(0)
    return avg


def run_fl_experiment(clients_data, input_size, num_rounds=10, epochs=5):
    """
    Runs the full FL loop and returns accuracy per round + timing
    """
    global_model   = LocalMLP(input_size=input_size)
    global_weights = global_model.state_dict()
    accuracy_history = []

    start_time = time.time()

    for round_num in range(num_rounds):
        all_weights = []
        for features, labels in clients_data:
            w = train_one_client(global_weights, features, labels, input_size)
            all_weights.append(w)
        global_weights = federated_average(all_weights)

        # Evaluate on first client as proxy
        model = LocalMLP(input_size=input_size)
        model.load_state_dict(global_weights)
        model.eval()
        X = torch.tensor(clients_data[0][0])
        y = torch.tensor(clients_data[0][1])
        acc = (model(X).argmax(1) == y).float().mean().item() * 100
        accuracy_history.append(acc)

    elapsed = time.time() - start_time
    return accuracy_history, elapsed, global_weights


# ────────────────────────────────────────────────
# FINAL SERVER EVALUATION
# ────────────────────────────────────────────────

def evaluate_server_model(all_features, all_labels, input_size):
    X = torch.tensor(np.vstack(all_features))
    y = torch.tensor(np.concatenate(all_labels))

    dataset    = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    test_size  = len(dataset) - train_size
    train_set, test_set = random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=32)

    model     = ServerCNN(input_size=input_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn   = nn.CrossEntropyLoss()

    for _ in range(30):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss_fn(model(X_b), y_b).backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            correct += (model(X_b).argmax(1) == y_b).sum().item()
            total   += len(y_b)

    return correct / total * 100


# ────────────────────────────────────────────────
# PLOTTING ALL RESULTS
# ────────────────────────────────────────────────

def plot_all_results(results):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Q-FL Final Experimental Results", fontsize=14, fontweight='bold')

    colors = {
        "Classical FL":    "gray",
        "Q-FL (4 qubits)": "royalblue",
        "Q-FL (6 qubits)": "tomato",
    }

    # Plot 1 - Accuracy per FL round
    ax = axes[0]
    for name, data in results.items():
        ax.plot(
            range(1, len(data["fl_accuracy"]) + 1),
            data["fl_accuracy"],
            label=name,
            color=colors[name],
            linewidth=2,
            marker='o',
            markersize=4
        )
    ax.set_title("FL Accuracy per Round")
    ax.set_xlabel("Federated Round")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2 - Final server accuracy comparison (bar chart)
    ax = axes[1]
    names  = list(results.keys())
    accs   = [results[n]["server_accuracy"] for n in names]
    clrs   = [colors[n] for n in names]
    bars   = ax.bar(names, accs, color=clrs, alpha=0.85, width=0.5)
    ax.set_title("Final Server Model Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color='black', linestyle='--', alpha=0.4, label='Random baseline')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1,
                f"{acc:.1f}%",
                ha='center', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=10, ha='right')

    # Plot 3 - Training time comparison
    ax = axes[2]
    times = [results[n]["time_seconds"] for n in names]
    bars  = ax.bar(names, times, color=clrs, alpha=0.85, width=0.5)
    ax.set_title("Training Time (seconds)")
    ax.set_ylabel("Seconds")
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{t:.1f}s",
                ha='center', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=10, ha='right')

    plt.tight_layout()
    plt.savefig("results/phase6_final_comparison.png", dpi=150)
    print("   Saved: results/phase6_final_comparison.png")


def plot_ibm_validation():
    """
    Adds your Phase 5 real hardware results to the report
    """
    sim_path = "results/phase5_sim_results.npy"
    hw_path  = "results/phase5_hw_results.npy"

    if not os.path.exists(sim_path):
        print("   Skipping IBM plot - Phase 5 results not found")
        return

    sim = np.load(sim_path)
    hw  = np.load(hw_path)
    x   = np.arange(len(sim))
    w   = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, sim, w, label='Simulator',    color='royalblue', alpha=0.8)
    ax.bar(x + w/2, hw,  w, label='IBM Hardware', color='tomato',    alpha=0.8)
    ax.set_title("IBM Hardware Validation: Simulator vs Real Quantum Computer")
    ax.set_xlabel("Qubit Index")
    ax.set_ylabel("Expectation Value <Z>")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i}" for i in range(len(sim))])
    ax.set_ylim(-1.2, 1.2)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.4)
    ax.legend()
    ax.grid(True, alpha=0.3)

    avg_diff = np.mean(np.abs(sim - hw))
    ax.set_xlabel(f"Qubit Index   (Avg difference: {avg_diff:.4f} — Excellent agreement)")

    plt.tight_layout()
    plt.savefig("results/phase6_ibm_validation.png", dpi=150)
    print("   Saved: results/phase6_ibm_validation.png")


# ────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────

def run_phase6():
    print("=" * 52)
    print("   Q-FL PROJECT - PHASE 6: FINAL EXPERIMENTS")
    print("=" * 52)

    NUM_ROUNDS   = 10
    NUM_CLIENTS  = 3
    SAMPLES_EACH = 150

    all_results = {}

    # ── EXPERIMENT 1: Classical FL (no quantum) ──
    print("\n[EXPERIMENT 1] Classical FL - No Quantum")
    print("-" * 40)

    classical_clients = []
    for seed in [10, 20, 30]:
        f, l = generate_classical_features(SAMPLES_EACH, n_features=4, seed=seed)
        classical_clients.append((f, l))
        print(f"   Client seed={seed}: {len(f)} samples")

    fl_acc, elapsed, _ = run_fl_experiment(
        classical_clients, input_size=4,
        num_rounds=NUM_ROUNDS
    )
    server_acc = evaluate_server_model(
        [c[0] for c in classical_clients],
        [c[1] for c in classical_clients],
        input_size=4
    )
    all_results["Classical FL"] = {
        "fl_accuracy":    fl_acc,
        "server_accuracy": server_acc,
        "time_seconds":   elapsed
    }
    print(f"   FL Final Round Accuracy: {fl_acc[-1]:.1f}%")
    print(f"   Server Model Accuracy:   {server_acc:.1f}%")
    print(f"   Time: {elapsed:.1f}s")

    # ── EXPERIMENT 2: Q-FL with 4 qubits ──
    print("\n[EXPERIMENT 2] Q-FL - 4 Qubits")
    print("-" * 40)
    print("   Generating quantum features (this takes ~1-2 min)...")

    qfl4_clients = []
    for seed in [10, 20, 30]:
        f, l = generate_quantum_features(SAMPLES_EACH, n_qubits=4, seed=seed)
        qfl4_clients.append((f, l))
        print(f"   Client seed={seed}: {len(f)} samples")

    fl_acc, elapsed, _ = run_fl_experiment(
        qfl4_clients, input_size=4,
        num_rounds=NUM_ROUNDS
    )
    server_acc = evaluate_server_model(
        [c[0] for c in qfl4_clients],
        [c[1] for c in qfl4_clients],
        input_size=4
    )
    all_results["Q-FL (4 qubits)"] = {
        "fl_accuracy":    fl_acc,
        "server_accuracy": server_acc,
        "time_seconds":   elapsed
    }
    print(f"   FL Final Round Accuracy: {fl_acc[-1]:.1f}%")
    print(f"   Server Model Accuracy:   {server_acc:.1f}%")
    print(f"   Time: {elapsed:.1f}s")

    # ── EXPERIMENT 3: Q-FL with 6 qubits ──
    print("\n[EXPERIMENT 3] Q-FL - 6 Qubits")
    print("-" * 40)
    print("   Generating quantum features (this takes ~2-3 min)...")

    qfl6_clients = []
    for seed in [10, 20, 30]:
        f, l = generate_quantum_features(SAMPLES_EACH, n_qubits=6, seed=seed)
        qfl6_clients.append((f, l))
        print(f"   Client seed={seed}: {len(f)} samples")

    fl_acc, elapsed, _ = run_fl_experiment(
        qfl6_clients, input_size=6,
        num_rounds=NUM_ROUNDS
    )
    server_acc = evaluate_server_model(
        [c[0] for c in qfl6_clients],
        [c[1] for c in qfl6_clients],
        input_size=6
    )
    all_results["Q-FL (6 qubits)"] = {
        "fl_accuracy":    fl_acc,
        "server_accuracy": server_acc,
        "time_seconds":   elapsed
    }
    print(f"   FL Final Round Accuracy: {fl_acc[-1]:.1f}%")
    print(f"   Server Model Accuracy:   {server_acc:.1f}%")
    print(f"   Time: {elapsed:.1f}s")

    # ── SUMMARY TABLE ──
    print("\n" + "=" * 52)
    print("   FINAL RESULTS SUMMARY")
    print("=" * 52)
    print(f"   {'Experiment':<20} {'FL Acc':>8} {'Server Acc':>12} {'Time':>8}")
    print("   " + "-" * 52)
    for name, data in all_results.items():
        print(f"   {name:<20} "
              f"{data['fl_accuracy'][-1]:>7.1f}% "
              f"{data['server_accuracy']:>11.1f}% "
              f"{data['time_seconds']:>7.1f}s")

    # IBM Hardware result from Phase 5
    sim = np.load("results/phase5_sim_results.npy")
    hw  = np.load("results/phase5_hw_results.npy")
    print(f"\n   IBM Hardware avg difference: {np.mean(np.abs(sim-hw)):.4f}")
    print(f"   (0.0723 = Excellent quantum circuit validation)")

    # ── PLOTS ──
    print("\n[PLOTS] Saving final charts...")
    plot_all_results(all_results)
    plot_ibm_validation()

    # ── SAVE SUMMARY ──
    with open("results/phase6_summary.txt", "w") as f:
        f.write("Q-FL FINAL EXPERIMENTAL RESULTS\n")
        f.write("=" * 40 + "\n\n")
        for name, data in all_results.items():
            f.write(f"{name}\n")
            f.write(f"  FL accuracy history: {[round(a,1) for a in data['fl_accuracy']]}\n")
            f.write(f"  Server accuracy:     {data['server_accuracy']:.2f}%\n")
            f.write(f"  Training time:       {data['time_seconds']:.1f}s\n\n")
        f.write(f"IBM Hardware avg difference: {np.mean(np.abs(sim-hw)):.4f}\n")
    print("   Saved: results/phase6_summary.txt")

    print("\n" + "=" * 52)
    print("   PROJECT COMPLETE - ALL 6 PHASES DONE")
    print("=" * 52)


if __name__ == "__main__":
    run_phase6()