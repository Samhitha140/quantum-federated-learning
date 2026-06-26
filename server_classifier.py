# ============================================================
#   Q-FL PROJECT - PHASE 4: SERVER CLASSIFIER + EVALUATION
# ============================================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

import pennylane as qml

# ────────────────────────────────────────────────
# QUANTUM CIRCUIT (same as before)
# ────────────────────────────────────────────────

N_QUBITS = 4
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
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


# ────────────────────────────────────────────────
# GENERATE QUANTUM FEATURES FROM ALL 3 CLIENTS
# (same fake data as Phase 3 - replace with real later)
# ────────────────────────────────────────────────

def generate_client_data(n_samples=200, seed=42):
    np.random.seed(seed)
    weights = np.random.uniform(0, np.pi, N_QUBITS)
    features, labels = [], []
    for i in range(n_samples):
        fake_eeg = np.random.uniform(0, np.pi, N_QUBITS)
        qf = quantum_circuit(fake_eeg, weights)
        features.append(qf)
        labels.append(i % 2)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


# ────────────────────────────────────────────────
# UPGRADED SERVER MODEL - 1D CNN
# Why CNN: EEG features have sequential structure
# CNN detects local patterns across the feature map
# ────────────────────────────────────────────────

class ServerCNN(nn.Module):
    def __init__(self, input_size=4, num_classes=2):
        super().__init__()

        # CNN branch - treats 4 quantum features as a 1D signal
        self.conv_branch = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)     # squash to fixed size
        )

        # MLP branch - direct feature processing
        self.mlp_branch = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # Final classifier combines both branches
        self.classifier = nn.Sequential(
            nn.Linear(32 + 16, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # CNN branch needs shape (batch, 1, features)
        x_cnn = x.unsqueeze(1)
        cnn_out = self.conv_branch(x_cnn).squeeze(-1)   # (batch, 32)

        # MLP branch
        mlp_out = self.mlp_branch(x)                    # (batch, 16)

        # Combine and classify
        combined = torch.cat([cnn_out, mlp_out], dim=1) # (batch, 48)
        return self.classifier(combined)


# ────────────────────────────────────────────────
# TRAINING FUNCTION WITH VALIDATION
# ────────────────────────────────────────────────

def train_server_model(model, train_loader, val_loader, epochs=50):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()

            t_loss    += loss.item()
            t_correct += (preds.argmax(1) == y_batch).sum().item()
            t_total   += len(y_batch)

        # --- Validation ---
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds = model(X_batch)
                loss  = loss_fn(preds, y_batch)
                v_loss    += loss.item()
                v_correct += (preds.argmax(1) == y_batch).sum().item()
                v_total   += len(y_batch)

        t_acc = t_correct / t_total * 100
        v_acc = v_correct / v_total * 100

        train_losses.append(t_loss / len(train_loader))
        val_losses.append(v_loss / len(val_loader))
        train_accs.append(t_acc)
        val_accs.append(v_acc)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1:3d}/{epochs}  "
                  f"Train Acc: {t_acc:.1f}%  "
                  f"Val Acc: {v_acc:.1f}%")

    return train_losses, val_losses, train_accs, val_accs


# ────────────────────────────────────────────────
# CONFUSION MATRIX (no sklearn needed)
# ────────────────────────────────────────────────

def compute_metrics(model, data_loader, class_names=["Normal", "Seizure"]):
    model.eval()
    all_preds, all_true = [], []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            preds = model(X_batch).argmax(1)
            all_preds.extend(preds.numpy())
            all_true.extend(y_batch.numpy())

    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)
    n_classes = len(class_names)

    # Confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(all_true, all_preds):
        cm[t][p] += 1

    # Per-class metrics
    print("\n   --- CLASSIFICATION REPORT ---")
    print(f"   {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("   " + "-" * 45)

    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)
        print(f"   {name:<12} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f}")

    overall_acc = (all_preds == all_true).mean() * 100
    print(f"\n   Overall Test Accuracy: {overall_acc:.1f}%")

    return cm, overall_acc


# ────────────────────────────────────────────────
# PLOTTING
# ────────────────────────────────────────────────

def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curve
    axes[0].plot(train_losses, label="Train Loss", color="royalblue")
    axes[0].plot(val_losses,   label="Val Loss",   color="tomato")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    axes[1].plot(train_accs, label="Train Accuracy", color="royalblue")
    axes[1].plot(val_accs,   label="Val Accuracy",   color="tomato")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/phase4_training_curves.png", dpi=150)
    print("   Saved: results/phase4_training_curves.png")


def plot_confusion_matrix(cm, class_names=["Normal", "Seizure"]):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig("results/phase4_confusion_matrix.png", dpi=150)
    print("   Saved: results/phase4_confusion_matrix.png")


# ────────────────────────────────────────────────
# MAIN - RUN PHASE 4
# ────────────────────────────────────────────────

def run_phase4():
    print("=" * 52)
    print("   Q-FL PROJECT - PHASE 4: SERVER CLASSIFIER")
    print("=" * 52)

    os.makedirs("results", exist_ok=True)

    # --- Collect data from all 3 clients ---
    print("\n[1] Collecting quantum features from 3 clients...")
    all_features, all_labels = [], []
    for client_id, seed in enumerate([1, 2, 3], start=1):
        f, l = generate_client_data(n_samples=200, seed=seed)
        all_features.append(f)
        all_labels.append(l)
        print(f"    Client {client_id}: {len(f)} samples collected")

    # Combine all clients' data on the server
    X = torch.tensor(np.vstack(all_features))
    y = torch.tensor(np.concatenate(all_labels))
    print(f"\n    Total samples on server: {len(X)}")

    # --- Train/Val/Test split: 70% / 15% / 15% ---
    dataset    = TensorDataset(X, y)
    total      = len(dataset)
    train_size = int(0.70 * total)
    val_size   = int(0.15 * total)
    test_size  = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size]
    )
    print(f"    Train: {train_size}  Val: {val_size}  Test: {test_size}")

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=32)
    test_loader  = DataLoader(test_set,  batch_size=32)

    # --- Build server model ---
    print("\n[2] Building Server CNN model...")
    model = ServerCNN(input_size=N_QUBITS, num_classes=2)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Total parameters: {total_params:,}")

    # --- Train ---
    print("\n[3] Training server model for 50 epochs...")
    train_losses, val_losses, train_accs, val_accs = train_server_model(
        model, train_loader, val_loader, epochs=50
    )

    # --- Evaluate on test set ---
    print("\n[4] Evaluating on held-out test set...")
    cm, test_acc = compute_metrics(model, test_loader)

    # --- Save model ---
    torch.save(model.state_dict(), "results/server_cnn_model.pth")
    print("\n   Saved: results/server_cnn_model.pth")

    # --- Plot results ---
    print("\n[5] Saving plots...")
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)
    plot_confusion_matrix(cm)

    print("\n" + "=" * 52)
    print("   PHASE 4 COMPLETE")
    print(f"   Final Test Accuracy: {test_acc:.1f}%")
    print("=" * 52)

    return model, test_acc


if __name__ == "__main__":
    run_phase4()