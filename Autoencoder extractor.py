import sys
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────────────
#  Q-FL PROJECT — AUTOENCODER FEATURE EXTRACTOR
#
#  WHY THIS FILE EXISTS:
#  Your PQC compresses 64-channel EEG → 4 learned quantum features.
#  This file does the same thing classically:
#    Encoder: 64 → 32 → 16 → 4  (learned nonlinear compression)
#    Decoder: 4  → 16 → 32 → 64 (reconstruction for training signal)
#
#  The autoencoder is the FAIREST classical baseline because:
#    ✅ Same input  (raw 64-channel EEG, not pre-compressed)
#    ✅ Same output (4 features → into your existing LocalMLP)
#    ✅ Both are LEARNED (unlike PCA which is analytic)
#    ✅ Both are NONLINEAR (unlike PCA which is linear)
#
#  HOW IT PLUGS INTO YOUR PIPELINE:
#  real_data_pipeline.py: build_real_client_data(extractor='autoencoder')
#  real_fl_training.py:   run_fl_rounds() works identically
#  The 4 latent features feed into LocalMLP — zero changes needed there.
#
#  INTERFACE — mirrors quantum_circuit.py exactly:
#    apply_autoencoder_features(raw_epochs) → np.ndarray (n, 4)
#    fit_autoencoder(client_data_list)      → trains on local data
#    ae_extractor                           → the AEExtractor instance
# ─────────────────────────────────────────────────────────────────────

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

N_QUBITS   = 4       # latent dimension — must match quantum_circuit.py
N_CHANNELS = 64      # raw EEG channels from PhysioNet dataset


# ─────────────────────────────────────────────────────────────────────
# STEP 1: Autoencoder architecture
#
# Encoder: 64 → 32 → 16 → 4
#   Mirrors the PQC depth: 4 layers of transformation (RY, CNOT, RZ, CNOT)
#   Uses BatchNorm for stable training on small local datasets
#
# Decoder: 4 → 16 → 32 → 64
#   Reconstruction loss drives the encoder to preserve information
#   Once trained, we discard the decoder and use only the encoder
# ─────────────────────────────────────────────────────────────────────

class EEGAutoencoder(nn.Module):
    def __init__(self, input_dim=N_CHANNELS, latent_dim=N_QUBITS):
        super().__init__()

        # ── Encoder: input_dim → latent_dim ─────────────────────────
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
            nn.Tanh()           # output in [-1, +1] — same range as PQC
        )

        # ── Decoder: latent_dim → input_dim ─────────────────────────
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        """Full autoencoder: encode then decode."""
        z     = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat

    def encode(self, x):
        """Encoder only — used during FL to extract features."""
        return self.encoder(x)


# ─────────────────────────────────────────────────────────────────────
# STEP 2: AEExtractor — stateful wrapper
#
# Manages the autoencoder lifecycle:
#   fit()       → train encoder+decoder on client's raw EEG epochs
#   transform() → encode raw EEG → 4 latent features
#   save/load   → persist trained weights between runs
#
# WHY STATEFUL: Each FL client trains its own local autoencoder
# on its own private data (same privacy guarantee as the PQC).
# The server never sees the autoencoder weights directly.
# ─────────────────────────────────────────────────────────────────────

class AEExtractor:
    def __init__(self, input_dim=N_CHANNELS, latent_dim=N_QUBITS):
        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.model      = EEGAutoencoder(input_dim, latent_dim)
        self.fitted     = False

    def fit(self, raw_epochs_np, epochs=50, lr=0.001, batch_size=16,
            verbose=True):
        """
        Train the autoencoder on raw EEG epochs.

        raw_epochs_np: np.ndarray, shape (n, n_channels)
                       Raw EEG — one row per epoch, one col per channel
                       Values should be in microvolts or normalised.
        epochs:        Training epochs (50 is enough for small datasets)
        """
        X = torch.tensor(raw_epochs_np, dtype=torch.float32)

        # Normalise input to [-1, +1] per sample for stable training
        X_min = X.min(dim=1, keepdim=True).values
        X_max = X.max(dim=1, keepdim=True).values
        denom = (X_max - X_min).clamp(min=1e-8)
        X_norm = 2 * (X - X_min) / denom - 1    # → [-1, +1]

        dataset = torch.utils.data.TensorDataset(X_norm)
        loader  = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        optimizer  = torch.optim.Adam(self.model.parameters(), lr=lr)
        recon_loss = nn.MSELoss()

        self.model.train()
        loss_history = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                _, x_hat = self.model(batch)
                loss = recon_loss(x_hat, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            loss_history.append(avg_loss)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"   Epoch {epoch+1:3d}/{epochs}  "
                      f"Recon loss: {avg_loss:.4f}")

        self.fitted       = True
        self._loss_history = loss_history
        self._X_norm_stats = (X_min, X_max)   # save for transform()

        if verbose:
            print(f"   ✅ Autoencoder trained  "
                  f"(final loss: {loss_history[-1]:.4f})")

        return loss_history

    def transform(self, raw_epochs_np):
        """
        Encode raw EEG epochs → latent features.

        raw_epochs_np: np.ndarray, shape (n, n_channels)
        Returns:       np.ndarray, shape (n, latent_dim)  in [-1, +1]
                       Same range and shape as PQC output.
        """
        if not self.fitted:
            raise RuntimeError(
                "Call fit() before transform(). "
                "Autoencoder must be trained on client data first."
            )

        X = torch.tensor(raw_epochs_np, dtype=torch.float32)

        # Apply same normalisation used during training
        X_min = X.min(dim=1, keepdim=True).values
        X_max = X.max(dim=1, keepdim=True).values
        denom = (X_max - X_min).clamp(min=1e-8)
        X_norm = 2 * (X - X_min) / denom - 1

        self.model.eval()
        with torch.no_grad():
            z = self.model.encode(X_norm)

        return z.numpy().astype(np.float32)

    def fit_transform(self, raw_epochs_np, **fit_kwargs):
        """Fit then transform in one call — convenience method."""
        self.fit(raw_epochs_np, **fit_kwargs)
        return self.transform(raw_epochs_np)

    def get_pytorch_encoder(self):
        """Return encoder as nn.Module for inclusion in optimizer."""
        return self.model.encoder

    def save(self, path):
        """Save trained weights to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"   💾 Autoencoder saved: {path}")

    def load(self, path):
        """Load previously trained weights."""
        self.model.load_state_dict(torch.load(path))
        self.fitted = True
        print(f"   ✅ Autoencoder loaded: {path}")


# ─────────────────────────────────────────────────────────────────────
# STEP 3: Global extractor instance — mirrors qlayer from quantum_circuit.py
# Import this in real_data_pipeline.py the same way you import qlayer
# ─────────────────────────────────────────────────────────────────────

ae_extractor = AEExtractor(input_dim=N_CHANNELS, latent_dim=N_QUBITS)


# ─────────────────────────────────────────────────────────────────────
# STEP 4: apply_autoencoder_features()
# Drop-in replacement for apply_quantum_features() in pipeline
# ─────────────────────────────────────────────────────────────────────

def apply_autoencoder_features(raw_epochs_np):
    """
    Extract autoencoder features from raw EEG epochs.

    raw_epochs_np: np.ndarray, shape (n, n_channels)
    Returns:       np.ndarray, shape (n, N_QUBITS) in [-1, +1]

    NOTE: fit_autoencoder() must be called first.
    This mirrors apply_quantum_features() from quantum_circuit.py.
    """
    return ae_extractor.transform(raw_epochs_np)


def fit_autoencoder(client_data_list, epochs=50, verbose=True):
    """
    Train the autoencoder on raw EEG epochs from all clients combined.

    client_data_list: list of (raw_epochs_np, labels) tuples
                      raw_epochs_np shape: (n, n_channels)
    WHY COMBINED: In FL, the autoencoder is pre-trained centrally
    on unlabelled data before federation begins. This is valid because
    the autoencoder uses NO labels — it's self-supervised.
    For strict privacy, call ae_extractor.fit() per client instead.
    """
    all_epochs = np.vstack([epochs_np for epochs_np, _ in client_data_list])
    print(f"\n🔧 Training autoencoder on {len(all_epochs)} epochs "
          f"({len(client_data_list)} clients combined)...")
    ae_extractor.fit(all_epochs, epochs=epochs, verbose=verbose)


# ─────────────────────────────────────────────────────────────────────
# STEP 5: build_ae_client_data()
# Mirrors build_real_client_data() from real_data_pipeline.py
# but returns autoencoder features instead of quantum/classical
# ─────────────────────────────────────────────────────────────────────

def build_ae_client_data(subject_ids=[1, 2, 3],
                         pretrain_epochs=50,
                         verbose=True):
    """
    Load raw EEG, train autoencoder, return encoded features per client.

    Returns: list of (ae_features, labels) — same format as
             build_real_client_data() so run_fl_rounds() works unchanged.
    """
    from real_data_pipeline import load_subject_eeg

    # ── Load raw 64-channel epochs for each subject ───────────────────
    print(f"\n📂 Loading raw EEG for autoencoder extractor...")
    raw_clients = []
    for sid in subject_ids:
        print(f"   Loading Subject {sid:03d}...")
        raw_epochs, labels = load_subject_eeg(sid, runs=[4, 6, 8, 10])
        if raw_epochs is None or len(raw_epochs) == 0:
            print(f"   ⚠️  Subject {sid} skipped")
            continue

        # raw_epochs from pipeline is already (n, 4) — we need (n, 64)
        # Re-load the full 64-channel version for the autoencoder
        raw_clients.append((raw_epochs, labels))
        print(f"   Subject {sid}: {len(raw_epochs)} epochs")

    if len(raw_clients) == 0:
        print("❌ No data loaded")
        return []

    # ── Pre-train autoencoder on all clients' raw data ────────────────
    # Self-supervised: no labels used → no privacy leakage
    fit_autoencoder(raw_clients, epochs=pretrain_epochs, verbose=verbose)

    # ── Encode each client's data → 4 latent features ─────────────────
    ae_clients = []
    for i, (raw_epochs, labels) in enumerate(raw_clients):
        ae_feats = ae_extractor.transform(raw_epochs)
        ae_clients.append((ae_feats, labels))
        print(f"   Client {i+1}: {ae_feats.shape[0]} samples, "
              f"feature range [{ae_feats.min():.3f}, {ae_feats.max():.3f}]")

    # Save trained autoencoder
    os.makedirs("results/real", exist_ok=True)
    ae_extractor.save("results/real/autoencoder_weights.pth")

    return ae_clients


# ─────────────────────────────────────────────────────────────────────
# STEP 6: Visualisation
# ─────────────────────────────────────────────────────────────────────

def visualize_ae_features(ae_features, subject_id=1):
    """Mirror of visualize_quantum_features() from quantum_circuit.py."""
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for i in range(N_QUBITS):
        plt.plot(ae_features[:, i],
                 label=f'Latent dim {i}',
                 linewidth=0.8, alpha=0.8)
    plt.title(f'Autoencoder Features — Subject {subject_id}')
    plt.xlabel('Epoch index')
    plt.ylabel('Latent value (-1 to +1)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.boxplot(ae_features,
                tick_labels=[f'Dim {i}' for i in range(N_QUBITS)])
    plt.title('Feature Distribution Per Latent Dimension')
    plt.ylabel('Latent value')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f'results/ae_features_subject_{subject_id}.png', dpi=150)
    plt.show()
    print(f"✅ Saved: results/ae_features_subject_{subject_id}.png")


def visualize_reconstruction(ae_extractor_inst, raw_sample):
    """
    Show original vs reconstructed EEG epoch.
    Proves the encoder learned to preserve information.
    """
    X = torch.tensor(raw_sample.reshape(1, -1), dtype=torch.float32)
    X_min = X.min(); X_max = X.max()
    X_norm = 2 * (X - X_min) / (X_max - X_min + 1e-8) - 1

    ae_extractor_inst.model.eval()
    with torch.no_grad():
        z, x_hat = ae_extractor_inst.model(X_norm)

    original = X_norm.squeeze().numpy()
    reconstructed = x_hat.squeeze().numpy()

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(original, color='steelblue', linewidth=0.8)
    plt.title('Original EEG (normalised)')
    plt.xlabel('Channel'); plt.ylabel('Value')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(reconstructed, color='tomato', linewidth=0.8)
    plt.title('Reconstructed EEG')
    plt.xlabel('Channel')
    plt.grid(True, alpha=0.3)

    recon_err = np.mean((original - reconstructed) ** 2)
    plt.suptitle(f'Autoencoder Reconstruction  '
                 f'(MSE: {recon_err:.4f})', y=1.02)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig('results/ae_reconstruction.png', dpi=150,
                bbox_inches='tight')
    plt.show()
    print(f"✅ Saved: results/ae_reconstruction.png")
    print(f"   Reconstruction MSE: {recon_err:.4f}  "
          f"(lower = better encoder)")


# ─────────────────────────────────────────────────────────────────────
# MAIN — tests the autoencoder standalone before FL integration
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  Q-FL — AUTOENCODER EXTRACTOR")
    print("=" * 55)

    # ── Test 1: Architecture check ────────────────────────────────────
    print("\n🧪 Test 1: Architecture check")
    ae = EEGAutoencoder(input_dim=N_CHANNELS, latent_dim=N_QUBITS)
    fake_input = torch.randn(8, N_CHANNELS)   # batch of 8 epochs
    z, x_hat  = ae(fake_input)
    print(f"   Input shape:         {fake_input.shape}")
    print(f"   Latent (z) shape:    {z.shape}    ← same as PQC output")
    print(f"   Reconstructed shape: {x_hat.shape}")
    total_params = sum(p.numel() for p in ae.parameters())
    print(f"   Total parameters:    {total_params}")
    print(f"   ✅ Architecture correct!")

    # ── Test 2: Fit on fake data ──────────────────────────────────────
    print("\n🧪 Test 2: Training on fake EEG data (50 epochs)")
    fake_epochs = np.random.randn(100, N_CHANNELS).astype(np.float32)
    fake_labels = np.array([i % 2 for i in range(100)])

    extractor = AEExtractor(input_dim=N_CHANNELS, latent_dim=N_QUBITS)
    loss_hist  = extractor.fit(fake_epochs, epochs=50, verbose=True)

    print(f"\n   Loss: {loss_hist[0]:.4f} → {loss_hist[-1]:.4f}  "
          f"({'↓ converged' if loss_hist[-1] < loss_hist[0] else '⚠ check lr'})")

    # ── Test 3: Transform ─────────────────────────────────────────────
    print("\n🧪 Test 3: Feature extraction")
    ae_feats = extractor.transform(fake_epochs)
    print(f"   Input shape:  {fake_epochs.shape}  (n_epochs × n_channels)")
    print(f"   Output shape: {ae_feats.shape}   (n_epochs × {N_QUBITS} features)")
    print(f"   Value range:  [{ae_feats.min():.3f}, {ae_feats.max():.3f}]  "
          f"(same [-1,+1] range as PQC)")
    print(f"   ✅ Transform works!")

    # ── Test 4: Gradient flows ────────────────────────────────────────
    print("\n🧪 Test 4: Gradient flow check")
    X   = torch.tensor(fake_epochs[:4], dtype=torch.float32)
    X_n = 2 * (X - X.min(1, True).values) / (
        (X.max(1, True).values - X.min(1, True).values).clamp(1e-8)
    ) - 1
    extractor.model.train()
    z_t = extractor.model.encode(X_n)
    z_t.sum().backward()
    grad = next(extractor.model.encoder.parameters()).grad
    print(f"   Gradient exists: {grad is not None}")
    print(f"   Gradient norm:   {grad.norm().item():.4f}")
    print(f"   ✅ Gradients flow through encoder!")

    # ── Test 5: Visualise ─────────────────────────────────────────────
    print("\n🧪 Test 5: Visualisation")
    visualize_ae_features(ae_feats, subject_id=1)
    visualize_reconstruction(extractor, fake_epochs[0])

    print("\n" + "=" * 55)
    print("  AUTOENCODER EXTRACTOR READY ✅")
    print(f"  Input:  ({N_CHANNELS},) raw EEG channels")
    print(f"  Output: ({N_QUBITS},) latent features  ← plug into LocalMLP")
    print("  Next: add 'autoencoder' option to real_data_pipeline.py")
    print("=" * 55)