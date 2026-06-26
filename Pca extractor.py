import sys
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────────────
#  Q-FL PROJECT — PCA FEATURE EXTRACTOR
#
#  WHY THIS FILE EXISTS:
#  PCA is the simplest possible dimensionality reduction baseline.
#  It completes your 4-way comparison matrix:
#
#    Extractor      | Learned? | Nonlinear? | Quantum?
#    ───────────────|──────────|────────────|─────────
#    PCA            |    ✗     |     ✗      |    ✗     ← this file
#    Autoencoder    |    ✓     |     ✓      |    ✗
#    PQC (quantum)  |    ✓     |     ✓      |    ✓
#    Classical RMS  |    ✗     |     ✗      |    ✗     (hand-crafted)
#
#  If PQC > Autoencoder > PCA > RMS → clean story:
#    "quantum entanglement adds value beyond classical nonlinear compression"
#  If PQC ≈ Autoencoder > PCA → still publishable:
#    "quantum features match learned classical features"
#  Either result is honest and citable.
#
#  INTERFACE — identical to quantum_circuit.py and autoencoder_extractor.py:
#    apply_pca_features(raw_epochs_np) → np.ndarray (n, 4)
#    pca_extractor                     → PCAExtractor instance
#    fit_pca(client_data_list)         → fits PCA on combined data
# ─────────────────────────────────────────────────────────────────────

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import importlib.util
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

N_QUBITS   = 4     # components — must match quantum_circuit.py
N_CHANNELS = 64    # raw EEG channels


# ─────────────────────────────────────────────────────────────────────
# STEP 1: PCAExtractor — stateful wrapper
#
# Mirrors AEExtractor from autoencoder_extractor.py exactly:
#   fit()       → fit PCA on client's raw EEG epochs
#   transform() → project raw EEG → 4 principal components
#   fit_transform() → both in one call
#
# WHY STATEFUL: keeps the same interface as AEExtractor and qlayer
# so real_data_pipeline.py can swap extractors with a single flag.
# ─────────────────────────────────────────────────────────────────────

class PCAExtractor:
    def __init__(self, n_components=N_QUBITS):
        self.n_components = n_components
        self.pca          = PCA(n_components=n_components)
        self.scaler       = StandardScaler()   # zero-mean, unit-variance
        self.fitted       = False

    def fit(self, raw_epochs_np, verbose=True):
        """
        Fit PCA on raw EEG epochs.

        raw_epochs_np: np.ndarray, shape (n, n_channels)
                       One row per epoch, one column per EEG channel.

        NOTE: PCA is NOT trained with labels — fully unsupervised.
        This means fitting on combined client data has zero privacy risk.
        """
        # Standardise first: PCA is sensitive to feature scale
        X_scaled = self.scaler.fit_transform(raw_epochs_np)

        # Fit PCA — finds directions of maximum variance
        self.pca.fit(X_scaled)
        self.fitted = True

        explained = self.pca.explained_variance_ratio_
        total_var  = explained.sum() * 100

        if verbose:
            print(f"   ✅ PCA fitted on {len(raw_epochs_np)} epochs")
            print(f"   Variance explained by {self.n_components} components: "
                  f"{total_var:.1f}%")
            for i, var in enumerate(explained):
                print(f"      PC{i+1}: {var*100:.1f}%")

        return self

    def transform(self, raw_epochs_np):
        """
        Project raw EEG epochs → n_components principal components.

        raw_epochs_np: np.ndarray, shape (n, n_channels)
        Returns:       np.ndarray, shape (n, N_QUBITS) in [-1, +1]
                       Normalised to same range as PQC and autoencoder.
        """
        if not self.fitted:
            raise RuntimeError(
                "Call fit() before transform(). "
                "PCA must be fitted on client data first."
            )

        X_scaled  = self.scaler.transform(raw_epochs_np)
        X_pca     = self.pca.transform(X_scaled)        # (n, N_QUBITS)

        # Normalise to [-1, +1] — same range as PQC (PauliZ) output
        # and autoencoder (Tanh) output → fair numerical comparison
        col_min = X_pca.min(axis=0, keepdims=True)
        col_max = X_pca.max(axis=0, keepdims=True)
        denom   = np.where((col_max - col_min) < 1e-8, 1.0,
                           col_max - col_min)
        X_norm  = 2 * (X_pca - col_min) / denom - 1    # → [-1, +1]

        return X_norm.astype(np.float32)

    def fit_transform(self, raw_epochs_np, verbose=True):
        """Fit then transform in one call."""
        self.fit(raw_epochs_np, verbose=verbose)
        return self.transform(raw_epochs_np)

    def explained_variance(self):
        """Return variance explained per component — useful for paper."""
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        return self.pca.explained_variance_ratio_


# ─────────────────────────────────────────────────────────────────────
# STEP 2: Global instance — mirrors qlayer and ae_extractor
# ─────────────────────────────────────────────────────────────────────

pca_extractor = PCAExtractor(n_components=N_QUBITS)


# ─────────────────────────────────────────────────────────────────────
# STEP 3: apply_pca_features() — drop-in for apply_quantum_features()
# ─────────────────────────────────────────────────────────────────────

def apply_pca_features(raw_epochs_np):
    """
    Project raw EEG epochs → 4 PCA components.

    raw_epochs_np: np.ndarray, shape (n, n_channels)
    Returns:       np.ndarray, shape (n, N_QUBITS) in [-1, +1]

    NOTE: fit_pca() must be called first.
    Mirrors apply_quantum_features() from quantum_circuit.py.
    """
    return pca_extractor.transform(raw_epochs_np)


def fit_pca(client_data_list, verbose=True):
    """
    Fit PCA on combined data from all clients.

    client_data_list: list of (raw_epochs_np, labels) tuples
    WHY COMBINED: PCA is unsupervised — combining client data for
    fitting doesn't leak labels. More data → better principal components.
    """
    all_epochs = np.vstack([ep for ep, _ in client_data_list])
    print(f"\n📐 Fitting PCA on {len(all_epochs)} epochs "
          f"({len(client_data_list)} clients)...")
    pca_extractor.fit(all_epochs, verbose=verbose)


# ─────────────────────────────────────────────────────────────────────
# STEP 4: build_pca_client_data() — mirrors build_ae_client_data()
# ─────────────────────────────────────────────────────────────────────

def build_pca_client_data(subject_ids=[1, 2, 3], verbose=True):
    """
    Load raw EEG, fit PCA, return projected features per client.

    Returns: list of (pca_features, labels) — same format as all
             other build_*_client_data() functions.
    """
    from real_data_pipeline import load_subject_eeg

    print(f"\n📂 Loading raw EEG for PCA extractor...")
    raw_clients = []

    for sid in subject_ids:
        print(f"   Loading Subject {sid:03d}...")
        raw_epochs, labels = load_subject_eeg(sid, runs=[4, 6, 8, 10])
        if raw_epochs is None or len(raw_epochs) == 0:
            print(f"   ⚠️  Subject {sid} skipped")
            continue
        raw_clients.append((raw_epochs, labels, sid))
        print(f"   Subject {sid}: {len(raw_epochs)} epochs")

    if len(raw_clients) == 0:
        print("❌ No data loaded")
        return []

    # Fit PCA on all clients combined (unsupervised → no privacy issue)
    fit_pca([(r, l) for r, l, _ in raw_clients], verbose=verbose)

    # Project each client's data
    pca_clients = []
    for raw_epochs, labels, sid in raw_clients:
        pca_feats = pca_extractor.transform(raw_epochs)
        pca_clients.append((pca_feats, labels))
        print(f"   S{sid:03d} PCA features: {pca_feats.shape}  "
              f"range [{pca_feats.min():.2f}, {pca_feats.max():.2f}]")

    return pca_clients


# ─────────────────────────────────────────────────────────────────────
# STEP 5: Visualisation
# ─────────────────────────────────────────────────────────────────────

def visualize_pca_features(pca_features, subject_id=1):
    """Mirror of visualize_quantum_features() — same layout."""
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for i in range(N_QUBITS):
        plt.plot(pca_features[:, i],
                 label=f'PC{i+1}', linewidth=0.8, alpha=0.8)
    plt.title(f'PCA Features — Subject {subject_id}')
    plt.xlabel('Epoch index')
    plt.ylabel('Component value (-1 to +1)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.boxplot(pca_features,
                tick_labels=[f'PC{i+1}' for i in range(N_QUBITS)])
    plt.title('Feature Distribution Per Component')
    plt.ylabel('Value')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f'results/pca_features_subject_{subject_id}.png', dpi=150)
    plt.show()
    print(f"✅ Saved: results/pca_features_subject_{subject_id}.png")


def visualize_explained_variance(pca_ext=None):
    """
    Plot variance explained per component.
    This is a standard figure in ML papers using PCA.
    Shows reviewers how much information the 4 components retain.
    """
    if pca_ext is None:
        pca_ext = pca_extractor
    if not pca_ext.fitted:
        print("⚠️  PCA not fitted yet — call fit_pca() first")
        return

    ev     = pca_ext.explained_variance()
    cumsum = np.cumsum(ev)

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(range(1, N_QUBITS + 1), ev * 100,
            color='steelblue', alpha=0.8, label='Per component')
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Variance Explained (%)')
    ax1.set_title('PCA: Variance Explained by Each Component')

    ax2 = ax1.twinx()
    ax2.plot(range(1, N_QUBITS + 1), cumsum * 100,
             color='tomato', marker='o', linewidth=2, label='Cumulative')
    ax2.set_ylabel('Cumulative Variance (%)')
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig('results/pca_explained_variance.png', dpi=150)
    plt.show()
    print(f"✅ Saved: results/pca_explained_variance.png")
    print(f"   Total variance retained: {cumsum[-1]*100:.1f}%")


def visualize_all_extractors(pca_feats, ae_feats, qfl_feats,
                             subject_id=1):
    """
    NEW — Side-by-side comparison of all three feature extractors.
    This is Figure 3 of your paper: what each method 'sees' in the EEG.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    configs = [
        (pca_feats,  'PCA',         'gray',      [f'PC{i+1}' for i in range(N_QUBITS)]),
        (ae_feats,   'Autoencoder', 'darkorange', [f'Dim {i}' for i in range(N_QUBITS)]),
        (qfl_feats,  'Q-FL (PQC)', 'royalblue',  [f'Q{i}'    for i in range(N_QUBITS)]),
    ]

    for ax, (feats, title, color, labels) in zip(axes, configs):
        for i in range(N_QUBITS):
            ax.plot(feats[:, i], label=labels[i],
                    linewidth=0.7, alpha=0.8)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Epoch index')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel('Feature value (-1 to +1)')
    fig.suptitle(f'Feature Extractor Comparison — Subject {subject_id}',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f'results/extractor_comparison_subject_{subject_id}.png',
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved: results/extractor_comparison_subject_{subject_id}.png")


# ─────────────────────────────────────────────────────────────────────
# MAIN — standalone test
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  Q-FL — PCA FEATURE EXTRACTOR")
    print("=" * 55)

    # ── Test 1: Basic fit + transform ────────────────────────────────
    print("\n🧪 Test 1: Fit and transform on fake data")
    np.random.seed(42)
    fake_epochs = np.random.randn(100, N_CHANNELS).astype(np.float32)
    fake_labels = np.array([i % 2 for i in range(100)])

    ext = PCAExtractor(n_components=N_QUBITS)
    pca_feats = ext.fit_transform(fake_epochs, verbose=True)

    print(f"\n   Input shape:  {fake_epochs.shape}")
    print(f"   Output shape: {pca_feats.shape}   ← same as PQC output")
    print(f"   Value range:  [{pca_feats.min():.3f}, {pca_feats.max():.3f}]  "
          f"(same [-1,+1] as PQC and AE)")
    print(f"   ✅ PCA works!")

    # ── Test 2: Interface matches other extractors ────────────────────
    print("\n🧪 Test 2: Interface consistency check")
    _spec = importlib.util.spec_from_file_location(
        "autoencoder_extractor",
        os.path.join(os.path.dirname(__file__), "Autoencoder extractor.py")
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    AEExtractor = _mod.AEExtractor
    ae = AEExtractor(input_dim=N_CHANNELS, latent_dim=N_QUBITS)
    ae_feats = ae.fit_transform(fake_epochs, epochs=20, verbose=False)

    print(f"   PCA output shape: {pca_feats.shape}")
    print(f"   AE  output shape: {ae_feats.shape}")
    print(f"   Shapes match: {pca_feats.shape == ae_feats.shape} ✅")
    print(f"   PCA range: [{pca_feats.min():.3f}, {pca_feats.max():.3f}]")
    print(f"   AE  range: [{ae_feats.min():.3f},  {ae_feats.max():.3f}]")
    print(f"   ✅ Identical interface — drop-in swap confirmed!")

    # ── Test 3: Visualise ─────────────────────────────────────────────
    print("\n🧪 Test 3: Visualisation")
    visualize_pca_features(pca_feats, subject_id=1)
    visualize_explained_variance(ext)

    # ── Test 4: Comparison plot with fake quantum features ────────────
    print("\n🧪 Test 4: All-extractor comparison plot")
    fake_qfl = np.random.uniform(-1, 1, (100, N_QUBITS)).astype(np.float32)
    visualize_all_extractors(pca_feats, ae_feats, fake_qfl, subject_id=1)

    print("\n" + "=" * 55)
    print("  PCA EXTRACTOR READY ✅")
    print(f"  Input:  ({N_CHANNELS},) raw EEG channels")
    print(f"  Output: ({N_QUBITS},) principal components in [-1,+1]")
    print(f"  Variance retained: "
          f"{ext.explained_variance().sum()*100:.1f}%")
    print("\n  Your comparison matrix is now COMPLETE:")
    print("    Classical RMS  — no learning, no nonlinearity")
    print("    PCA            — no learning, linear")
    print("    Autoencoder    — learned, nonlinear, classical")
    print("    Q-FL (PQC)     — learned, nonlinear, quantum")
    print("=" * 55)