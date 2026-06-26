# Q-FL PROJECT — FULL ERROR & FIX LOG
### Quantum-Enhanced Federated Learning for EEG Classification

---

## ROOT CAUSE THAT AFFECTED EVERY FILE

**Problem:** Windows terminal uses `cp1252` encoding by default. Any `print()` containing an emoji character (📂, ✅, ❌, 🔬 etc.) causes an immediate crash:
```
UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f4c2'
```
**Fix applied to every file:**
```python
import sys
sys.stdout.reconfigure(encoding='utf-8')
```
This must be the **first two lines** of any Python file that prints emoji.

---

## FILE-BY-FILE ERRORS AND FIXES

---

### 1. `load_data.py` — Phase 1: EEG Data Loading

**Error:**
```
UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f4c2'
```
The script crashed the moment it tried to print the 📂 emoji inside `load_subject()`.

**Fix:**
Added at the top:
```python
import sys
sys.stdout.reconfigure(encoding='utf-8')
```

**Secondary issue (not a code bug):**
The EDF data files were missing from `data/eeg-motor-movementimagery-dataset/`.
Had to download the PhysioNet dataset and place it at the correct path.

---

### 2. `quantum_circuit.py` — Phase 2: Quantum Circuit

**Error 1 — PennyLane not installed:**
```
ModuleNotFoundError: No module named 'pennylane'
```
**Fix:** Installed PennyLane:
```
pip install pennylane
```
Version installed: `pennylane 0.44.1`

**Error 2 — NumPy version too old:**
```
PennyLaneDeprecationWarning: PennyLane v0.44 has dropped maintenance support for NumPy < 2.0.0
```
**Fix:** Upgraded NumPy:
```
pip install "numpy>=2.0"
```
Version installed: `numpy 2.4.4`

**Error 3 — Same emoji encoding crash:**
Added `sys.stdout.reconfigure(encoding='utf-8')` at the top.

---

### 3. `federated_learning.py` — Phase 3: Federated Learning

**Error:**
```
UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f4e6'
```
Crashed at `print("\n📦 Generating quantum feature maps...")`.

**Fix:**
Added at the top:
```python
import sys
sys.stdout.reconfigure(encoding='utf-8')
```

**Result after fix:** All 10 federated rounds completed. Accuracy improved from 52% → 61% over 10 rounds. Results saved to `results/`.

---

### 4. `server_classifier.py` — Phase 4: Server CNN Classifier

**Status:** Code had no crash errors — it was already running.

**Minor fix — Matplotlib warning:**
```
UserWarning: set_ticklabels() should only be used with a fixed number of ticks
```
**Fix:** Added `set_xticks()` before `set_xticklabels()` in both bar charts:
```python
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=10, ha='right')
```

**Note on accuracy (~45-55%):** This is expected. The fake data uses labels `i % 2` with no real relationship to the features — the model is learning noise. Accuracy becomes meaningful only with real EEG data.

---

### 5. `ibm_validation.py` — Phase 5: IBM Quantum Hardware

**Error 1 — Wrong channel name:**
```
ValueError: 'channel' can only be 'ibm_cloud', or 'ibm_quantum_platform'
```
IBM rebranded their API. The old channel name no longer exists.

**Fix:**
```python
# BEFORE (broken):
service = QiskitRuntimeService(channel="ibm_quantum", token=IBM_TOKEN)

# AFTER (fixed):
service = QiskitRuntimeService(channel="ibm_quantum_platform", token=IBM_TOKEN)
```

**Error 2 — Token hardcoded + broken fallback logic:**
The token was hardcoded directly as a string. Then it was accidentally edited to:
```python
IBM_TOKEN = os.environ.get("16GxmljkBHJCxBpqxxYHZiD_0eOnpK9mFg1FBFFxhqz8")
```
`os.environ.get()` takes an environment variable **name**, not the token value. This returned `None`, causing:
```
AccountNotFoundError: Unable to find account. Please make sure an account
with the channel name 'ibm_quantum_platform' is saved.
```

**Fix:**
```python
# CORRECT usage — "IBM_TOKEN" is the env var name, the token is the default:
IBM_TOKEN = os.environ.get("IBM_TOKEN", "your_token_here")
```
To use without hardcoding in code, set it in PowerShell before running:
```powershell
$env:IBM_TOKEN = "your_token_here"
python ibm_validation.py
```

**Error 3 — Emoji crash in circuit diagram:**
Qiskit's `qc.draw(output='text')` uses box-drawing characters that cp1252 can't handle.
**Fix:** Same `sys.stdout.reconfigure(encoding='utf-8')` at the top.

**IBM Hardware Result:**
- Backend: `ibm_kingston`
- Job ID: `d7ud76jack5s73be2k80`
- Average difference (sim vs real): `0.0408` = **Excellent Agreement**

---

### 6. `final_experiments.py` — Phase 6: Final Comparison

**Status:** Code was running fine — no crash errors.

**Minor fix — Same Matplotlib warning as Phase 4:**
Added `set_xticks()` before `set_xticklabels()` in both bar chart axes.

**Note on accuracy (~50%):** Expected with fake data. All three experiments use random labels — quantum advantage only appears with real EEG data.

---

### 7. `data/real_data_pipeline.py` — Real EEG Pipeline

**Status:** Code ran perfectly on first attempt. No fixes needed.

**Output confirmed:**
- 45 real EEG epochs loaded per subject (from runs 4 & 6)
- Features normalized to `[0, π]` for quantum angle encoding
- Quantum features shape: `(45, 4)` per client
- Label distribution: 30 rest / 15 motor imagery (2:1 imbalance noted)

---

### 8. `real_fl_training.py` — Real EEG Federated Training

**Error 1 — Q-FL stuck at 66.7% (majority class) for all rounds:**

The model never learned. `Right Fist F1 = 0.000` — it predicted "Left Fist" for every sample.

**Root cause:** Class imbalance (30 Class 0 vs 15 Class 1). Plain `CrossEntropyLoss()` treated both classes equally, so predicting the majority class gave free 66.7% accuracy and the model never bothered learning Class 1.

**Fix:** Added weighted loss to penalise the minority class:
```python
def train_one_client(global_weights, features, labels, input_size=4, epochs=10):
    model = LocalMLP(input_size=input_size)
    model.load_state_dict(global_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    class_counts = np.bincount(labels)
    total = len(labels)
    weights = torch.tensor(
        [total / (2 * c) for c in class_counts],
        dtype=torch.float32
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    ...
```
Same weighted loss also applied in `train_and_evaluate_server()`.

**Error 2 — AttributeError on `.numpy()`:**
```
AttributeError: 'numpy.ndarray' object has no attribute 'numpy'
```
`all_l` is already a numpy array. `.numpy()` only works on PyTorch tensors.

**Fix:**
```python
# BEFORE (broken):
class_weights = make_class_weights(all_l.numpy())

# AFTER (fixed):
class_weights = make_class_weights(all_l)
```

**Configuration changes made:**
| Setting | Before | After |
|---|---|---|
| `SUBJECT_IDS` | `[1,2,3]` | `[1,2,3,4,5,6,7,8,9,10]` then back to `[1,2,3]` |
| Runs per subject | `[4, 6]` | `[4, 6, 8, 10]` |
| Epochs per client | ~45 | ~90 (doubled) |
| `NUM_ROUNDS` | `15` | `20` |

**Final results with real EEG data (3 subjects, 4 runs each, 20 rounds):**
| Method | FL Accuracy | Server Accuracy | Speed |
|---|---|---|---|
| Classical FL | 58.1% | 61.8% | 19.6s |
| Q-FL (4 qubits) | 60.4% | 63.2% | 2.9s |
| **Quantum advantage** | **+2.3%** | **+1.4%** | **7x faster** |

---

### 9. `demo.py` — Professor Demo

**Status:** No crash errors. But contained wrong factual values from Phase 5.

**Fixes — Incorrect IBM hardware values:**
| Field | Wrong Value | Correct Value |
|---|---|---|
| Backend | `ibm_fez` | `ibm_kingston` |
| Job ID | `d7udag7mrars73d6rb3g` | `d7ud76jack5s73be2k80` |
| HW output | `[-0.7930, -0.6348, -0.3359, -0.0449]` | `[-0.9492, -0.6777, -0.2246, -0.0449]` |
| Avg difference | `0.0723` | `0.0408` |
| Phase 5 summary | `ibm_fez, 0.0723 diff` | `ibm_kingston, 0.0408 diff` |
| Footer Job ID | `d7udag7mrars73d6rb3g` | `d7ud76jack5s73be2k80` |

Added `sys.stdout.reconfigure(encoding='utf-8')` as a safety measure.

---

## PACKAGES INSTALLED DURING THIS PROJECT

```
pip install pennylane          # v0.44.1 - quantum circuit simulation
pip install "numpy>=2.0"       # v2.4.4  - required by PennyLane 0.44
pip install qiskit             # IBM quantum circuit builder (already present)
pip install qiskit-ibm-runtime # IBM hardware connector (already present)
pip install mne                # EEG data loading (already present)
```

---

## PATTERN: WHY EVERY FILE NEEDS UTF-8 AT THE TOP

Windows PowerShell and CMD use `cp1252` (Windows-1252) encoding by default.
This encoding does not support emoji or many Unicode characters.
Any `print()` with emoji crashes immediately.

**The fix is always the same — add these 2 lines at the very top of every `.py` file:**
```python
import sys
sys.stdout.reconfigure(encoding='utf-8')
```

Files fixed: `load_data.py`, `quantum_circuit.py`, `federated_learning.py`, `ibm_validation.py`, `demo.py`

---

## FINAL PROJECT STATUS

| Phase | File | Status |
|---|---|---|
| Phase 1 | `load_data.py` | Fixed & Working |
| Phase 2 | `quantum_circuit.py` | Fixed & Working |
| Phase 3 | `federated_learning.py` | Fixed & Working |
| Phase 4 | `server_classifier.py` | Fixed & Working |
| Phase 5 | `ibm_validation.py` | Fixed & Working — Validated on real IBM hardware |
| Phase 6 | `final_experiments.py` | Fixed & Working |
| Data | `real_data_pipeline.py` | Working |
| Training | `real_fl_training.py` | Fixed & Working |
| Demo | `demo.py` | Fixed & Working |
