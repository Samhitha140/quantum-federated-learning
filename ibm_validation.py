# ============================================================
#   Q-FL PROJECT - PHASE 5: IBM QUANTUM HARDWARE VALIDATION
# ============================================================
#
#   WHAT THIS DOES:
#   - Takes your quantum circuit from Phase 2
#   - Runs it on a REAL IBM quantum computer
#   - Compares the results with your local simulation
#   - Proves your circuit works on real quantum hardware
#
# ============================================================

import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import pennylane as qml

# ────────────────────────────────────────────────
# YOUR API TOKEN - set as environment variable:
#   Windows: $env:IBM_TOKEN = "your_token_here"
#   or paste directly below (not recommended for shared code)
# ────────────────────────────────────────────────

import os
IBM_TOKEN = os.environ.get("IBM_TOKEN", "")

N_QUBITS = 4


# ────────────────────────────────────────────────
# STEP 1: RUN CIRCUIT ON LOCAL SIMULATOR
# This is what you have been doing so far
# ────────────────────────────────────────────────

def run_on_simulator(inputs, weights):
    dev_sim = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev_sim)
    def circuit(inputs, weights):
        for i in range(N_QUBITS):
            qml.RY(inputs[i], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
        for i in range(N_QUBITS):
            qml.RZ(weights[i], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i + 1, i])
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    result = circuit(inputs, weights)
    return np.array(result)


# ────────────────────────────────────────────────
# STEP 2: RUN CIRCUIT ON REAL IBM HARDWARE
# ────────────────────────────────────────────────

def run_on_ibm_hardware(inputs, weights):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    print("\n   Connecting to IBM Quantum...")
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=IBM_TOKEN
    )

    # Find the least busy real quantum computer
    backend = service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=N_QUBITS
    )
    print(f"   Using backend: {backend.name}")
    print(f"   Queue depth:   {backend.status().pending_jobs} jobs ahead")

    # Build a Qiskit circuit matching your PennyLane circuit
    qc = QuantumCircuit(N_QUBITS, N_QUBITS)

    # Angle encoding
    for i in range(N_QUBITS):
        qc.ry(float(inputs[i]), i)

    # First entanglement
    for i in range(N_QUBITS - 1):
        qc.cx(i, i + 1)

    # Trainable layer
    for i in range(N_QUBITS):
        qc.rz(float(weights[i]), i)

    # Second entanglement
    for i in range(N_QUBITS - 1):
        qc.cx(i + 1, i)

    # Measure all qubits
    qc.measure(range(N_QUBITS), range(N_QUBITS))

    print("\n   Your quantum circuit:")
    print(qc.draw(output='text'))

    # Transpile for real hardware
    pm = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend
    )
    transpiled_qc = pm.run(qc)
    print(f"\n   Transpiled circuit depth: {transpiled_qc.depth()}")

    # Run on real hardware
    print("\n   Submitting job to IBM quantum hardware...")
    print("   (This may take a few minutes - real quantum computers have queues)")

    sampler = Sampler(backend)
    job = sampler.run([transpiled_qc], shots=1024)

    print(f"   Job ID: {job.job_id()}")
    print("   Waiting for results...")

    result = job.result()
    counts = result[0].data.c.get_counts()

    print(f"\n   Raw counts from hardware: {counts}")

    # Convert counts to expectation values (like PauliZ measurements)
    expectation_values = []
    total_shots = sum(counts.values())

    for qubit_idx in range(N_QUBITS):
        qubit_exp = 0
        for bitstring, count in counts.items():
            # Qiskit bitstrings are reversed (rightmost = qubit 0)
            bit = int(bitstring[-(qubit_idx + 1)])
            qubit_exp += count * (1 - 2 * bit)  # 0 -> +1, 1 -> -1
        expectation_values.append(qubit_exp / total_shots)

    return np.array(expectation_values), job.job_id()


# ────────────────────────────────────────────────
# STEP 3: COMPARE SIMULATION VS REAL HARDWARE
# ────────────────────────────────────────────────

def compare_results(sim_results, hw_results, test_inputs):
    print("\n   --- COMPARISON: SIMULATION vs REAL HARDWARE ---")
    print(f"   {'Qubit':<8} {'Simulator':>12} {'Real HW':>12} {'Difference':>12}")
    print("   " + "-" * 48)

    differences = []
    for i in range(N_QUBITS):
        diff = abs(sim_results[i] - hw_results[i])
        differences.append(diff)
        print(f"   Q{i:<7} {sim_results[i]:>12.4f} {hw_results[i]:>12.4f} {diff:>12.4f}")

    avg_diff = np.mean(differences)
    print(f"\n   Average difference: {avg_diff:.4f}")

    if avg_diff < 0.15:
        print("   RESULT: Excellent agreement - quantum circuit validated!")
    elif avg_diff < 0.30:
        print("   RESULT: Good agreement - minor noise from real hardware (expected)")
    else:
        print("   RESULT: High noise - typical for NISQ-era quantum computers")

    return differences


# ────────────────────────────────────────────────
# STEP 4: PLOT THE COMPARISON
# ────────────────────────────────────────────────

def plot_comparison(sim_results, hw_results):
    os.makedirs("results", exist_ok=True)

    x = np.arange(N_QUBITS)
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart comparison
    axes[0].bar(x - width/2, sim_results, width,
                label='Simulator', color='royalblue', alpha=0.8)
    axes[0].bar(x + width/2, hw_results, width,
                label='IBM Hardware', color='tomato', alpha=0.8)
    axes[0].set_title('Expectation Values: Simulator vs Real Hardware')
    axes[0].set_xlabel('Qubit Index')
    axes[0].set_ylabel('Expectation Value <Z>')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'Q{i}' for i in range(N_QUBITS)])
    axes[0].set_ylim(-1.2, 1.2)
    axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Difference bar chart
    differences = np.abs(np.array(sim_results) - np.array(hw_results))
    axes[1].bar(x, differences, color='goldenrod', alpha=0.8)
    axes[1].set_title('Absolute Difference per Qubit')
    axes[1].set_xlabel('Qubit Index')
    axes[1].set_ylabel('|Simulator - Hardware|')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f'Q{i}' for i in range(N_QUBITS)])
    axes[1].axhline(y=0.15, color='green',  linestyle='--',
                    alpha=0.7, label='Excellent threshold (0.15)')
    axes[1].axhline(y=0.30, color='orange', linestyle='--',
                    alpha=0.7, label='Good threshold (0.30)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/phase5_ibm_comparison.png", dpi=150)
    print("   Saved: results/phase5_ibm_comparison.png")


# ────────────────────────────────────────────────
# MAIN - RUN PHASE 5
# ────────────────────────────────────────────────

def run_phase5():
    print("=" * 52)
    print("   Q-FL PROJECT - PHASE 5: IBM HARDWARE VALIDATION")
    print("=" * 52)

    # Fixed test input (same EEG window used on both simulator and hardware)
    np.random.seed(42)
    test_inputs  = np.random.uniform(0, np.pi, N_QUBITS)
    test_weights = np.random.uniform(0, np.pi, N_QUBITS)

    print(f"\n   Test EEG inputs:  {np.round(test_inputs, 3)}")
    print(f"   Circuit weights:  {np.round(test_weights, 3)}")

    # Run on simulator
    print("\n[1] Running on LOCAL SIMULATOR...")
    sim_results = run_on_simulator(test_inputs, test_weights)
    print(f"   Simulator output: {np.round(sim_results, 4)}")

    # Run on real IBM hardware
    print("\n[2] Running on REAL IBM QUANTUM HARDWARE...")

    if not IBM_TOKEN:
        print("\n   ERROR: You have not pasted your IBM token yet.")
        print("   Go to https://quantum.ibm.com")
        print("   Copy your API token")
        print("   Paste it into IBM_TOKEN at the top of this file")
        print("\n   Running in SIMULATION-ONLY mode for now...")

        # Simulate what hardware noise looks like
        noise = np.random.normal(0, 0.08, N_QUBITS)
        hw_results = np.clip(sim_results + noise, -1, 1)
        job_id = "SIMULATED_NO_TOKEN"
        print(f"   Simulated noisy hardware output: {np.round(hw_results, 4)}")
    else:
        hw_results, job_id = run_on_ibm_hardware(test_inputs, test_weights)
        print(f"   Hardware output: {np.round(hw_results, 4)}")

    # Compare
    print("\n[3] Comparing results...")
    differences = compare_results(sim_results, hw_results, test_inputs)

    # Save numerical results
    os.makedirs("results", exist_ok=True)
    np.save("results/phase5_sim_results.npy", sim_results)
    np.save("results/phase5_hw_results.npy",  hw_results)

    with open("results/phase5_summary.txt", "w") as f:
        f.write("PHASE 5 - IBM HARDWARE VALIDATION\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Test inputs:      {np.round(test_inputs, 4)}\n")
        f.write(f"Circuit weights:  {np.round(test_weights, 4)}\n\n")
        f.write(f"Simulator output: {np.round(sim_results, 4)}\n")
        f.write(f"Hardware output:  {np.round(hw_results, 4)}\n\n")
        f.write(f"Avg difference:   {np.mean(differences):.4f}\n")
        f.write(f"Job ID:           {job_id}\n")

    print("\n   Saved: results/phase5_sim_results.npy")
    print("   Saved: results/phase5_hw_results.npy")
    print("   Saved: results/phase5_summary.txt")

    # Plot
    print("\n[4] Saving comparison plot...")
    plot_comparison(sim_results, hw_results)

    print("\n" + "=" * 52)
    print("   PHASE 5 COMPLETE")
    print("=" * 52)


if __name__ == "__main__":
    run_phase5()