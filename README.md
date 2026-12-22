# Automated Hardware-Aware Analysis and Evaluation of Quantum Error-Correction Circuits

Self-contained sandbox repository for my Interdisciplinary Project in an Application Subject.

The primary contributions of this project will be added to [QECirc](https://github.com/qecirc/qecirc-website) and [MQT QECC](https://github.com/munich-quantum-toolkit/qecc), and the final extended report will be included in this repository as well.

# Idea of the Framework

## Motivation

When adapting the classical compiler toolchain to a quantum compiler stack, we encounter the issue that the classical counterpart to quantum error correction (QEC) is not really included in this context, as a classical computer basically assumes non-faulty hardware. As a result, developers, practitioners and scientists need to find a way to embed QEC into the compilation process, which is shown in the image below. In this image, it can be seen that two new interfaces of QEC with the surrounding compiler infrastructure and tools appear.

![Positioning of the Framework](docs/images/positionaef.png)

This framework is located at the lower interface. Improving the communication and collaboration of *hardware-agnostic but error-aware Quantum Error Correction*, and the *hardware-specific but error-agnostic Quantum Compilation* is essential to reduce blind optimization. With blind optimization I mean situations, where QEC people try to optimize their physical circuits using optimization metrics and goals, which are actually completely irrelevant for the hardware. In contrast, a completely valid transformation from the QC perspective could actually destroy certain fault-protecting properties of the circuit, when the purpose of the circuit is considered.

My ***hardware-aware Analysis and Evaluation Framework*** aims to fill this existing gap between QEC and QC, by answering the following question:

> Given a hardware device and a task, how well suited is a given QEC circuit for this task on the hardware?

The answer to such a question is meant to be a quantitative score, which can be used to rank circuits for the same task and hardware to choose the better one. Such an approach can be used inside an automated feedback-loop for optimizing transformations inside the quantum compiler toolchain.

## Structure and Scope

First I want to clarify, what functionality the framework supports. 

The circuits I am looking at ("*physical circuits*", with physical from the perspective of the QEC point of view) are individual QEC gadgets instead of full fault-tolerant implementations of a logical circuit, such as circuits to prepare a certain logical state $\vert \psi \rangle_L$. The supported gadgets are 

- Encoding Circuits,
- Logical-State Preparation Circuits, and
- Syndrome Extraction Circuits.

Thus, the important metrics of these circuits (with respect to their robustness to noise) are logical error rates, rejection rates of the prepared state, and syndrome error rates.


To analyze how well such a circuit runs on a give hardware platform, and to find out, which noise it experiences,  I rely on abstracted hardware and noise models of the following platforms (including certain parameters, which the user can tweak to model the available architecture):

- Trapped Ions
- Neutral Atoms
- Superconducting Qubits

While I am taking much inspiration from the Quantum-Compilation community and which hardware properties they deem important, I am trying to be one abstraction level above the model required to fully compile the circuit down to hardware instructions. Thus, finding fitting hardware models, as well as insightful circuit metrics, was my main task here.

![Data Flow within the Framework](docs/images/dataflow.png)

Above there is a sketch of the data flow inside the framework. In other words, how do I compute the suitability score of a circuit from its QEC meta-information, and the constructed abstract hardware and noise model (using user parameters). 

The suitability analysis is comprised of a efficiency part, which is more aligned with QC, and a robustness part, which is more aligned with QEC. However, a more detailed explanation can be found in the report.

After the necessary metrics are extracted in the analysis, they are combined into a suitability score in the evaluation.

## Design Principles

In everything I did, I tried to honor two principles, to make the framework

- Lightweight (proxy-based analysis), and
- General (compiler- and decoder independent results).

## Validation

I also added several benchmarks, that empirically validate aspects of this framework, namely,

- the validity of my abstraction of the hardware models (*Abstract Execution Accuracy*),
- the validity of my proxy-based analysis of the error rates (*Syndrome Ambiguity Analysis Accuracy*),
- a comparison of different efficiency metrics that I could evaluate statically (*Metric Comparison*)
- a comparison of different methods to truncate the fault enumeration within the SAA (*Truncation Comparison*)
- the validity of my framework End-to-End (*End to End*)

# Repository Structure

The repository is structured as a minimal local benchmark application.

```text
src/
  models/                       # base QECC classes from MQT-QECC
    hardware/                   # abstract hardware models with execution behavior
    noise/                      # noise model mapping of channels to circuit locations
  circuits/                     # definition of a QEC Circuit (stim circuit + meta-data)
  structure/                    # definition of different static circuit representations
  analysis/
    efficiency/                 # static efficiency analysis of the circuit representations
    robustness/                 # dynamic robustness analysis of the noisy circuit
  evaluation/                   # cost functions

tests/                       

benchmarks/                     # validity benchmarks
  ae_accuracy/
  saa_accuracy/
  metric_comparison/
  truncation_comparison/
  end_to_end/

data/                           # benchmark circuits, hardware configurations

results/                        # benchmark outputs (CSV, plots); ignored by git

docs/                       

```

# Usage

In the following there is an example usage of the framework for different example circuits for the Steane code and different hardware configurations which are found in the [data directory](data/). I will probably make short CLI script available in the future. The following example scripts need to be run from the repository root.

(Non-deterministic) State-Preparation Circuits: 
```python
import stim
from src.analysis.analyzer import CircuitAnalyzer
from src.circuits.circuit import QECCircuit
from src.evaluation.evaluator import CircuitEvaluator
from src.models.hardware.superconducting_qubits import SuperconductingQubitsModel

# 1.) pick a state-preparation circuit and extract or collect the necessary meta-data
code_dir = "data/circuits/steane-code"
logicals = [stim.PauliString(s) for s in open(f"{code_dir}/logicals.txt").read().split()]
k = len(logicals) // 2
stim_circuit = stim.Circuit.from_file(f"{code_dir}/zero_non_ft_preparation/steane-code--non-ft-zero-opt.stim")
verification = {i: int(v) for i, v in enumerate(stim_circuit.reference_sample())} # accept a shot only if every measurement gives its noiseless value (empty for non-ft circuits, all 0 for the ft ones)
circuit = QECCircuit(
    circuit=stim_circuit,
    gadget="StatePrep",
    stabilizers=[stim.PauliString(s) for s in open(f"{code_dir}/stabilizers.txt").read().split()],
    logical_operators=list(zip(logicals[:k], logicals[k:])),
    quantum_state="0",
    verification=verification
)

# 2.) pick a hardware platform and noise model
hardware = SuperconductingQubitsModel(
    number_of_qubits=7,
    gate_durations={"SN": 25.0, "EN": 50.0, "MS": 500.0, "HW": 150.0},
    topology={2: 6, 3: 1},
    native_gates={"H", "CX", "M", "R"},
)

# 3.) analyze
analysis_result = CircuitAnalyzer(hardware).analyze(circuit)

# 4.) evaluate
cost = CircuitEvaluator(hardware).evaluate(analysis_result)
print(f"\ncost: {cost}")
```

Encoder Circuits:
```python
# 1.) pick a encoding circuit and extract or collect the necessary meta-data
stabilizers = [stim.PauliString(s) for s in open(f"{code_dir}/stabilizers.txt").read().split()]
stim_circuit = stim.Circuit.from_file(f"{code_dir}/encoding/steane-code--standard-encoding.stim")
tableau = stim.Tableau.from_circuit(stim_circuit, ignore_reset=True)
logical_qubits = [q for q in range(len(tableau)) if all(tableau.x_output(q).commutes(s) and tableau.z_output(q).commutes(s) for s in stabilizers)] # order of the input logical qubits in the circuit
circuit = QECCircuit(
    circuit=stim_circuit,
    gadget="Encoding",
    stabilizers=stabilizers,
    logical_operators=[(tableau.x_output(q), tableau.z_output(q)) for q in logical_qubits],
    logical_qubits=logical_qubits
)

# 2.) pick a hardware platform and noise model
hardware = SuperconductingQubitsModel(
    number_of_qubits=7,
    gate_durations={"SN": 25.0, "EN": 50.0, "MS": 500.0, "HW": 150.0},
    topology={2: 6, 3: 1},
    native_gates={"H", "CX", "M", "R"},
)

# 3.) analyze
analysis_result = CircuitAnalyzer(hardware).analyze(circuit)

# 4.) evaluate
cost = CircuitEvaluator(hardware).evaluate(analysis_result)
print(f"\ncost: {cost}")
```

Syndrome Extraction Circuits:
```python

# 1.) pick a syndrome extraction circuit and extract or collect the necessary meta-data
n = len(stabilizers[0])
stim_circuit = stim.Circuit.from_file(f"{code_dir}/syndrome_extraction/steane-code--alphasyndrome-schedule-bp-osd-on-the-4-8-8-lattice.stim")
inverse = stim.Tableau.from_circuit(stim_circuit, ignore_reset=True, ignore_measurement=True).inverse()
measured = [inverse.x_output(t.value) if gate.name == "MX" else inverse.z_output(t.value) for gate in stim_circuit if stim.gate_data(gate.name).produces_measurements for t in gate.targets_copy()]
circuit = QECCircuit(
    circuit=stim_circuit,
    gadget="Syndrome",
    stabilizers=[p.sign * p[:n] for p in measured],
    logical_operators=list(zip(logicals[:k], logicals[k:])),
    syndrome_measurements=list(range(len(measured))) # measurement i extracts stabilizers[i]
)

# 2.) pick a hardware platform and noise model
hardware = SuperconductingQubitsModel(
    number_of_qubits=stim_circuit.num_qubits,
    gate_durations={"SN": 25.0, "EN": 50.0, "MS": 500.0, "HW": 150.0},
    topology={4: stim_circuit.num_qubits},
    native_gates={"H", "CX", "M", "R"},
)

# 3.) analyze
analysis_result = CircuitAnalyzer(hardware).analyze(circuit)

# 4.) evaluate
cost = CircuitEvaluator(hardware).evaluate(analysis_result)
print(f"\ncost: {cost}")
```

# AI Transparency
I used AI agents to set up the development environment (uv, CI workflows, license etc.), as well as to manage the third-party compilers ([MQT QMAP](https://github.com/munich-quantum-toolkit/qmap), [MQT IonShuttler](https://github.com/munich-quantum-toolkit/ionshuttler), [Bloqade Lanes](https://github.com/QuEraComputing/bloqade-lanes), [Qiskit SABRE](https://github.com/Qiskit/qiskit)) and decoders ([LDPC](https://github.com/quantumgizmos/ldpc), [Tesseract](https://github.com/quantumlib/tesseract-decoder)), and [Stim's](https://github.com/quantumlib/stim) handling of DEMs in my validation benchmarks, primarily to setup, parameterize and handle the library data structures and extract the relevant metrics that I needed for my further processing (NOT ideation or methodology in the usage of these libraries). 
I also generated IO helpers (yaml, csv, matplotlib) and (for now) tests.
Consequently, the generated code is primarily restricted to passages in benchmark helpers such as [compiler setup](benchmarks/_common_reference/architecture_preparation.py), [compiler-data extraction](benchmarks/_common_reference/compilation.py), and [DEM setup](benchmarks/_common_reference/ft_dem_analysis.py); IO helpers for [plotting](benchmarks/_common_reference/plotting.py); and the [decoder setup](src/analysis/quality/_decoder.py).
