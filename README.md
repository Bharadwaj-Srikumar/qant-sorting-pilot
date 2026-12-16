# Hybrid photonic sorting — thesis evaluation

This repository compares **Bitonic sorting** and **full-matrix rank sorting**
under a declared Gaussian comparison-noise and quantization model. It contains
the implementation and evidence needed to review that comparison.

The scope follows the thesis questions: establish reliable algorithm mappings,
measure numerical limits, distinguish optical arithmetic from electronic control,
and express unknown hardware costs parametrically. Q.ANT is the reference
platform. The official CPU SDK establishes software integration; there are no
physical NPU measurements or claims of a hardware speed or energy advantage.

Read [Documentation.md](Documentation.md) for the code guide, mathematical model,
hardware mapping and recorded results.

## Run the photonic sorting evaluation

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m qant_sorting.run
python -m qant_sorting.quality --results-dir results/simulation/reproduced
python -m qant_sorting.resources
```

The main experiment uses the fixed corpus in `data/inputs.npz`: 24 datasets,
1,000 arrays each, six noise levels and two sorters. It produces **288 cases and
288,000 complete sorting runs**. Both algorithms use the same comparison model;
the rank sorter evaluates all N² directed cells, including noisy self-comparisons.
No invalid output is repaired by a digital sorter.

The quality command scores the saved record orders. It retains **validity,
correctness, stability, Kendall's tau, inversions and Recall@k / Top-k**, including
both stable-record and tie-neutral recall. Conditional quality is undefined for
invalid outputs; a separately named recall measure assigns those failures zero
utility. See the [method and noise model](Documentation.md#2-method-and-noise-model)
for definitions and denominators.

The input and noise generators use seed **20261231**. Run
`python generate_inputs.py` to regenerate the corpus in `data/inputs_rebuilt.npz`
and check its SHA-256 against the retained archive. The generator preserves both
files if a previous check already exists.

Each command writes to a `reproduced/` subdirectory of its own result folder
and refuses to overwrite an existing output. Use `--output-dir` to choose
another destination. The main command's `--batch-size` changes memory use while
preserving each trial's noise stream. By default, `python -m qant_sorting.quality`
scores the retained simulation. The explicit `--results-dir` above scores
the newly simulated orders.

## Code structure and thematic separation

The experiment implementation is in `qant_sorting/` and covers the photonic evaluation and two digital
benchmarks. Each module contains its execution logic and the validation needed for
its inputs and results.

### A. Photonic sorting evaluation

This is the main research path: **inputs → noisy comparisons → sorting → quality
metrics → Q.ANT software mapping/resource accounting**.

| Order | File | Purpose |
|---|---|---|
| 1 | [precision.py](qant_sorting/precision.py) and [comparison.py](qant_sorting/comparison.py) | Validate keys; normalize differences; add noise; round and clip |
| 2 | [sorters.py](qant_sorting/sorters.py) | Bitonic layers, full rank matrix and record placement |
| 3 | [evaluation.py](qant_sorting/evaluation.py) | Validity, correctness, stability, confidence intervals and ranking metrics |
| 4 | [run.py](qant_sorting/run.py) | Main experiment settings, execution and saved outputs |
| 5 | [quality.py](qant_sorting/quality.py) | Calculate detailed metrics from saved sorting outputs |
| 6 | [sdk.py](qant_sorting/sdk.py) | Map differences to the official Q.ANT CPU SDK and evaluate both sorters |
| 7 | [resources.py](qant_sorting/resources.py) | Count operations, submissions and logical data movement |

The setup helper [install_sdk.py](qant_sorting/install_sdk.py) installs the
bundled Q.ANT SDK. It supports the software-integration check and is not part of
the sorting algorithm itself.

### B. Digital CPU reference baseline

[cpu_baseline.py](qant_sorting/cpu_baseline.py) provides a conventional digital
reference for the same complete stable-sorting task. It uses NumPy only and does
not call the photonic noise model, Q.ANT SDK or hybrid mappings.

The timed operation is simply:

```python
indices = np.argsort(data, axis=-1, kind="stable")
values = np.take_along_axis(data, indices, axis=-1)
```

The benchmark verifies the fixed thesis input archive, checks correctness and
stable ties once, then measures the same 24 datasets for `uint8` and `int64`
with batch sizes 1, 10, 100 and 1,000. Each configuration uses two warm-ups,
automatic timing calibration to about 15 ms, and nine measured repetitions.
Results are reported as median runtime, relative IQR and throughput.

Run it with:

```bash
python -m qant_sorting.cpu_baseline
```

A new run writes `summary.csv`, `samples.csv`, `validation.json` and `metadata.json`
to `results/cpu/reproduced/`. The [retained CPU run](results/cpu/) reports
192 configurations and 1,728 timing samples on the seed-20261231 corpus.
CPU timings depend on the machine and its load.

### C. Digital GPU reference baseline

[gpu_baseline.py](qant_sorting/gpu_baseline.py) benchmarks Bitonic and rank
sorting in PyTorch on the first 32 distinct 8-bit lists of length 256.
It repeats the same inputs to measure batches of 32, 256 and 2,048 lists.
The CPU self-test needs PyTorch. Physical measurements also require a CUDA
build, a compatible NVIDIA driver, NVML and the target RTX 4070.

```bash
python -m qant_sorting.gpu_baseline --self-test
python -m qant_sorting.gpu_baseline
```

The [GPU protocol](results/gpu/README.md) explains the setup, timing, power
integration and four exports. No physical GPU readings are included.

## Q.ANT mapping

The pinned SDK and its licenses are included so that the linear mapping can be
reproduced. The setup above installs all shared Python dependencies from the
single `requirements.txt`. Add the bundled SDK wheel in the same Python 3.12
virtual environment:

```bash
python -m qant_sorting.install_sdk --no-deps
python -m qant_sorting.sdk
```

This checks every 4-/8-bit key pair and both sorters on the saved inputs, writing
`sdk_` files to `results/sdk/reproduced/`. The differences are calculated by `linear_fprop`;
decisions, bias, sums and record routing remain on the host. The SDK run has no
added Gaussian noise or extra fixed-point quantizer. See
[hardware mapping and resource costs](Documentation.md#3-hardware-mapping-and-resource-costs)
for the source-audited nonlinearity boundary, resource formulas and unresolved
physical parameters.

## Evidence included for review

| Folder | Retained evidence |
|---|---|
| [quality](results/quality/) | 288 summaries, 984 Recall@k rows and 48,951 key-distance rows |
| [resources](results/resources/) | 16 resource counts and 36 capacity scenarios |
| [sdk](results/sdk/) | 65,792 pair checks and 48,000 stable full sorts on the Q.ANT CPU backend |
| [simulation](results/simulation/) | Accuracy, record IDs, flags and metadata for 288,000 sorting trials |
| [cpu](results/cpu/) | CPU validation, raw timing samples, summaries and environment |
| [gpu](results/gpu/) | Measurement instructions and output definitions for the RTX 4070 |

The [results section](Documentation.md#4-results) summarizes this run. The
[active input archive](data/inputs.npz) is shared by the benchmarks.
The current evaluation uses seed `20261231`. The [previous input corpus](data/inputs_20260930.npz)
is retained for reference. Its [archived results](https://github.com/Bharadwaj-Srikumar/qant-sorting-pilot/tree/9bd633b4cd38a9f07f482c4e118f6513e133da78/results)
and [original implementation](https://github.com/Bharadwaj-Srikumar/qant-sorting-pilot/tree/037f5824e2618456ebb33c5ccdcd2bae0279770b)
remain available in Git history.

The main evaluation checks comparison counts and all noiseless outputs.
The quality analysis independently verifies the saved orders and counts.
The [vendor folder](vendor/) contains the SDK archive and license notices.
