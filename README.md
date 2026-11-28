# SR-DRO for surface-code decoding

Experiments for code distances 3, 5, 19 and 101. CPU execution; no external datasets or pretrained models required.

## 1. Setup

Extract the ZIP, then run:

```bash
cd srdro_surface_d3_d5_d19_d101
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

## 2. Check installation

```bash
(cd residual_neural_decoder && python -m pytest -q tests)
(cd exact_probability_decoder && python -m pytest -q tests)
(cd local_factor_graph_decoder && python -m pytest -q test_local.py)
```

## 3. Run experiments

One seed per configuration (quick verification):

```bash
python run_selected.py --workers 4 --seed-count 1 --out validation
python summarize_selected.py --out validation
```

All configured seeds:

```bash
python run_selected.py --workers 4 --out full_run
python summarize_selected.py --out full_run
```

To run only selected configurations, add `--groups` followed by any of these identifiers:

| Group | Distance |
|---|---:|
| `older3` | 3 |
| `exact_A`, `exact_B` | 3, 5 |
| `local19_A`, `local19_B` | 19 |
| `local101_C` | 101 |

For example:

```bash
python run_selected.py --workers 4 --groups local19_A local101_C --out large_run
python summarize_selected.py --out large_run
```

Adjust `--workers` to available CPU and memory. Add `--resume` to continue an interrupted run with the same settings and output directory; use a new directory for a fresh run.

## 4. Outputs

The selected output directory contains `per_seed.csv`, `summary.csv`, and `strongest_kl_comparisons.csv` (when paired seeds are available), plus individual run files and logs. LER is reported as a percentage. Use multiple seeds for confidence intervals.

The experiments use Z-only code-capacity noise with perfect measurements. Noise configurations and decoder architectures differ across distances; compare methods within each configuration.
