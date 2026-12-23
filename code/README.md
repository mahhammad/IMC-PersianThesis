# IMC research code

Install the shared importable package:

```bash
python -m pip install -r code/requirements-repro.txt
python -m pip install --no-deps -e code
python -m unittest discover -s code/tests -v
```

The reproducibility environment uses Python 3.12 and pinned NumPy.
Reusable code lives in `src/imc`; experiment scripts import it and never
import other experiments. Experiment-specific settings and output contracts
are documented under `experiments/`. Each experiment has its own runnable
entry point and GitHub Actions workflow. Large generated outputs are
workflow artifacts, not tracked source code.

Available experiments:

- [E00 — Synthetic reference data](experiments/e00_synthetic_data/README.md)
- [E01 — One-step transition convergence](experiments/e01_transition_convergence/README.md)

Both workflows reuse the same test, execution, asset-checking, and artifact-upload workflow.
