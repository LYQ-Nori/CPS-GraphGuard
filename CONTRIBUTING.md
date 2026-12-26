# Contributing

Please open an issue for a research question or a reproducible bug. Include
the relevant command, seed, package versions and expected behavior. Remove
local paths, personal information and credentials from logs.

## Local checks

Use Python 3.11 or newer in a virtual environment.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m cps_graphguard.benchmark
```

## Research changes

- Keep one score per time step. Higher values should indicate greater risk.
- Learn preprocessing and model parameters from training data alone. Keep
  calibration separate and reserve test labels for final evaluation.
- Add a deterministic test for a new detector or fault type. Document the
  assumptions and failure modes.
- Keep exploratory runs in `outputs/`. When refreshing a published benchmark,
  include the command, environment metadata, per-step scores and figures.
- Use synthetic examples or data that you have permission to redistribute.

Submit a focused pull request with the checks you ran. Report performance
regressions and negative results alongside improvements.
