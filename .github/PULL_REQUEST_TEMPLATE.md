## What does this change?

## Checklist

- [ ] `ruff check .`, `ruff format --check .` and `mypy` pass (or `pre-commit run --all-files`)
- [ ] `pytest --cov` passes and coverage stays at or above 80 %
- [ ] Preprocessing, threshold and weights are unchanged, or the change is explained and
      `python scripts/benchmark.py --amos <folder> --check` still passes
- [ ] No patient data, scans or data archives are added (only the 6 AMOS example slices are allowed)
- [ ] README / MODEL_CARD / CHANGELOG updated if behaviour or numbers change
