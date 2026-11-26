# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python verify_manifest.py`.
4. Run `python run.py --keep ../twm-induct-e34-repro demo` to retain outputs and compare them against [archived results](research/E34/RESULTS/E34_METRICS.json). The direct native demo command is `python CODE/e34_n2_rollout.py`.

## Training or calibration

The native algorithm fits the two CART estimators per world. No shared E34 parameters are trained.

[original guide](research/E34/README_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
