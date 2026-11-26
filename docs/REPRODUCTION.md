# Reproduction guide

1. Follow installation in [README](../README.md). CPU only was tested in the release preparation environment.
2. `python verify_integrity.py` checks the byte-level hashes of distributed source artifacts without ML dependencies.
3. `python run.py check` invokes: `python verify_manifest.py` in `research/E34`. Exit code is propagated, including failures.
4. `python run.py --keep ../experiment demo` invokes: `python CODE/e34_n2_rollout.py`. The copied data and output remain in `../experiment`. Consult original README before long runs.
5. Training / extended experiment: `No global training; fit trees per world via CODE/e34_induction.py / Деревья строятся отдельно для мира.`. Execute in a separate copied tree, preserve originals, and read the historical protocol and unlock rules. Do not tune using the released EXAM labels. Bash commands may require Linux/WSL.

## Metric definitions
Historical N2 test_L3 H16 final state 163/240, 162/240, 158/240 (three seeds). Interpret H90/H16 and exact final state versus full trajectory using the native protocol, not as a shared benchmark. NLL is lower-is-better. Read the original source reports for the denominators and negative controls.

## Fresh preparation check
`PASS`. Raw log is in `../validation/current_check.log`. The current check is not full end-to-end retraining, and `demo` is a documented native entry point, not necessarily newly executed in full during preparation.
