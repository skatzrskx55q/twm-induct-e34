# Model card — INDUCT E34 — Contextual CART

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Two contextual decision trees fitted within each world from eight observed transitions; predict edge and node flip masks.

## Evaluation
Historical N2 test_L3 H16 final state 163/240, 162/240, 158/240 (three seeds).

## Known limitations
Handcrafted LawBench features; historical test is not a new external sealed exam; H16 endpoint differs from entire-path success. No global trained E34 weights.

## Data and weights
E34 fits decision trees independently for each world. The archive includes separate reference model checkpoints and data tensors.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[CODE/e34_induction.py](../research/E34/CODE/e34_induction.py) | [CODE/e34_evaluate.py](../research/E34/CODE/e34_evaluate.py) | [INPUTS/](../research/E34/INPUTS/) | [REF/](../research/E34/REF/) | [RESULTS/](../research/E34/RESULTS/) | [E34_FROZEN_PROTOCOL.json](../research/E34/E34_FROZEN_PROTOCOL.json)

## Evidence status
Historical status: Strong algorithmic research baseline (not neural). Fresh selected check: PASS. See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
