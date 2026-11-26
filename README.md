# INDUCT E34 — Contextual CART

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-induct-e34/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Strong algorithmic research baseline (not neural)**

## Overview

Two contextual decision trees fitted within each world from eight observed transitions; predict edge and node flip masks.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["Eight support transitions"]
    B["Per-world edge and node CART fits"]
    C["Predicted flip masks"]
    D["Next binary graph state"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| N2 test L3 exact final H16 | 163/240 · 162/240 · 158/240 across three seeds | — |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 1 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-induct-e34.git
cd twm-induct-e34
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-induct-e34-demo demo
```

Run `python example.py` to fit on eight toy transitions and predict a new transition, or `python run.py demo` for the native rollout.

## Training and reproduction

The native algorithm fits the two CART estimators per world. No shared E34 parameters are trained.

[Original guide](research/E34/README_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

E34 fits decision trees independently for each world. The archive includes separate reference model checkpoints and data tensors.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **PASS** · `demo` **PASS**. Selected checks exercise the documented native entry points. [Logs and environment](validation/linux-cpu.md).

Handcrafted LawBench features; historical test is not a new external sealed exam; H16 endpoint differs from entire-path success. No global trained E34 weights.

## TWM Research Series

[twm-induct-e36](https://github.com/skatzrskx55q/twm-induct-e36) · [twm-induct-structural](https://github.com/skatzrskx55q/twm-induct-structural) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
