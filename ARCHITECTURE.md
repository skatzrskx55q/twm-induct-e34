# Architecture

Two contextual decision trees fitted within each world from eight observed transitions; predict edge and node flip masks.

```mermaid
flowchart TD
    A["Eight support transitions"]
    B["Per-world edge and node CART fits"]
    C["Predicted flip masks"]
    D["Next binary graph state"]
    A --> B --> C --> D
```

## Data and model state

E34 fits decision trees independently for each world. The archive includes separate reference model checkpoints and data tensors.

## Implementation

[original guide](research/E34/README_RU.md) · [archived results](research/E34/RESULTS/E34_METRICS.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
