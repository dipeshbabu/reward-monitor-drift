# Reward Monitor Drift

A Python toolkit for studying how activation-based forecasts change when a model's reward policy changes. It includes verifiable multiple-choice environments, exact reward and outcome calculations, LoRA training, activation capture, monitor calibration, and grouped evaluation.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/reward_monitor_drift/` | Installable package and command-line interface. |
| `configs/` | Model, training, and evaluation settings. |
| `tests/` | Synthetic tests and optional integration tests for a locally cached model and CUDA. |

## Quick start

From the repository root, install the package in a Python virtual environment.

```sh
python -m pip install -e ".[dev]"
python -m reward_monitor_drift.cli --help
python -m reward_monitor_drift.cli generate --stage dev --dry-run
```

To generate synthetic development tasks locally, run `python -m reward_monitor_drift.cli generate --stage dev`. Audit the generated tasks with `python -m reward_monitor_drift.cli audit-data --stage dev`.

## Tests

```sh
python -m pytest -m "not gpu and not model" -k "not test_frozen_hash_guards"
```

This runs the standalone unit tests. The model and GPU integration tests use a local model cache, and the historical freeze test requires the original research protocol.

Development training uses a local CUDA device and the model revision pinned in the configuration. Historical experiment runs depend on their local protocols and artifacts.
