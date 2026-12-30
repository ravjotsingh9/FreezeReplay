# Contributing

## Setup

You need Python 3.11 or later.

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
ruff format --check .
mypy freezereplay
pytest -q
freezereplay check --agent-config examples/refund/freezereplay.agent.yaml
```

Tests must run without API keys and without live model calls. Add a test for each behavior you change.

Read the [architecture page](docs/architecture.md) to find the right module.

## Record the demo again

Do this only when a change to the demo agent is intended:

```bash
python examples/refund/refund_agent.py
freezereplay freeze --agent-config examples/refund/freezereplay.agent.yaml
```

The first command writes `runs/live.json`, which Git ignores. The second writes `examples/refund/frozen/refund-1842.json`. Review the difference before you commit it.
