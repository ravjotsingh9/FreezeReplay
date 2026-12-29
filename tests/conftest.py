"""Let the tests import the demo agent from examples/refund."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "examples" / "refund"))
