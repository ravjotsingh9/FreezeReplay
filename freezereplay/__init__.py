"""FreezeReplay: record agent paths as OpenTelemetry span trees.

The names in ``__all__`` are public. ``docs/guide.md`` lists the public submodules.
"""

from importlib.metadata import PackageNotFoundError, version

from freezereplay.adapters import agent, anthropic, litellm, openai, tool
from freezereplay.check import check
from freezereplay.record import SCHEMA_VERSION, attr_value, record_run, setup_tracing, write_run

try:
    __version__ = version("freezereplay")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "SCHEMA_VERSION",
    "__version__",
    "agent",
    "anthropic",
    "attr_value",
    "check",
    "litellm",
    "openai",
    "record_run",
    "setup_tracing",
    "tool",
    "write_run",
]
