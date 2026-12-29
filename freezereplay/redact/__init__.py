"""Keep credentials and email addresses out of the files and reports that FreezeReplay writes.

Each value becomes a numbered placeholder such as ``<redacted:email:1>``. The same value gets the
same number within one recording. During replay a real value is linked to the placeholder it
matches first, and must stay linked to it.

This cannot find every secret or all personal data. A person still has to review a recording.
"""

from freezereplay.redact.final_check import write_checked
from freezereplay.redact.matching import Redactor
from freezereplay.redact.rules import CREDENTIALS, RedactionError, Rules, load_rules

__all__ = ["CREDENTIALS", "RedactionError", "Redactor", "Rules", "load_rules", "write_checked"]
