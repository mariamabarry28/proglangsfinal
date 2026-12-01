"""Structured diagnostics: the format the spec requires (phase, error_code, message, hint).
The same objects are shown to the user and fed back to Gemini in the repair loop."""
from dataclasses import dataclass, asdict


@dataclass
class Diagnostic:
    phase: str        # "syntax" | "semantic" | "runtime"
    error_code: str   # e.g. "E_SYNTAX", "E_UNKNOWN_STEP"
    message: str
    hint: str = ""
    line: int | None = None
    column: int | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}

    def __str__(self):
        where = (f" (line {self.line}" + (f", col {self.column}" if self.column else "") + ")") if self.line else ""
        hint = f"\n    hint: {self.hint}" if self.hint else ""
        return f"[{self.phase}] {self.error_code}{where}: {self.message}{hint}"
