"""The report the checks write into, and the file it is saved as."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

LOG = logging.getLogger(__name__)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    severity: str = "error"  # "error" or "warning"

    def __str__(self) -> str:
        if self.passed:
            mark = "PASS"
        else:
            mark = "FAIL" if self.severity == "error" else "WARN"
        return f"[{mark}] {self.name}: {self.detail}"


@dataclass
class CheckReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str, severity: str = "error") -> None:
        # numpy predicates return np.bool_, which json cannot serialise.
        check = Check(name, bool(passed), detail, severity)
        self.checks.append(check)
        log = LOG.info if passed else (LOG.error if severity == "error" else LOG.warning)
        log("%s", check)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "passed": sum(1 for c in self.checks if c.passed),
            "failed": len(self.failures),
            "warned": len(self.warnings),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }

    def summary(self) -> str:
        passed = sum(1 for c in self.checks if c.passed)
        return (
            f"{passed}/{len(self.checks)} checks passed, "
            f"{len(self.failures)} failed, {len(self.warnings)} warnings"
        )


def write_report(report: CheckReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


__all__ = [
    "Check",
    "CheckReport",
    "write_report",
]
