"""Differential testing harness comparing upstream R8 / ProGuard against r8x."""

from .config import Toolchain, discover_toolchain
from .runner import CaseSpec, DiffReport, load_case_dir, run_diff_case, run_suite, format_report_md

__all__ = [
    "Toolchain",
    "discover_toolchain",
    "CaseSpec",
    "DiffReport",
    "load_case_dir",
    "run_diff_case",
    "run_suite",
    "format_report_md",
]
