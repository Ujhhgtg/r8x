#!/usr/bin/env python3
"""Benchmark and deterministic CompileRequest capture harness for WeKit minify*ReleaseWithR8 tasks."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TASKS: dict[str, tuple[str, str]] = {
    "local": (":app:minifyLocalReleaseWithR8", "app-localRelease.request.json"),
    "payload": (":app:minifyPayloadReleaseWithR8", "app-payloadRelease.request.json"),
    "bootstrap": (":bootstrap:minifyReleaseWithR8", "bootstrap-release.request.json"),
}

TIMING_RE = re.compile(r"\[r8x\]\s+TIMING\s+task=(\S+)\s+engine=(\S+)\s+elapsed_ms=(-?\d+)")
DEX_RE = re.compile(r"\[r8x\]\s+DEX_SUMMARY\s+task=(\S+)\s+files=(\d+)\s+bytes=(\d+)")
CAPTURE_RE = re.compile(r"\[r8x\]\s+CAPTURED_REQUEST\s+task=(\S+)\s+file=(.+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run/benchmark WeKit minify*ReleaseWithR8 tasks with r8x or upstream R8."
    )
    parser.add_argument(
        "--mode",
        choices=("capture", "upstream", "r8x"),
        default="capture",
        help="Execution mode (default: capture)",
    )
    parser.add_argument(
        "--tasks",
        default="local,payload,bootstrap",
        help="Comma-separated subset of local,payload,bootstrap (default: local,payload,bootstrap)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of measured runs per task (default: 1)",
    )
    parser.add_argument(
        "--wekit-dir",
        type=Path,
        default=Path("/home/ujhhgtg/coding/WeKit"),
        help="Path to WeKit repository",
    )
    parser.add_argument(
        "--r8x-dir",
        type=Path,
        default=Path("/home/ujhhgtg/coding/r8x"),
        help="Path to r8x repository",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=Path("/home/ujhhgtg/coding/r8x/work/captured-requests"),
        help="Output directory for captured CompileRequest JSON files",
    )
    return parser.parse_args()


def build_gradle_flags(mode: str, capture_dir: Path, r8x_dir: Path) -> list[str]:
    flags = [
        "--rerun",
        "--console=plain",
        f"-Pr8x.rootDir={r8x_dir.resolve()}",
        f"-Pr8x.captureDir={capture_dir.resolve()}",
        "-Pr8x.timing=true",
    ]
    if mode == "capture":
        flags.extend(["-Pr8x.enabled=false", "-Pr8x.captureRequest=true"])
    elif mode == "upstream":
        flags.extend(["-Pr8x.enabled=true", "-Pr8x.useUpstreamR8=true"])
    elif mode == "r8x":
        flags.extend(["-Pr8x.enabled=true", "-Pr8x.useUpstreamR8=false"])
    else:
        raise ValueError(f"unexpected mode: {mode}")
    return flags


def run_task(
    wekit_dir: Path,
    gradle_task: str,
    flags: list[str],
) -> dict[str, Any]:
    cmd = ["./gradlew", gradle_task, *flags]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=wekit_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    wall_ms = round((time.monotonic() - t0) * 1000)

    engine: str | None = None
    elapsed_ms: int | None = None
    dex_files: int | None = None
    dex_bytes: int | None = None
    captured_file: str | None = None

    for line in proc.stdout.splitlines():
        if m := TIMING_RE.search(line):
            if m.group(1) == gradle_task:
                engine = m.group(2)
                elapsed_ms = int(m.group(3))
        if m := DEX_RE.search(line):
            if m.group(1) == gradle_task:
                dex_files = int(m.group(2))
                dex_bytes = int(m.group(3))
        if m := CAPTURE_RE.search(line):
            if m.group(1) == gradle_task:
                captured_file = m.group(2).strip()

    if proc.returncode != 0:
        sys.stderr.write(f"--- FAILED: {' '.join(cmd)} (rc={proc.returncode}) ---\n")
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write("\n")

    return {
        "task": gradle_task,
        "returncode": proc.returncode,
        "status": "ok" if proc.returncode == 0 else f"failed(rc={proc.returncode})",
        "engine": engine,
        "task_elapsed_ms": elapsed_ms,
        "gradle_wall_ms": wall_ms,
        "dex_files": dex_files,
        "dex_bytes": dex_bytes,
        "captured_file": captured_file,
    }


def inspect_captured_request(r8x_bin: Path, req_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [str(r8x_bin), "--inspect-request", str(req_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"r8x --inspect-request failed on {req_path} (rc={proc.returncode}):\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def format_mb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    return f"{num_bytes / (1024 * 1024):.2f}"


def main() -> int:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")

    selected_keys = [k.strip() for k in args.tasks.split(",") if k.strip()]
    for key in selected_keys:
        if key not in TASKS:
            raise ValueError(f"unknown task key '{key}' (valid: {', '.join(TASKS)})")

    r8x_dir = args.r8x_dir.resolve()
    wekit_dir = args.wekit_dir.resolve()
    capture_dir = args.capture_dir.resolve()
    r8x_bin = r8x_dir / "target" / "release" / "r8x"

    if args.mode == "capture" and not (r8x_bin.is_file() and os.access(r8x_bin, os.X_OK)):
        print(f"Building {r8x_bin} before capture inspection...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "-p", "r8x-cli"],
            cwd=r8x_dir,
            check=True,
        )

    flags = build_gradle_flags(args.mode, capture_dir, r8x_dir)
    results: list[dict[str, Any]] = []
    overall_ok = True

    for key in selected_keys:
        gradle_task, expected_name = TASKS[key]
        for run_idx in range(1, args.runs + 1):
            print(f"[{args.mode}] run {run_idx}/{args.runs}: {gradle_task} ...", flush=True)
            entry = run_task(wekit_dir, gradle_task, flags)
            entry["task_key"] = key
            entry["run"] = run_idx

            if entry["returncode"] != 0:
                overall_ok = False
            elif args.mode == "capture":
                req_path = Path(entry["captured_file"] or (capture_dir / expected_name))
                if not req_path.is_file():
                    entry["status"] = "failed(missing-capture)"
                    overall_ok = False
                else:
                    entry["inspection"] = inspect_captured_request(r8x_bin, req_path)
            results.append(entry)

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bench_dir = r8x_dir / "work" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    report_path = bench_dir / f"bench-{timestamp}-{args.mode}.json"
    report_payload = {
        "timestamp_utc": timestamp,
        "mode": args.mode,
        "tasks": selected_keys,
        "runs": args.runs,
        "results": results,
    }
    report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    print("\n| Task | Run | Engine | Task (s) | Wall (s) | DEX Files | DEX (MB) | Status |")
    print("|---|---:|---|---:|---:|---:|---:|---|")
    for r in results:
        task_s = f"{r['task_elapsed_ms'] / 1000:.3f}" if r["task_elapsed_ms"] is not None else "-"
        wall_s = f"{r['gradle_wall_ms'] / 1000:.3f}"
        dex_files = str(r["dex_files"]) if r["dex_files"] is not None else "-"
        dex_mb = format_mb(r["dex_bytes"])
        engine = r["engine"] or "-"
        print(
            f"| `{r['task']}` | {r['run']} | `{engine}` | {task_s} | {wall_s} | {dex_files} | {dex_mb} | {r['status']} |"
        )

    if args.mode == "capture":
        print("\nCaptured Request Inspection:")
        for r in results:
            insp = r.get("inspection")
            if insp:
                print(
                    f"- `{r['task']}`: program_jars={insp['program_entry_count']} "
                    f"({insp['program_class_count']} classes), "
                    f"ref_jars={insp['referenced_entry_count']} ({insp['referenced_class_count']} classes), "
                    f"boot_jars={insp['boot_entry_count']} ({insp['boot_class_count']} classes), "
                    f"ignored_mr_modinfo={insp['ignored_mr_jar_or_module_info_count']}, "
                    f"keep_files={insp['keep_rule_file_count']}, "
                    f"aapt_rules={insp['has_aapt_rules']}, "
                    f"res_shrink={insp['resource_shrinking_enabled']}, "
                    f"art_profile={insp['has_art_profile']}"
                )

    print(f"\nSaved benchmark report: {report_path}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
