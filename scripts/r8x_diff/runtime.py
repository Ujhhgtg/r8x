"""Runtime execution (JVM + ART dalvikvm64), d8 re-ingestion, dex2oat64 verification, and Retrace."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compile import run_cmd
from .config import Toolchain

REMOTE_DIFF_ROOT = "/data/local/tmp/r8x-diff"
DEX2OAT_LOCK_PATH = "/tmp/r8x_adb_dex2oat.lock"


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float

    def normalized_stdout(self) -> str:
        return self.stdout.replace("\r\n", "\n")

    def normalized_stderr(self) -> str:
        return self.stderr.replace("\r\n", "\n")

    def to_dict(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "stdout": self.normalized_stdout(),
            "stderr": self.normalized_stderr(),
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


def package_runtime_jar(dex_files: list[Path], res_jar: Path | None, out_jar: Path) -> Path:
    out_jar.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for df in dex_files:
            zf.write(df, df.name)
        if res_jar and res_jar.is_file():
            with zipfile.ZipFile(res_jar, "r") as rzf:
                for info in rzf.infolist():
                    if not info.is_dir():
                        zf.writestr(info.filename, rzf.read(info.filename))
    return out_jar


def run_jvm(
    cp_jars: list[Path],
    main_class: str,
    main_args: list[str] | None = None,
    timeout: int = 30,
) -> ExecResult:
    cp_str = os.pathsep.join(str(p) for p in cp_jars)
    cmd = ["java", "-cp", cp_str, main_class, *(main_args or [])]
    rc, out, err, ms = run_cmd(cmd, timeout=timeout)
    return ExecResult(rc, out, err, ms)


def run_d8_check(dex_files: list[Path], min_api: int, toolchain: Toolchain, work_dir: Path) -> tuple[bool, str]:
    d8_dir = work_dir / "d8_verify"
    if d8_dir.exists():
        shutil.rmtree(d8_dir)
    d8_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(toolchain.d8), "--min-api", str(min_api), "--output", str(d8_dir), *[str(df) for df in dex_files]]
    rc, out, err, _ = run_cmd(cmd, timeout=60)
    return rc == 0, (out + err).strip()


def run_art(
    dex_files: list[Path],
    res_jar: Path | None,
    main_class: str,
    toolchain: Toolchain,
    work_dir: Path,
    main_args: list[str] | None = None,
    modes: tuple[str, ...] = ("Xint", "JIT"),
    timeout: int = 30,
) -> dict[str, ExecResult]:
    if not toolchain.adb_serial:
        raise RuntimeError("No ADB device available for ART execution")
    if not dex_files:
        raise RuntimeError("No DEX files to execute on ART")

    run_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    remote_dir = f"{REMOTE_DIFF_ROOT}/{run_id}"
    remote_jar = f"{remote_dir}/app.jar"
    local_jar = package_runtime_jar(dex_files, res_jar, work_dir / "art_app.jar")

    adb = ["adb", "-s", toolchain.adb_serial]
    rc_mk, _, err_mk, _ = run_cmd(adb + ["shell", f"mkdir -p {remote_dir}"], timeout=20)
    if rc_mk != 0:
        raise RuntimeError(f"adb mkdir failed: {err_mk}")

    try:
        rc_p, _, err_p, _ = run_cmd(adb + ["push", str(local_jar), remote_jar], timeout=30)
        if rc_p != 0:
            raise RuntimeError(f"adb push failed: {err_p}")

        mode_flags = {
            "Xint": "-Xverify:all -Xint",
            "JIT": "-Xverify:all -Xusejit:true -Xjitthreshold:0 -Xjitblocking",
        }
        args_str = " ".join(main_args or [])
        results: dict[str, ExecResult] = {}
        for m in modes:
            flags = mode_flags[m]
            shell_cmd = (
                f"/apex/com.android.art/bin/dalvikvm64 {flags} -cp {remote_jar} "
                f"{main_class} {args_str}; echo __R8X_RC__$?"
            )
            rc, out, err, ms = run_cmd(adb + ["shell", shell_cmd], timeout=timeout)
            # Extract real dalvikvm64 exit code since adb shell can return 0 even on non-zero inner rc on older adbd
            real_rc = rc
            lines = out.replace("\r\n", "\n").splitlines(keepends=True)
            if lines and lines[-1].strip().startswith("__R8X_RC__"):
                try:
                    real_rc = int(lines[-1].strip().split("__R8X_RC__", 1)[1])
                    out = "".join(lines[:-1])
                except ValueError:
                    pass
            results[m] = ExecResult(real_rc, out, err, ms)
        return results
    finally:
        run_cmd(adb + ["shell", f"rm -rf {remote_dir}"], timeout=15)


def run_dex2oat(
    dex_files: list[Path],
    res_jar: Path | None,
    toolchain: Toolchain,
    work_dir: Path,
    run_speed: bool = True,
    timeout: int = 90,
) -> dict[str, Any]:
    if not toolchain.adb_serial:
        return {"skipped": "no adb device"}
    if not dex_files:
        return {"ok": False, "error": "no dex files"}

    run_id = f"oat-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    remote_dir = f"{REMOTE_DIFF_ROOT}/{run_id}"
    local_in = dex_files[0] if len(dex_files) == 1 else package_runtime_jar(dex_files, res_jar, work_dir / "oat_app.jar")
    remote_in = f"{remote_dir}/in{local_in.suffix}"
    remote_odex = f"{remote_dir}/out.odex"
    adb = ["adb", "-s", toolchain.adb_serial]

    _, abi_out, _, _ = run_cmd(adb + ["shell", "getprop ro.product.cpu.abi"], timeout=15)
    abi = abi_out.strip()
    isa = "x86_64" if "x86_64" in abi else ("x86" if abi == "x86" else "arm64")
    rc_su, _, _, _ = run_cmd(adb + ["shell", "which su"], timeout=15)
    has_su = rc_su == 0

    def wrap_cmd(inner: str) -> str:
        return f"su -c '{inner}'" if has_su else inner

    filters = ["verify", "speed"] if run_speed else ["verify"]
    out_report: dict[str, Any] = {"ok": True, "filters": {}}

    with open(DEX2OAT_LOCK_PATH, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            run_cmd(adb + ["shell", f"mkdir -p {remote_dir}"], timeout=20)
            rc_p, _, err_p, _ = run_cmd(adb + ["push", str(local_in), remote_in], timeout=30)
            if rc_p != 0:
                return {"ok": False, "error": f"adb push failed: {err_p}"}
            for filt in filters:
                run_cmd(adb + ["shell", wrap_cmd("logcat -c")], timeout=15)
                rc, stdout, stderr, ms = run_cmd(
                    adb
                    + [
                        "shell",
                        wrap_cmd(
                            f"/apex/com.android.art/bin/dex2oat64 "
                            f"--dex-file={remote_in} --oat-file={remote_odex} "
                            f"--compiler-filter={filt} --instruction-set={isa}"
                        ),
                    ],
                    timeout=timeout,
                )
                _, logs, _, _ = run_cmd(
                    adb
                    + [
                        "shell",
                        wrap_cmd(
                            'logcat -d | grep -E "E/dex2oat|W/dex2oat|Hard failure|Verification error|VerifyError|Bad method|Invalid dex|Check failed" || true'
                        ),
                    ],
                    timeout=15,
                )
                hard_lines = [
                    ln
                    for ln in logs.splitlines()
                    if "in ShellService:" not in ln
                    and " adbd " not in ln
                    and "Mismatch between dex2oat instruction set" not in ln
                    and any(
                        tok in ln
                        for tok in (
                            "Hard failure",
                            "Verification failed",
                            "VerifyError",
                            "Verification error",
                            "Invalid dex",
                            "Failed to verify dex",
                            "Bad method",
                            "Abort",
                            "Check failed",
                        )
                    )
                ]
                ok = (rc == 0) and (len(hard_lines) == 0)
                if not ok:
                    out_report["ok"] = False
                out_report["filters"][filt] = {
                    "ok": ok,
                    "rc": rc,
                    "elapsed_ms": round(ms, 1),
                    "hard_lines": hard_lines[:20],
                    "stderr": stderr[:400],
                }
        finally:
            run_cmd(adb + ["shell", f"rm -rf {remote_dir}"], timeout=15)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    return out_report


def retrace_text(mapping_file: Path, trace_text: str, toolchain: Toolchain) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".trace", delete=False, encoding="utf-8") as tf:
        tf.write(trace_text)
        tpath = Path(tf.name)
    try:
        rc, out, err, _ = run_cmd(
            [
                "java",
                "-cp",
                str(toolchain.r8_jar),
                "com.android.tools.r8.retrace.Retrace",
                str(mapping_file),
                str(tpath),
            ],
            timeout=60,
        )
        if rc != 0:
            return f"[RETRACE FAILED rc={rc}]\n{err}\n{out}"
        return out.replace("\r\n", "\n")
    finally:
        tpath.unlink(missing_ok=True)


_RE_STACK_FRAME = re.compile(r"^\s*at\s+([\w$.<>/-]+)\(([^:()]+)(?::(\d+))?\)\s*$")


def extract_stack_frames(text: str) -> list[tuple[str, str, str]]:
    """Extract normalized (method, source_file, line) tuples from a Java/ART stack trace."""
    frames: list[tuple[str, str, str]] = []
    for ln in text.splitlines():
        m = _RE_STACK_FRAME.match(ln)
        if m:
            frames.append((m.group(1), m.group(2), m.group(3) or ""))
    return frames
