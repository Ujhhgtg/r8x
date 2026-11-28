#!/usr/bin/env python3
"""Shared device discovery, Android build-tools location, Retrace, and dex2oat64 helpers."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

DEVICE_DIR = "/data/local/tmp/r8x-test"


def detect_adb_serial(preferred_prefix: str = "10.42.0.13:") -> str:
    env_serial = os.environ.get("R8X_ADB_SERIAL") or os.environ.get("ANDROID_SERIAL")
    if env_serial:
        return env_serial
    res = subprocess.run(
        ["adb", "devices"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"adb devices failed: {res.stderr}")
    devices: list[str] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if not devices:
        raise RuntimeError(f"no ready adb device found in:\n{res.stdout}")
    for d in devices:
        if d.startswith(preferred_prefix):
            return d
    return devices[0]


def find_android_build_tools(wekit_dir: Path = Path("/home/ujhhgtg/coding/WeKit")) -> Path:
    android_sdk: Path | None = None
    props = wekit_dir / "local.properties"
    if props.is_file():
        for line in props.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("sdk.dir="):
                val = line.split("=", 1)[1].strip().replace("\\:", ":")
                if val:
                    android_sdk = Path(val)
                    break
    if android_sdk is None:
        env_sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
        if env_sdk:
            android_sdk = Path(env_sdk)
    if android_sdk is None or not (android_sdk / "build-tools").is_dir():
        raise RuntimeError("could not locate Android SDK build-tools directory")
    return sorted(
        (android_sdk / "build-tools").iterdir(),
        key=lambda p: [int(n) for n in re.findall(r"\d+", p.name)],
    )[-1]


def find_r8_retrace_jar(build_tools: Path | None = None) -> Path:
    sdk_root = (
        build_tools.parent.parent if build_tools else Path("/home/ujhhgtg/android-sdk")
    )
    candidates = [sdk_root / "cmdline-tools" / "latest" / "lib" / "r8.jar"]
    if build_tools:
        candidates.append(build_tools / "lib" / "d8.jar")
    for p in candidates:
        if p.is_file():
            return p
    raise RuntimeError(f"could not locate R8/Retrace jar in {candidates}")


def verify_on_device_dex2oat(
    adb_serial: str,
    label: str,
    dex_or_apk_path: Path,
    run_speed: bool = True,
) -> None:
    remote_in = f"{DEVICE_DIR}/{label}{dex_or_apk_path.suffix}"
    remote_odex = f"{DEVICE_DIR}/{label}.odex"
    for cmd in (
        ["adb", "-s", adb_serial, "shell", f"mkdir -p {DEVICE_DIR}"],
        ["adb", "-s", adb_serial, "push", str(dex_or_apk_path), remote_in],
    ):
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"adb command failed: {' '.join(cmd)}\n{res.stdout}\n{res.stderr}"
            )

    abi = subprocess.run(
        ["adb", "-s", adb_serial, "shell", "getprop ro.product.cpu.abi"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    ).stdout.strip()
    isa = "x86_64" if "x86_64" in abi else ("x86" if abi == "x86" else "arm64")
    has_su = (
        subprocess.run(
            ["adb", "-s", adb_serial, "shell", "which su"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        ).returncode
        == 0
    )

    def wrap_cmd(inner: str) -> str:
        return f"su -c '{inner}'" if has_su else inner

    filters = ["verify", "speed"] if run_speed else ["verify"]
    for filt in filters:
        subprocess.run(["adb", "-s", adb_serial, "shell", wrap_cmd("logcat -c")], check=False)
        res = subprocess.run(
            [
                "adb",
                "-s",
                adb_serial,
                "shell",
                wrap_cmd(
                    f"/apex/com.android.art/bin/dex2oat64 "
                    f"--dex-file={remote_in} --oat-file={remote_odex} "
                    f"--compiler-filter={filt} --instruction-set={isa}"
                ),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        logs = subprocess.run(
            [
                "adb",
                "-s",
                adb_serial,
                "shell",
                wrap_cmd(
                    'logcat -d | grep -E "W/4 |E/4 |E/dex2oat|W/dex2oat|Hard failure|Verification error|VerifyError|Bad method|Invalid" || true'
                ),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
        hard_lines = [
            line
            for line in logs.splitlines()
            if "in ShellService:" not in line
            and " adbd " not in line
            and (
                "Hard failure" in line
                or "Verification failed" in line
                or "VerifyError" in line
                or "Verification error" in line
                or "Invalid dex" in line
                or "Failed to verify dex" in line
                or "Bad method" in line
                or "Abort" in line
                or "Check failed" in line
            )
            and "Mismatch between dex2oat instruction set" not in line
        ]
        if res.returncode != 0 or hard_lines:
            full_log = subprocess.run(
                ["adb", "-s", adb_serial, "shell", wrap_cmd("logcat -d | tail -n 120")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            ).stdout
            raise RuntimeError(
                f"{label} dex2oat64 --compiler-filter={filt} failed (rc={res.returncode}):\n"
                f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}\n"
                f"HARD LINES:\n" + "\n".join(hard_lines[:40]) + "\n"
                f"RECENT LOGCAT:\n{full_log}"
            )
        print(f"  PASS dex2oat64 --compiler-filter={filt} (rc=0, 0 hard failures)")
