#!/usr/bin/env python3
"""M4 Stage 1 harness: run r8x standalone on captured WeKit CompileRequests,
validate emitted DEX files with dexdump, and verify/compile on-device with dex2oat64."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import zipfile
from pathlib import Path

from _common import DEVICE_DIR, detect_adb_serial, find_android_build_tools, verify_on_device_dex2oat

R8X_DIR = Path("/home/ujhhgtg/coding/r8x")
R8X_BIN = R8X_DIR / "target" / "release" / "r8x"
CAPTURE_DIR = R8X_DIR / "work" / "captured-requests"
WORK_DIR = R8X_DIR / "work" / "m4-standalone"
DEXDUMP = find_android_build_tools() / "dexdump"

VARIANTS: dict[str, str] = {
    "bootstrap": "bootstrap-release.request.json",
    "payload": "app-payloadRelease.request.json",
    "local": "app-localRelease.request.json",
}


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def must_run(cmd: list[str], cwd: Path | None = None) -> str:
    res = run_cmd(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def rewrite_request(src_json: Path, out_dir: Path) -> Path:
    data = json.loads(src_json.read_text(encoding="utf-8"))
    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    outputs = data["outputs"]
    outputs["output_dex_dir"] = str(dex_dir)
    outputs["output_resources_jar"] = str(out_dir / "base.jar")
    outputs["mapping_file"] = str(out_dir / "mapping.txt")
    for k, suffix in [
        ("mapping_partition_file", "mapping.prt"),
        ("seeds_file", "seeds.txt"),
        ("usage_file", "usage.txt"),
        ("configuration_file", "configuration.txt"),
        ("missing_keep_rules_file", "missing_rules.txt"),
        ("r8_metadata_file", "r8-metadata.dat"),
        ("output_art_profile", "baseline-prof.txt"),
    ]:
        if outputs.get(k) is not None:
            outputs[k] = str(out_dir / suffix)

    rs = data.get("inputs", {}).get("resource_shrinking")
    if isinstance(rs, dict) and rs.get("enabled"):
        linked_files = rs.get("linked_resources_files") or []
        rs["shrunk_resources_output_files"] = [
            str(out_dir / f"shrunk-resources-{idx}.ap_")
            for idx in range(len(linked_files))
        ]
        if rs.get("log_file") is not None:
            rs["log_file"] = str(out_dir / "resources.txt")

    req_path = out_dir / "request.json"
    req_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return req_path


def package_dex_jar(dex_dir: Path, jar_path: Path) -> list[Path]:
    dex_files = sorted(
        dex_dir.glob("classes*.dex"),
        key=lambda p: 1 if p.name == "classes.dex" else int(re.findall(r"\d+", p.name)[0]),
    )
    if not dex_files:
        raise RuntimeError(f"no classes*.dex emitted in {dex_dir}")
    with zipfile.ZipFile(jar_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for df in dex_files:
            zf.write(df, df.name)
    return dex_files


def count_mapping_classes(mapping_file: Path) -> int:
    count = 0
    with mapping_file.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("#") and not line.startswith(" ") and " -> " in line:
                count += 1
    return count


def run_variant(key: str, adb_serial: str, run_speed: bool) -> None:
    src_json = CAPTURE_DIR / VARIANTS[key]
    out_dir = WORK_DIR / key / "out"
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    req_path = rewrite_request(src_json, out_dir)

    print(f"\n=== Running r8x standalone: {key} ===")
    t0 = time.monotonic()
    res = run_cmd([str(R8X_BIN), "--request", str(req_path)])
    elapsed = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(
            f"{key} r8x failed (rc={res.returncode}) in {elapsed:.2f}s:\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    for tline in res.stderr.splitlines():
        if "[r8x:timing]" in tline:
            print(f"  {tline}")

    dex_jar = out_dir / f"{key}-dex.jar"
    dex_files = package_dex_jar(out_dir / "dex", dex_jar)
    total_dex_bytes = sum(p.stat().st_size for p in dex_files)
    mapped_classes = count_mapping_classes(out_dir / "mapping.txt")
    with zipfile.ZipFile(out_dir / "base.jar", "r") as zf:
        res_entries = len(zf.namelist())
        svc_entries = [n for n in zf.namelist() if n.startswith("META-INF/services/")]
        kmod_entries = [n for n in zf.namelist() if n.endswith(".kotlin_module")]

    print(
        f"  r8x finished in {elapsed:.2f}s | dex={len(dex_files)} file(s) ({total_dex_bytes / (1024*1024):.2f} MB)"
        f" | mapped_classes={mapped_classes} | base.jar entries={res_entries}"
        f" (services={len(svc_entries)}, kotlin_modules={len(kmod_entries)})"
    )

    for df in dex_files:
        must_run([str(DEXDUMP), "-f", "-h", str(df)])
    print(f"  PASS dexdump -f -h on {len(dex_files)} DEX file(s)")

    verify_on_device_dex2oat(adb_serial, key, dex_jar, run_speed=run_speed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="local")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-speed", action="store_true")
    args = parser.parse_args()

    keys = [k.strip() for k in args.variants.split(",") if k.strip()]
    for k in keys:
        if k not in VARIANTS:
            raise ValueError(f"unknown variant {k}")

    adb_serial = args.device or detect_adb_serial()
    try:
        for k in keys:
            run_variant(k, adb_serial, run_speed=not args.no_speed)
    finally:
        run_cmd(["adb", "-s", adb_serial, "shell", f"rm -rf {DEVICE_DIR}"])

    print("\nALL REQUESTED STANDALONE M4 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
