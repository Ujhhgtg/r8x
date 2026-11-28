#!/usr/bin/env python3
"""Milestone M5 benchmark & determinism gate for r8x on WeKit localRelease."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path("/home/ujhhgtg/coding/r8x")
WEKIT = Path("/home/ujhhgtg/coding/WeKit")
R8X_BIN = ROOT / "target/release/r8x"
LOCAL_REQ = WEKIT / "app/build/tmp/minifyLocalReleaseWithR8/r8x-request.json"
LOCAL_APK = WEKIT / "app/build/outputs/apk/local/release/app-local-release.apk"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_standalone_r8x(req_template: dict, out_dir: Path) -> dict:
    req = json.loads(json.dumps(req_template))
    dex_dir = out_dir / "dex"
    res_jar = out_dir / "base.jar"
    map_txt = out_dir / "mapping.txt"
    cfg_txt = out_dir / "configuration.txt"
    req["outputs"]["output_dex_dir"] = str(dex_dir)
    req["outputs"]["output_resources_jar"] = str(res_jar)
    req["outputs"]["mapping_file"] = str(map_txt)
    if req["outputs"].get("configuration_file"):
        req["outputs"]["configuration_file"] = str(cfg_txt)

    req_file = out_dir / "request.json"
    req_file.parent.mkdir(parents=True, exist_ok=True)
    req_file.write_text(json.dumps(req), encoding="utf-8")

    env = dict(os.environ, R8X_TIMING="1", R8X_TIMING_DETAIL="1")
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(R8X_BIN), "--request", str(req_file)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_s = time.monotonic() - t0
    stdout = proc.stdout.read()
    stderr = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        raise RuntimeError(
            f"standalone r8x failed status={status}:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )

    timing_line = ""
    opt_line = ""
    for line in stderr.splitlines():
        if line.startswith("[r8x:timing]"):
            timing_line = line
        elif line.startswith("[r8x:opt]"):
            opt_line = line

    dex_files = sorted(dex_dir.glob("*.dex"))
    artifacts: dict[str, tuple[int, str]] = {}
    for df in dex_files:
        artifacts[f"dex/{df.name}"] = (df.stat().st_size, sha256_file(df))
    artifacts["base.jar"] = (res_jar.stat().st_size, sha256_file(res_jar))
    artifacts["mapping.txt"] = (map_txt.stat().st_size, sha256_file(map_txt))
    if cfg_txt.is_file():
        artifacts["configuration.txt"] = (cfg_txt.stat().st_size, sha256_file(cfg_txt))

    return {
        "wall_s": wall_s,
        "peak_rss_mb": rusage.ru_maxrss / 1024.0,
        "timing": timing_line,
        "opt": opt_line,
        "dex_count": len(dex_files),
        "dex_total_bytes": sum(df.stat().st_size for df in dex_files),
        "artifacts": artifacts,
    }


def run_gradle(cmd: list[str]) -> tuple[float, str]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=WEKIT, text=True, capture_output=True)
    wall_s = time.monotonic() - t0
    out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"Gradle command failed ({proc.returncode}): {' '.join(cmd)}\n{out}")
    return wall_s, out


def main() -> int:
    if not R8X_BIN.is_file():
        raise FileNotFoundError(f"missing {R8X_BIN}; run `cargo build --release -p r8x-cli`")
    if not LOCAL_REQ.is_file():
        raise FileNotFoundError(f"missing {LOCAL_REQ}")

    req_template = json.loads(LOCAL_REQ.read_text(encoding="utf-8"))

    print("=== 1. Standalone r8x M5 Benchmark & Determinism (2 runs) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        r1 = run_standalone_r8x(req_template, td_path / "run1")
        r2 = run_standalone_r8x(req_template, td_path / "run2")

    for idx, r in enumerate((r1, r2), 1):
        print(
            f"  Run {idx}: wall={r['wall_s']:.3f}s, peak_rss={r['peak_rss_mb']:.1f} MB, "
            f"dex={r['dex_count']} files ({r['dex_total_bytes']:,} bytes)"
        )
        print(f"    {r['timing']}")
        print(f"    {r['opt']}")

    if sorted(r1["artifacts"].keys()) != sorted(r2["artifacts"].keys()):
        raise AssertionError("determinism failure: artifact lists differ between run1 and run2")
    for k in sorted(r1["artifacts"]):
        sz1, h1 = r1["artifacts"][k]
        sz2, h2 = r2["artifacts"][k]
        if (sz1, h1) != (sz2, h2):
            raise AssertionError(
                f"determinism mismatch on {k}: run1=({sz1}, {h1}) vs run2=({sz2}, {h2})"
            )
    print(f"  PASS determinism: {len(r1['artifacts'])} output artifacts byte-for-byte identical (SHA-256 verified)!")

    print("\n=== 2. Gradle :app:localRelease Benchmark (2 runs + profgen share) ===", flush=True)
    gradle_cmd = [
        "./gradlew",
        ":app:minifyLocalReleaseWithR8",
        "--rerun",
        ":app:assembleLocalRelease",
        "--configuration-cache",
        "-Pr8x.timing=true",
        "-Dkotlin.daemon.jvmargs=-Xmx4g",
        "--console=plain",
    ]
    g_runs = []
    for idx in (1, 2):
        wall_s, out = run_gradle(gradle_cmd)
        m_phase = re.search(
            r"\[r8x\] PHASE_TIMING task=:app:minifyLocalReleaseWithR8 r8x_ms=(\d+) resource_shrink_ms=(\d+)",
            out,
        )
        m_elapsed = re.search(
            r"\[r8x\] TIMING task=:app:minifyLocalReleaseWithR8 engine=r8x elapsed_ms=(\d+)",
            out,
        )
        m_dex = re.search(
            r"\[r8x\] DEX_SUMMARY task=:app:minifyLocalReleaseWithR8 files=(\d+) bytes=(\d+)",
            out,
        )
        m_r8x = re.search(r"(\[r8x:timing\] .*)", out)
        assert m_phase and m_elapsed and m_dex, f"missing timing markers in Gradle run {idx}:\n{out[-2000:]}"
        elapsed_ms = int(m_elapsed.group(1))
        assert elapsed_ms < 30_000, f"Hard gate violated: elapsed_ms={elapsed_ms}"
        rec = {
            "gradle_wall_s": wall_s,
            "r8x_ms": int(m_phase.group(1)),
            "resource_shrink_ms": int(m_phase.group(2)),
            "elapsed_ms": elapsed_ms,
            "dex_files": int(m_dex.group(1)),
            "dex_bytes": int(m_dex.group(2)),
            "timing_line": m_r8x.group(1) if m_r8x else "",
            "cc_reused": "Configuration cache entry reused." in out,
        }
        g_runs.append(rec)
        print(
            f"  Gradle Run {idx}: minify={rec['elapsed_ms']}ms "
            f"(r8x={rec['r8x_ms']}ms, ResourceShrinkerImpl={rec['resource_shrink_ms']}ms), "
            f"assemble_wall={rec['gradle_wall_s']:.2f}s, cc_reused={rec['cc_reused']}"
        )
        if rec["timing_line"]:
            print(f"    {rec['timing_line']}")

    prof_wall_s, prof_out = run_gradle(
        [
            "./gradlew",
            ":app:compileLocalReleaseArtProfile",
            "--rerun",
            "--configuration-cache",
            "--console=plain",
        ]
    )
    print(f"  AGP profgen (:app:compileLocalReleaseArtProfile --rerun): {prof_wall_s:.2f}s")
    assert "BUILD SUCCESSFUL" in prof_out
    apk_bytes = LOCAL_APK.stat().st_size
    print(f"  Final APK: {LOCAL_APK} ({apk_bytes:,} bytes, {apk_bytes / 1048576:.2f} MiB)")

    print("\nALL M5 BENCHMARK & DETERMINISM CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
