#!/usr/bin/env python3
"""M4 Stage 3 verification: Static Gate (apksigner, zipalign, aapt2, Zygisk contract,
resources.txt, services/kotlin_module/baseline.prof, Retrace) + non-destructive on-device
ART dex2oat64 (verify + speed) on built WeKit release APKs (default: local)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from _common import (
    DEVICE_DIR,
    detect_adb_serial,
    find_android_build_tools,
    find_r8_retrace_jar,
    verify_on_device_dex2oat,
)
from audit_apk import audit_apk

WEKIT_DIR = Path("/home/ujhhgtg/coding/WeKit")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    apk_path: Path
    mapping_path: Path
    resources_txt_path: Path
    expected_pkg_id: str
    zygisk_lib: str | None  # None for payload
    check_payload_script: bool


VARIANTS: dict[str, VariantSpec] = {
    "local": VariantSpec(
        name="local",
        apk_path=WEKIT_DIR / "app/build/outputs/apk/local/release/app-local-release.apk",
        mapping_path=WEKIT_DIR / "app/build/outputs/mapping/localRelease/mapping.txt",
        resources_txt_path=WEKIT_DIR / "app/build/outputs/mapping/localRelease/resources.txt",
        expected_pkg_id="69",
        zygisk_lib="lib/arm64-v8a/libwekit_native.so",
        check_payload_script=False,
    ),
    "bootstrap": VariantSpec(
        name="bootstrap",
        apk_path=WEKIT_DIR / "bootstrap/build/outputs/apk/release/bootstrap-release.apk",
        mapping_path=WEKIT_DIR / "bootstrap/build/outputs/mapping/release/mapping.txt",
        resources_txt_path=WEKIT_DIR / "bootstrap/build/outputs/mapping/release/resources.txt",
        expected_pkg_id="68",
        zygisk_lib="lib/arm64-v8a/libwekit_loader.so",
        check_payload_script=False,
    ),
    "payload": VariantSpec(
        name="payload",
        apk_path=WEKIT_DIR / "app/build/outputs/apk/payload/release/app-payload-release.apk",
        mapping_path=WEKIT_DIR / "app/build/outputs/mapping/payloadRelease/mapping.txt",
        resources_txt_path=WEKIT_DIR / "app/build/outputs/mapping/payloadRelease/resources.txt",
        expected_pkg_id="69",
        zygisk_lib=None,
        check_payload_script=True,
    ),
}


def must_run(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def pick_retrace_samples(
    mapping_path: Path,
) -> tuple[tuple[str, str, str, str, int | None], tuple[str, str, int, str, str, str] | None]:
    """Find (orig_cls, obf_cls, orig_method, obf_method, line_opt) for a renamed method
    and an optional inlined frame sample (obf_cls, obf_method, line, inlined_fq, caller_cls, caller_method)."""
    renamed_sample: tuple[str, str, str, str, int | None] | None = None
    inline_sample: tuple[str, str, int, str, str, str] | None = None

    cur_orig_cls: str | None = None
    cur_obf_cls: str | None = None
    pending_lines: list[tuple[int, int, str, str, int | None, str]] = []
    # Each entry: (mstart, mend, body_before_colon_or_paren, sig, orig_line, obf_m)
    method_re = re.compile(
        r"^    (?:(\d+):(\d+):)?([^()]+ \S+\([^)]*\))(?::(\d+)(?::\d+)?)? -> (\S+)$"
    )

    def flush_block() -> None:
        nonlocal inline_sample
        if inline_sample is not None or not cur_orig_cls or not cur_obf_cls or cur_orig_cls == cur_obf_cls:
            return
        by_range: dict[tuple[int, int, str], list[tuple[str, int | None]]] = {}
        for mstart, mend, full_sig, _, orig_line, obf_m in pending_lines:
            by_range.setdefault((mstart, mend, obf_m), []).append((full_sig, orig_line))
        for (mstart, mend, obf_m), frames in by_range.items():
            if len(frames) >= 2 and frames[0][0].split(" ", 1)[1].count(".") >= 1:
                inlined_head = frames[0][0].split(" ", 1)[1].split("(", 1)[0]
                caller_head = frames[-1][0].split(" ", 1)[1].split("(", 1)[0]
                if "." not in caller_head and obf_m not in ("<init>", "<clinit>"):
                    inline_sample = (
                        cur_obf_cls,
                        obf_m,
                        mstart,
                        inlined_head,
                        cur_orig_cls,
                        caller_head,
                    )
                    return

    with mapping_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            if not line.startswith(" "):
                flush_block()
                pending_lines.clear()
                if line.endswith(":") and " -> " in line:
                    left, right = line[:-1].split(" -> ", 1)
                    cur_orig_cls = left
                    cur_obf_cls = right
                else:
                    cur_orig_cls = None
                    cur_obf_cls = None
                continue

            if cur_orig_cls is None or cur_obf_cls is None:
                continue
            m = method_re.match(line)
            if not m:
                continue
            s_str, e_str, sig, o_line_str, obf_m = m.groups()
            orig_head = sig.split(" ", 1)[1].split("(", 1)[0]
            if (
                renamed_sample is None
                and cur_orig_cls != cur_obf_cls
                and "." not in orig_head
                and orig_head != obf_m
                and orig_head not in ("<init>", "<clinit>")
                and s_str is None
            ):
                renamed_sample = (cur_orig_cls, cur_obf_cls, orig_head, obf_m, None)
            if s_str is not None and e_str is not None:
                pending_lines.append(
                    (
                        int(s_str),
                        int(e_str),
                        sig,
                        obf_m,
                        int(o_line_str) if o_line_str else None,
                        obf_m,
                    )
                )
        flush_block()

    if renamed_sample is None:
        raise AssertionError(f"could not locate a renamed method entry in {mapping_path}")
    return renamed_sample, inline_sample


def verify_retrace(r8_jar: Path, mapping_path: Path) -> None:
    renamed, inlined = pick_retrace_samples(mapping_path)
    orig_cls, obf_cls, orig_m, obf_m, line_opt = renamed

    lines = ["java.lang.RuntimeException: r8x-retrace-check"]
    loc = f"SourceFile:{line_opt}" if line_opt is not None else "SourceFile"
    lines.append(f"\tat {obf_cls}.{obf_m}({loc})")
    if inlined is not None:
        i_obf_cls, i_obf_m, i_line, _, _, _ = inlined
        lines.append(f"\tat {i_obf_cls}.{i_obf_m}(SourceFile:{i_line})")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        trace_path = Path(tf.name)
    try:
        out = must_run(
            [
                "java",
                "-cp",
                str(r8_jar),
                "com.android.tools.r8.retrace.Retrace",
                str(mapping_path),
                str(trace_path),
            ]
        )
    finally:
        trace_path.unlink(missing_ok=True)

    expected_renamed = f"{orig_cls}.{orig_m}"
    assert expected_renamed in out, (
        f"Retrace did not restore {expected_renamed!r}; output:\n{out}"
    )
    if inlined is not None:
        _, _, _, inlined_fq, caller_cls, caller_m = inlined
        assert inlined_fq in out and f"{caller_cls}.{caller_m}" in out, (
            f"Retrace did not restore inline stack ({inlined_fq} -> {caller_cls}.{caller_m}); output:\n{out}"
        )
        print(
            f"  PASS Google Retrace round-trip ({expected_renamed} + inline {inlined_fq} -> {caller_cls}.{caller_m})"
        )
    else:
        print(f"  PASS Google Retrace round-trip ({expected_renamed})")


def verify_variant(
    spec: VariantSpec,
    build_tools: Path,
    r8_jar: Path,
    adb_serial: str,
    run_speed: bool,
    run_retrace_check: bool,
) -> None:
    print(f"\n=== Verifying M4 APK gate: {spec.name} ===")
    assert spec.apk_path.is_file(), f"missing built APK: {spec.apk_path}"
    assert spec.mapping_path.is_file(), f"missing mapping.txt: {spec.mapping_path}"

    # 1. Signature, alignment, badging, resources package ID.
    must_run([str(build_tools / "apksigner"), "verify", "--verbose", str(spec.apk_path)])
    must_run([str(build_tools / "zipalign"), "-c", "-P", "16", "4", str(spec.apk_path)])

    badging = must_run([str(build_tools / "aapt2"), "dump", "badging", str(spec.apk_path)])
    assert re.search(r"^package: name='dev\.ujhhgtg\.wekit' ", badging, re.M), (
        f"unexpected package name in badging:\n{badging[:300]}"
    )
    assert "minSdkVersion:'29'" in badging, f"unexpected minSdkVersion in badging:\n{badging[:300]}"

    resources = must_run([str(build_tools / "aapt2"), "dump", "resources", str(spec.apk_path)])
    pkg_re = rf"^Package name=.* id={re.escape(spec.expected_pkg_id)}$"
    assert re.search(pkg_re, resources, re.M), (
        f"missing expected package id={spec.expected_pkg_id} in aapt2 dump resources"
    )
    print(
        f"  PASS apksigner verify, zipalign -P 16 4, aapt2 badging & resources (id=0x{spec.expected_pkg_id})"
    )

    # 2. ZIP contract, Zygisk dual-format entries, services, kotlin_module, baseline.prof.
    with zipfile.ZipFile(spec.apk_path, "r") as zf:
        names = zf.namelist()
        assert all(c == 1 for c in Counter(names).values()), "duplicate ZIP entries in APK"
        bad_member = zf.testzip()
        assert bad_member is None, f"APK zip CRC failed on {bad_member}"

        dex_entries = [n for n in names if re.fullmatch(r"classes(?:\d+)?\.dex", n)]
        dex_bytes = sum(zf.getinfo(n).file_size for n in dex_entries)
        assert dex_entries, "APK contains no classes*.dex"

        svc_entries = [n for n in names if n.startswith("META-INF/services/") and not n.endswith("/")]
        kmod_entries = [n for n in names if n.startswith("META-INF/") and n.endswith(".kotlin_module")]
        assert svc_entries, "APK missing META-INF/services/* entries"
        assert kmod_entries, "APK missing META-INF/*.kotlin_module entries"
        for n in svc_entries + kmod_entries:
            assert zf.getinfo(n).file_size > 0, f"empty metadata entry: {n}"

        for prof_name in ("assets/dexopt/baseline.prof", "assets/dexopt/baseline.profm"):
            assert prof_name in names, f"missing compiled ART profile entry: {prof_name}"
            assert zf.getinfo(prof_name).file_size > 0, f"empty ART profile entry: {prof_name}"

        if spec.zygisk_lib is not None:
            required = [
                "AndroidManifest.xml",
                "classes.dex",
                "resources.arsc",
                "module.prop",
                "customize.sh",
                "META-INF/com/google/android/update-binary",
                "META-INF/com/google/android/updater-script",
                "lib/arm64-v8a/libwekit_zygisk.so",
                "lib/arm64-v8a/libandroidx.graphics.path.so",
                spec.zygisk_lib,
            ]
            name_set = set(names)
            for req in required:
                assert req in name_set, f"{spec.apk_path} missing dual-format Zygisk entry {req}"
                assert zf.getinfo(req).file_size > 0, f"empty dual-format entry {req}"
            print(
                f"  PASS ZIP/Zygisk contract (dex={len(dex_entries)}, {dex_bytes / (1024 * 1024):.2f} MB uncompressed, "
                f"services={len(svc_entries)}, kotlin_modules={len(kmod_entries)}, baseline.prof+profm present)"
            )
        else:
            print(
                f"  PASS ZIP/metadata contract (dex={len(dex_entries)}, {dex_bytes / (1024 * 1024):.2f} MB uncompressed, "
                f"services={len(svc_entries)}, kotlin_modules={len(kmod_entries)}, baseline.prof+profm present)"
            )

    if spec.check_payload_script:
        out = must_run(
            ["python3", str(WEKIT_DIR / ".github/scripts/verify-payload-apk.py"), str(spec.apk_path)],
            cwd=WEKIT_DIR,
        )
        print(f"  PASS verify-payload-apk.py: {out.strip()}")

    # 3. Verify ResourceShrinkerImpl output log (`resources.txt`).
    assert spec.resources_txt_path.is_file(), f"missing resources.txt: {spec.resources_txt_path}"
    res_text = spec.resources_txt_path.read_text(encoding="utf-8", errors="replace")
    assert "Unused resources are:" in res_text, (
        f"resources.txt missing 'Unused resources are:' section: {spec.resources_txt_path}"
    )
    unused_section = res_text.split("Unused resources are:", 1)[1].strip().splitlines()
    assert len(unused_section) > 0, "resources.txt reported 0 unused resources"
    print(f"  PASS AGP ResourceShrinkerImpl (unused resources logged: {len(unused_section)})")

    # 4. Google Retrace round-trip against mapping.txt.
    if run_retrace_check:
        verify_retrace(r8_jar, spec.mapping_path)

    # 5. Deep full-DEX static bytecode, link, access, abstract-method, manifest & XML audit.
    audit_stats = audit_apk(spec.apk_path, build_tools, mapping_path=spec.mapping_path)
    print(
        f"  PASS audit_apk ({audit_stats['program_classes']} classes, "
        f"{audit_stats['dex_insns']:,} insns, {audit_stats['manifest_components']} manifest comps, "
        f"{audit_stats['xml_classes']} XML classes -> 0 errors)"
    )

    # 6. Non-destructive on-device ART dex2oat64 (verify + speed).
    verify_on_device_dex2oat(adb_serial, f"m4-apk-{spec.name}", spec.apk_path, run_speed=run_speed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="local")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-speed", action="store_true")
    parser.add_argument("--no-retrace", action="store_true")
    args = parser.parse_args()

    keys = [k.strip() for k in args.variants.split(",") if k.strip()]
    for k in keys:
        if k not in VARIANTS:
            raise ValueError(f"unknown variant {k}; expected subset of {list(VARIANTS)}")

    build_tools = find_android_build_tools(WEKIT_DIR)
    r8_jar = find_r8_retrace_jar(build_tools)
    adb_serial = args.device or detect_adb_serial()

    try:
        for k in keys:
            verify_variant(
                VARIANTS[k],
                build_tools=build_tools,
                r8_jar=r8_jar,
                adb_serial=adb_serial,
                run_speed=not args.no_speed,
                run_retrace_check=not args.no_retrace,
            )
    finally:
        subprocess.run(
            ["adb", "-s", adb_serial, "shell", f"rm -rf {DEVICE_DIR}"],
            check=False,
        )

    print("\nALL REQUESTED M4 STATIC & ART GATE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
