"""Command-line interface for r8x differential testing tool."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from .config import discover_toolchain
from .runner import (
    CaseSpec,
    diff_existing_outputs,
    format_report_md,
    load_case_dir,
    run_diff_case,
    run_suite,
)


def _add_common_toolchain_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--r8x-bin", type=Path, default=None, help="Path to r8x binary")
    parser.add_argument("--r8-jar", type=Path, default=None, help="Path to R8 jar")
    parser.add_argument("--proguard-jar", type=Path, default=None, help="Path to optional ProGuard jar")
    parser.add_argument("--adb-serial", type=str, default=None, help="ADB device serial")
    parser.add_argument("--no-adb", action="store_true", help="Disable ART / dex2oat execution on device")
    parser.add_argument("--json-out", type=Path, default=None, help="Write full JSON report to path")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path")


def _write_reports(reports, args: argparse.Namespace) -> None:
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.to_dict() for r in reports]
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(format_report_md(reports), encoding="utf-8")


def _cmd_run_dir(args: argparse.Namespace) -> int:
    tc = discover_toolchain(
        r8x_bin=args.r8x_bin,
        r8_jar=args.r8_jar,
        proguard_jar=args.proguard_jar,
        adb_serial=args.adb_serial,
        no_adb=args.no_adb,
    )
    spec = load_case_dir(args.case_dir)
    if args.oracle:
        spec.oracle = args.oracle
    if args.dex2oat:
        spec.run_dex2oat = True
    if args.no_art:
        spec.run_art = False
    rep = run_diff_case(spec, args.out_dir, tc)
    print(format_report_md([rep]))
    _write_reports([rep], args)
    return 1 if rep.status == "BUG" else 0


def _cmd_run_jar(args: argparse.Namespace) -> int:
    tc = discover_toolchain(
        r8x_bin=args.r8x_bin,
        r8_jar=args.r8_jar,
        proguard_jar=args.proguard_jar,
        adb_serial=args.adb_serial,
        no_adb=args.no_adb,
    )
    spec = CaseSpec(
        name=args.name or args.jar[0].stem,
        program_jars=list(args.jar),
        referenced_jars=list(args.classpath or []),
        rules_files=list(args.rules or []),
        rules_text=args.rules_text or "",
        oracle=args.oracle,
        min_api=args.min_api,
        debuggable=args.debuggable,
        disable_tree_shaking=args.no_tree_shaking,
        disable_minification=args.no_minification,
        disable_desugaring=args.no_desugaring,
        main_class=args.main,
        main_args=list(args.main_arg or []),
        run_jvm=not args.no_jvm,
        run_art=(not args.no_art) and (not args.no_adb),
        run_dex2oat=args.dex2oat,
        check_retrace=args.check_retrace,
        art_profile_file=args.art_profile,
        android_resources_ap=args.android_resources,
        input_mapping_file=args.input_mapping,
    )
    rep = run_diff_case(spec, args.out_dir, tc)
    print(format_report_md([rep]))
    _write_reports([rep], args)
    return 1 if rep.status == "BUG" else 0


def _cmd_run_suite(args: argparse.Namespace) -> int:
    tc = discover_toolchain(
        r8x_bin=args.r8x_bin,
        r8_jar=args.r8_jar,
        proguard_jar=args.proguard_jar,
        adb_serial=args.adb_serial,
        no_adb=args.no_adb,
    )
    target: Path = args.suite
    cases: list[CaseSpec] = []
    if target.is_dir():
        for child in sorted(target.iterdir()):
            if child.is_dir() and ((child / "src").is_dir() or (child / "case.json").is_file()):
                cases.append(load_case_dir(child))
    elif target.is_file() and target.suffix == ".py":
        mod_spec = importlib.util.spec_from_file_location("r8x_diff_suite", target)
        assert mod_spec and mod_spec.loader
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        cases = list(mod.get_cases())
    else:
        raise RuntimeError(f"Unsupported suite path: {target}")

    if args.filter:
        cases = [c for c in cases if args.filter in c.name]
    if args.oracle:
        for c in cases:
            c.oracle = args.oracle
    if args.dex2oat:
        for c in cases:
            c.run_dex2oat = True
    if args.no_art:
        for c in cases:
            c.run_art = False

    reports = run_suite(cases, args.out_dir, tc, verbose=True)
    _write_reports(reports, args)
    bugs = sum(1 for r in reports if r.status == "BUG")
    warns = sum(1 for r in reports if r.status == "WARN")
    print(f"\nSuite finished: total={len(reports)} PASS={len(reports)-bugs-warns} WARN={warns} BUG={bugs}")
    return 1 if bugs > 0 else 0


def _cmd_diff_outputs(args: argparse.Namespace) -> int:
    tc = discover_toolchain(
        r8x_bin=args.r8x_bin,
        r8_jar=args.r8_jar,
        proguard_jar=args.proguard_jar,
        adb_serial=args.adb_serial,
        no_adb=True,
    )
    res = diff_existing_outputs(
        name=args.name,
        oracle_dex_dir=args.r8_dex,
        oracle_map=args.r8_map,
        r8x_dex_dir=args.r8x_dex,
        r8x_map=args.r8x_map,
        oracle_res_jar=args.r8_res,
        r8x_res_jar=args.r8x_res,
        oracle_art_profile=args.r8_art_profile,
        r8x_art_profile=args.r8x_art_profile,
        oracle_ap=args.r8_ap,
        r8x_ap=args.r8x_ap,
        toolchain=tc,
        check_kotlin_metadata=not args.skip_km,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    m = res["metrics"]
    print(f"=== Output Diff: {args.name} ===")
    print(f"Oracle DEX: {m['oracle']['total_bytes']:,} B ({m['oracle']['dex_count']} dex, {m['oracle']['class_defs']} classes)")
    print(f"r8x    DEX: {m['r8x']['total_bytes']:,} B ({m['r8x']['dex_count']} dex, {m['r8x']['class_defs']} classes)")
    print(f"Delta     : {m['delta_bytes']:+,} B")
    print(f"Shared orig classes: {res['classes']['shared_count']}")
    print(f"Only in Oracle     : {len(res['classes']['only_in_oracle'])}")
    print(f"Only in r8x        : {len(res['classes']['only_in_r8x'])}")
    print(f"Obfuscation diffs  : {len(res['obfuscation_diffs'])}")
    print(f"Annotation diffs   : {len(res['annotation_diffs'])}")
    print(f"SourceFile diffs   : {len(res['source_file_diffs'])}")
    if res.get("kotlin_metadata"):
        km = res["kotlin_metadata"]
        print(
            f"Kotlin Metadata    : oracle={km['oracle']['ok']}/{km['oracle']['total']} (fail={km['oracle']['fail']}), "
            f"r8x={km['r8x']['ok']}/{km['r8x']['total']} (fail={km['r8x']['fail']})"
        )
    if res.get("android_resources"):
        ap = res["android_resources"]
        print(
            f"Android Resources  : only_oracle={len(ap['resources_only_in_oracle'])}, "
            f"only_r8x={len(ap['resources_only_in_r8x'])}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="r8x-diff", description="Differential testing tool: R8/ProGuard vs r8x")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dir = sub.add_parser("run-dir", help="Run a single case directory")
    p_dir.add_argument("case_dir", type=Path)
    p_dir.add_argument("--out-dir", type=Path, default=Path("/home/ujhhgtg/coding/r8x/work/diff-runs"))
    p_dir.add_argument("--oracle", choices=["r8", "r8-compat", "proguard"], default=None)
    p_dir.add_argument("--dex2oat", action="store_true")
    p_dir.add_argument("--no-art", action="store_true")
    _add_common_toolchain_args(p_dir)
    p_dir.set_defaults(func=_cmd_run_dir)

    p_jar = sub.add_parser("run-jar", help="Run a differential test on prebuilt JAR(s)")
    p_jar.add_argument("--name", type=str, default=None)
    p_jar.add_argument("--jar", type=Path, action="append", required=True)
    p_jar.add_argument("--classpath", type=Path, action="append", default=[])
    p_jar.add_argument("--rules", type=Path, action="append", default=[])
    p_jar.add_argument("--rules-text", type=str, default="")
    p_jar.add_argument("--oracle", choices=["r8", "r8-compat", "proguard"], default="r8")
    p_jar.add_argument("--min-api", type=int, default=29)
    p_jar.add_argument("--debuggable", action="store_true")
    p_jar.add_argument("--no-tree-shaking", action="store_true")
    p_jar.add_argument("--no-minification", action="store_true")
    p_jar.add_argument("--no-desugaring", action="store_true")
    p_jar.add_argument("--main", type=str, default=None)
    p_jar.add_argument("--main-arg", type=str, action="append", default=[])
    p_jar.add_argument("--no-jvm", action="store_true")
    p_jar.add_argument("--no-art", action="store_true")
    p_jar.add_argument("--dex2oat", action="store_true")
    p_jar.add_argument("--check-retrace", action="store_true")
    p_jar.add_argument("--art-profile", type=Path, default=None)
    p_jar.add_argument("--android-resources", type=Path, default=None)
    p_jar.add_argument("--input-mapping", type=Path, default=None)
    p_jar.add_argument("--out-dir", type=Path, default=Path("/home/ujhhgtg/coding/r8x/work/diff-runs"))
    _add_common_toolchain_args(p_jar)
    p_jar.set_defaults(func=_cmd_run_jar)

    p_suite = sub.add_parser("run-suite", help="Run a directory of cases or Python suite module")
    p_suite.add_argument("suite", type=Path)
    p_suite.add_argument("--out-dir", type=Path, default=Path("/home/ujhhgtg/coding/r8x/work/diff-runs"))
    p_suite.add_argument("--filter", type=str, default=None)
    p_suite.add_argument("--oracle", choices=["r8", "r8-compat", "proguard"], default=None)
    p_suite.add_argument("--dex2oat", action="store_true")
    p_suite.add_argument("--no-art", action="store_true")
    _add_common_toolchain_args(p_suite)
    p_suite.set_defaults(func=_cmd_run_suite)

    p_out = sub.add_parser("diff-outputs", help="Compare pre-generated R8 vs r8x DEX/mapping/resource outputs")
    p_out.add_argument("--name", type=str, default="outputs")
    p_out.add_argument("--r8-dex", type=Path, required=True)
    p_out.add_argument("--r8-map", type=Path, default=None)
    p_out.add_argument("--r8x-dex", type=Path, required=True)
    p_out.add_argument("--r8x-map", type=Path, default=None)
    p_out.add_argument("--r8-res", type=Path, default=None)
    p_out.add_argument("--r8x-res", type=Path, default=None)
    p_out.add_argument("--r8-art-profile", type=Path, default=None)
    p_out.add_argument("--r8x-art-profile", type=Path, default=None)
    p_out.add_argument("--r8-ap", type=Path, default=None)
    p_out.add_argument("--r8x-ap", type=Path, default=None)
    p_out.add_argument("--skip-km", action="store_true")
    _add_common_toolchain_args(p_out)
    p_out.set_defaults(func=_cmd_diff_outputs)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
