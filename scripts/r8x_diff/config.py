"""Host toolchain discovery for R8 / ProGuard vs r8x differential testing."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

R8X_ROOT = Path("/home/ujhhgtg/coding/r8x")
DEFAULT_ANDROID_SDK = Path("/home/ujhhgtg/android-sdk")
DEFAULT_R8_JAR = R8X_ROOT / "work" / "audit" / "refs" / "r8" / "r8-9.5.29.jar"
DEFAULT_R8X_BIN = R8X_ROOT / "target" / "release" / "r8x"

DEFAULT_KOTLIN_STDLIB = Path(
    "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
    "kotlin-stdlib/2.4.21/c343e135bd1e7dd94b7ed76b4159068d888d09db/"
    "kotlin-stdlib-2.4.21.jar"
)

DEFAULT_KOTLINC_CP = [
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-compiler-embeddable/2.4.21/3cd9c37c505fb9879e03ebeaf91d9c9500ab6eca/"
        "kotlin-compiler-embeddable-2.4.21.jar"
    ),
    DEFAULT_KOTLIN_STDLIB,
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-script-runtime/2.4.21/abc7ff9f7e229cb6bdfadad81e93c871e6cdde41/"
        "kotlin-script-runtime-2.4.21.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-reflect/1.6.10/1cbe9c92c12a94eea200d23c2bbaedaf3daf5132/"
        "kotlin-reflect-1.6.10.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-daemon-embeddable/2.4.21/5d9b0394b3ff65cd3dd33c6c31a2956b1d59885a/"
        "kotlin-daemon-embeddable-2.4.21.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlinx/"
        "kotlinx-coroutines-core-jvm/1.8.0/ac1dc37a30a93150b704022f8d895ee1bd3a36b3/"
        "kotlinx-coroutines-core-jvm-1.8.0.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains/"
        "annotations/23.0.0/8cc20c07506ec18e0834947b84a864bfc094484e/"
        "annotations-23.0.0.jar"
    ),
]

DEFAULT_KOTLIN_METADATA_JAR = Path(
    "/home/ujhhgtg/.gradle/caches/9.8.1/transforms/"
    "adff71ab573cc8d857cc4e6d91f0ec75/transformed/instrumented/"
    "instrumented-kotlin-metadata-jvm-2.4.10.jar"
)
DEFAULT_GRADLE_LIB_DIR = Path(
    "/home/ujhhgtg/.gradle/wrapper/dists/gradle-9.9.1-bin/"
    "dol8b552jwt4yhd7ihm3iahwb/gradle-9.9.1/lib"
)


@dataclass
class Toolchain:
    r8x_bin: Path
    r8_jar: Path
    android_sdk: Path
    build_tools: Path
    dexdump: Path
    d8: Path
    aapt2: Path
    android_jar: Path
    proguard_jar: Path | None = None
    kotlin_stdlib_jar: Path | None = None
    kotlinc_cp: list[Path] = field(default_factory=list)
    kotlin_metadata_cp: list[str] = field(default_factory=list)
    adb_serial: str | None = None
    helper_cache_dir: Path = Path("/tmp/r8x_diff_helpers")

    def android_jar_for_api(self, api: int) -> Path:
        platforms = self.android_sdk / "platforms"
        exact = platforms / f"android-{api}" / "android.jar"
        if exact.is_file():
            return exact
        return self.android_jar


def _detect_adb_serial(preferred_prefix: str = "10.42.0.13:") -> str | None:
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
        return None
    devices: list[str] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if not devices:
        return None
    for d in devices:
        if d.startswith(preferred_prefix):
            return d
    return devices[0]


def _latest_build_tools(sdk: Path) -> Path:
    bt_dir = sdk / "build-tools"
    if not bt_dir.is_dir():
        raise RuntimeError(f"Android SDK build-tools not found under {sdk}")
    candidates = sorted(
        (p for p in bt_dir.iterdir() if p.is_dir()),
        key=lambda p: [int(n) for n in re.findall(r"\d+", p.name)],
    )
    # Prefer 37.0.0-rc2 if present, else highest version with dexdump+d8
    for p in reversed(candidates):
        if (p / "dexdump").is_file() and (p / "d8").is_file():
            return p
    raise RuntimeError(f"No valid build-tools directory found under {bt_dir}")


def _pick_android_jar(sdk: Path, preferred_api: int = 36) -> Path:
    platforms = sdk / "platforms"
    for api in (preferred_api, 35, 34, 30, 29):
        p = platforms / f"android-{api}" / "android.jar"
        if p.is_file():
            return p
    jars = sorted(platforms.glob("android-*/android.jar"))
    if not jars:
        raise RuntimeError(f"No android.jar found under {platforms}")
    return jars[-1]


def discover_toolchain(
    r8x_bin: Path | None = None,
    r8_jar: Path | None = None,
    proguard_jar: Path | None = None,
    android_sdk: Path | None = None,
    adb_serial: str | None = None,
    no_adb: bool = False,
) -> Toolchain:
    sdk = android_sdk or Path(os.environ.get("ANDROID_HOME") or DEFAULT_ANDROID_SDK)
    build_tools = _latest_build_tools(sdk)
    r8x = r8x_bin or Path(os.environ.get("R8X_BIN") or DEFAULT_R8X_BIN)
    r8 = r8_jar or Path(os.environ.get("R8_JAR") or DEFAULT_R8_JAR)
    if not r8.is_file():
        fallback = build_tools / "lib" / "d8.jar"
        if fallback.is_file():
            r8 = fallback
    pg = proguard_jar
    if pg is None and os.environ.get("PROGUARD_JAR"):
        pg = Path(os.environ["PROGUARD_JAR"])

    kotlinc_cp = [p for p in DEFAULT_KOTLINC_CP if p.is_file()]
    kotlin_stdlib = DEFAULT_KOTLIN_STDLIB if DEFAULT_KOTLIN_STDLIB.is_file() else None

    km_cp: list[str] = []
    if DEFAULT_KOTLIN_METADATA_JAR.is_file() and kotlin_stdlib is not None:
        km_cp.append(str(DEFAULT_KOTLIN_METADATA_JAR))
        km_cp.append(str(kotlin_stdlib))
        if DEFAULT_GRADLE_LIB_DIR.is_dir():
            km_cp.append(str(DEFAULT_GRADLE_LIB_DIR / "*"))

    serial = None if no_adb else (adb_serial or _detect_adb_serial())

    return Toolchain(
        r8x_bin=r8x,
        r8_jar=r8,
        android_sdk=sdk,
        build_tools=build_tools,
        dexdump=build_tools / "dexdump",
        d8=build_tools / "d8",
        aapt2=build_tools / "aapt2",
        android_jar=_pick_android_jar(sdk),
        proguard_jar=pg,
        kotlin_stdlib_jar=kotlin_stdlib,
        kotlinc_cp=kotlinc_cp,
        kotlin_metadata_cp=km_cp,
        adb_serial=serial,
    )
