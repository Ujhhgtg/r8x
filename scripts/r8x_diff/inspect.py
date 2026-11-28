"""DEX binary metrics, dexdump parser, mapping parser, metadata/profile/resource/structural diffing."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compile import ToolRun, run_cmd
from .config import Toolchain

# DEX map_list type codes
TYPE_CODE_ITEM = 0x2001
TYPE_STRING_DATA_ITEM = 0x2002
TYPE_DEBUG_INFO_ITEM = 0x2003
TYPE_ANNOTATION_ITEM = 0x2004
TYPE_ENCODED_ARRAY_ITEM = 0x2005
TYPE_ANNOTATIONS_DIRECTORY_ITEM = 0x2006
TYPE_ANNOTATION_SET_REF_LIST = 0x1002
TYPE_ANNOTATION_SET_ITEM = 0x1003
TYPE_CLASS_DATA_ITEM = 0x2000


@dataclass
class DexMetrics:
    dex_count: int = 0
    total_bytes: int = 0
    string_ids: int = 0
    type_ids: int = 0
    proto_ids: int = 0
    field_ids: int = 0
    method_ids: int = 0
    class_defs: int = 0
    code_item_bytes: int = 0
    debug_info_bytes: int = 0
    string_data_bytes: int = 0
    annotation_bytes: int = 0
    class_data_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "dex_count": self.dex_count,
            "total_bytes": self.total_bytes,
            "string_ids": self.string_ids,
            "type_ids": self.type_ids,
            "proto_ids": self.proto_ids,
            "field_ids": self.field_ids,
            "method_ids": self.method_ids,
            "class_defs": self.class_defs,
            "code_item_bytes": self.code_item_bytes,
            "debug_info_bytes": self.debug_info_bytes,
            "string_data_bytes": self.string_data_bytes,
            "annotation_bytes": self.annotation_bytes,
            "class_data_bytes": self.class_data_bytes,
        }


def compute_dex_metrics(dex_files: list[Path]) -> DexMetrics:
    m = DexMetrics(dex_count=len(dex_files))
    for path in dex_files:
        data = path.read_bytes()
        m.total_bytes += len(data)
        if len(data) < 0x70 or data[:4] != b"dex\n":
            continue
        file_size = struct.unpack_from("<I", data, 0x20)[0]
        map_off = struct.unpack_from("<I", data, 0x34)[0]
        string_ids_size = struct.unpack_from("<I", data, 0x38)[0]
        type_ids_size = struct.unpack_from("<I", data, 0x40)[0]
        proto_ids_size = struct.unpack_from("<I", data, 0x48)[0]
        field_ids_size = struct.unpack_from("<I", data, 0x50)[0]
        method_ids_size = struct.unpack_from("<I", data, 0x58)[0]
        class_defs_size = struct.unpack_from("<I", data, 0x60)[0]

        m.string_ids += string_ids_size
        m.type_ids += type_ids_size
        m.proto_ids += proto_ids_size
        m.field_ids += field_ids_size
        m.method_ids += method_ids_size
        m.class_defs += class_defs_size

        if map_off == 0 or map_off + 4 > len(data):
            continue
        map_size = struct.unpack_from("<I", data, map_off)[0]
        items: list[tuple[int, int, int]] = []
        for i in range(map_size):
            off = map_off + 4 + i * 12
            if off + 12 > len(data):
                break
            item_type, _unused, item_count, item_off = struct.unpack_from("<HHII", data, off)
            items.append((item_off, item_type, item_count))
        items.sort(key=lambda x: x[0])
        for idx, (item_off, item_type, _count) in enumerate(items):
            end_off = items[idx + 1][0] if idx + 1 < len(items) else min(file_size, len(data))
            span = max(0, end_off - item_off)
            if item_type == TYPE_CODE_ITEM:
                m.code_item_bytes += span
            elif item_type == TYPE_DEBUG_INFO_ITEM:
                m.debug_info_bytes += span
            elif item_type == TYPE_STRING_DATA_ITEM:
                m.string_data_bytes += span
            elif item_type in (
                TYPE_ANNOTATION_ITEM,
                TYPE_ANNOTATION_SET_ITEM,
                TYPE_ANNOTATION_SET_REF_LIST,
                TYPE_ANNOTATIONS_DIRECTORY_ITEM,
            ):
                m.annotation_bytes += span
            elif item_type == TYPE_CLASS_DATA_ITEM:
                m.class_data_bytes += span
    return m


def desc_to_java_type(desc: str) -> str:
    arr = 0
    i = 0
    while i < len(desc) and desc[i] == "[":
        arr += 1
        i += 1
    rem = desc[i:]
    prim = {
        "V": "void",
        "Z": "boolean",
        "B": "byte",
        "S": "short",
        "C": "char",
        "I": "int",
        "J": "long",
        "F": "float",
        "D": "double",
    }
    if rem in prim:
        base = prim[rem]
    elif rem.startswith("L") and rem.endswith(";"):
        base = rem[1:-1].replace("/", ".")
    else:
        base = rem
    return base + "[]" * arr


def java_type_to_desc(t: str) -> str:
    arr = 0
    while t.endswith("[]"):
        arr += 1
        t = t[:-2]
    prim = {
        "void": "V",
        "boolean": "Z",
        "byte": "B",
        "short": "S",
        "char": "C",
        "int": "I",
        "long": "J",
        "float": "F",
        "double": "D",
    }
    base = prim.get(t, f"L{t.replace('.', '/')};")
    return "[" * arr + base


@dataclass
class DexField:
    name: str
    desc: str
    access: str
    is_static: bool
    annotations: set[str] = field(default_factory=set)


@dataclass
class DexMethod:
    name: str
    desc: str
    access: str
    is_direct: bool
    insns_size: int = 0
    tries_size: int = 0
    annotations: set[str] = field(default_factory=set)


@dataclass
class DexClass:
    desc: str
    java_name: str
    access: str = ""
    superclass: str = ""
    interfaces: list[str] = field(default_factory=list)
    source_file: str | None = None
    fields: list[DexField] = field(default_factory=list)
    methods: list[DexMethod] = field(default_factory=list)
    annotations: set[str] = field(default_factory=set)


@dataclass
class DexSummary:
    classes: dict[str, DexClass] = field(default_factory=dict)  # keyed by java_name (obfuscated)
    dexdump_ok: bool = True
    dexdump_errors: list[str] = field(default_factory=list)


_RE_CLASS_DESC = re.compile(r"^\s*Class descriptor\s*:\s*'([^']+)'")
_RE_ACCESS = re.compile(r"^\s*Access flags\s*:\s*0x[0-9a-fA-F]+\s*\(([^)]*)\)")
_RE_SUPER = re.compile(r"^\s*Superclass\s*:\s*'([^']+)'")
_RE_IFACE = re.compile(r"^\s*#\d+\s*:\s*'([^']+)'")
_RE_SOURCE_FILE = re.compile(r"^\s*source_file_idx\s*:\s*\d+\s*\(([^)]*)\)")
_RE_NAME = re.compile(r"^\s*name\s*:\s*'([^']+)'")
_RE_TYPE = re.compile(r"^\s*type\s*:\s*'([^']+)'")
_RE_ACCESS_MEMBER = re.compile(r"^\s*access\s*:\s*0x[0-9a-fA-F]+\s*\(([^)]*)\)")
_RE_INSNS_SIZE = re.compile(r"^\s*insns size\s*:\s*(\d+)")
_RE_TRIES_SIZE = re.compile(r"^\s*tries\s*:\s*(\d+)")
_RE_ANN_TYPE = re.compile(r"type=(L[^;,\s]+;)")


def parse_dexdump(dex_files: list[Path], dexdump_bin: Path) -> DexSummary:
    summary = DexSummary()
    for df in dex_files:
        rc, out, err, _ = run_cmd([str(dexdump_bin), "-a", "-f", "-h", str(df)], timeout=120)
        if rc != 0:
            summary.dexdump_ok = False
            summary.dexdump_errors.append(f"dexdump failed on {df.name} (rc={rc}): {err[:400]}")
            continue

        cur_cls: DexClass | None = None
        section = ""  # "interfaces", "sfields", "ifields", "dmethods", "vmethods", "ann_cls", "ann_fld", "ann_mth"
        cur_field: DexField | None = None
        cur_method: DexMethod | None = None
        ann_target_member: Any = None

        for line in out.splitlines():
            m = _RE_CLASS_DESC.match(line)
            if m:
                desc = m.group(1)
                jname = desc_to_java_type(desc)
                cur_cls = DexClass(desc=desc, java_name=jname)
                summary.classes[jname] = cur_cls
                section = ""
                cur_field = None
                cur_method = None
                ann_target_member = None
                continue

            if cur_cls is None:
                continue

            stripped = line.strip()
            if stripped == "Interfaces        -":
                section = "interfaces"
                continue
            elif stripped == "Static fields     -":
                section = "sfields"
                cur_field = None
                continue
            elif stripped == "Instance fields   -":
                section = "ifields"
                cur_field = None
                continue
            elif stripped == "Direct methods    -":
                section = "dmethods"
                cur_method = None
                continue
            elif stripped == "Virtual methods   -":
                section = "vmethods"
                cur_method = None
                continue
            elif stripped.startswith("Annotations on class"):
                section = "ann_cls"
                ann_target_member = cur_cls
                continue
            elif stripped.startswith("Annotations on field"):
                section = "ann_fld"
                ann_target_member = None
                continue
            elif stripped.startswith("Annotations on method"):
                section = "ann_mth"
                ann_target_member = None
                continue
            elif stripped.startswith("Annotations on parameter"):
                section = "ann_param"
                continue

            if section == "":
                m_acc = _RE_ACCESS.match(line)
                if m_acc:
                    cur_cls.access = m_acc.group(1).strip()
                    continue
                m_sup = _RE_SUPER.match(line)
                if m_sup:
                    cur_cls.superclass = desc_to_java_type(m_sup.group(1))
                    continue
                m_sf = _RE_SOURCE_FILE.match(line)
                if m_sf:
                    sf = m_sf.group(1).strip()
                    cur_cls.source_file = None if sf == "unknown" else sf
                    continue
            elif section == "interfaces":
                m_if = _RE_IFACE.match(line)
                if m_if:
                    cur_cls.interfaces.append(desc_to_java_type(m_if.group(1)))
            elif section in ("sfields", "ifields"):
                if stripped.startswith("#"):
                    cur_field = DexField(name="", desc="", access="", is_static=(section == "sfields"))
                    cur_cls.fields.append(cur_field)
                    continue
                if cur_field is not None:
                    mn = _RE_NAME.match(line)
                    if mn:
                        cur_field.name = mn.group(1)
                        continue
                    mt = _RE_TYPE.match(line)
                    if mt:
                        cur_field.desc = mt.group(1)
                        continue
                    ma = _RE_ACCESS_MEMBER.match(line)
                    if ma:
                        cur_field.access = ma.group(1).strip()
                        continue
            elif section in ("dmethods", "vmethods"):
                if stripped.startswith("#"):
                    cur_method = DexMethod(name="", desc="", access="", is_direct=(section == "dmethods"))
                    cur_cls.methods.append(cur_method)
                    continue
                if cur_method is not None:
                    mn = _RE_NAME.match(line)
                    if mn:
                        cur_method.name = mn.group(1)
                        continue
                    mt = _RE_TYPE.match(line)
                    if mt:
                        cur_method.desc = mt.group(1)
                        continue
                    ma = _RE_ACCESS_MEMBER.match(line)
                    if ma:
                        cur_method.access = ma.group(1).strip()
                        continue
                    mi = _RE_INSNS_SIZE.match(line)
                    if mi:
                        cur_method.insns_size = int(mi.group(1))
                        continue
                    mtr = _RE_TRIES_SIZE.match(line)
                    if mtr:
                        cur_method.tries_size = int(mtr.group(1))
                        continue
            elif section == "ann_cls":
                for ann_t in _RE_ANN_TYPE.findall(line):
                    cur_cls.annotations.add(desc_to_java_type(ann_t))
            elif section == "ann_fld":
                # dexdump format: "Annotations on field #N 'name' ..." or next lines with type=L...;
                for ann_t in _RE_ANN_TYPE.findall(line):
                    cur_cls.annotations.add(f"@field:{desc_to_java_type(ann_t)}")
            elif section == "ann_mth":
                for ann_t in _RE_ANN_TYPE.findall(line):
                    cur_cls.annotations.add(f"@method:{desc_to_java_type(ann_t)}")

            # Catch source_file_idx even after vmethods
            m_sf = _RE_SOURCE_FILE.match(line)
            if m_sf:
                sf = m_sf.group(1).strip()
                cur_cls.source_file = None if sf == "unknown" else sf

    return summary


@dataclass
class MappingInfo:
    orig_to_obf: dict[str, str] = field(default_factory=dict)
    obf_to_orig: dict[str, str] = field(default_factory=dict)
    # (obf_class, obf_field_name) -> set of (orig_type, orig_field_name)
    obf_field_to_orig: dict[tuple[str, str], set[tuple[str, str]]] = field(default_factory=dict)
    # (obf_class, obf_method_name) -> set of (orig_ret, orig_name, orig_args_str)
    obf_method_to_orig: dict[tuple[str, str], set[tuple[str, str, str]]] = field(default_factory=dict)
    synthesized_classes: set[str] = field(default_factory=set)  # orig names
    synthesized_methods: int = 0
    outline_count: int = 0
    outline_callsite_count: int = 0
    has_map_id: bool = False
    has_map_hash: bool = False
    compiler_id: str | None = None


_RE_MAP_CLASS = re.compile(r"^([^\s#][^:]*?)\s+->\s+([^:]+):$")
_RE_MAP_METHOD = re.compile(
    r"^\s+(?:(\d+):(\d+):)?([^\s:]+)\s+([^\s(]+)\(([^)]*)\)(?::(\d+)(?::(\d+))?)?\s+->\s+(\S+)$"
)
_RE_MAP_FIELD = re.compile(r"^\s+([^\s:]+)\s+([^\s(]+)\s+->\s+(\S+)$")


def parse_mapping(mapping_path: Path | None) -> MappingInfo:
    info = MappingInfo()
    if not mapping_path or not mapping_path.is_file():
        return info

    cur_orig_cls: str | None = None
    cur_obf_cls: str | None = None
    last_kind = ""  # "class" or "member"

    for raw in mapping_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("#"):
            if "compiler:" in raw:
                info.compiler_id = raw.split("compiler:", 1)[1].strip()
            if "pg_map_id:" in raw:
                info.has_map_id = True
            if "pg_map_hash:" in raw:
                info.has_map_hash = True
            continue
        stripped = raw.strip()
        if stripped.startswith("#"):
            if '"com.android.tools.r8.synthesized"' in stripped:
                if last_kind == "class" and cur_orig_cls:
                    info.synthesized_classes.add(cur_orig_cls)
                else:
                    info.synthesized_methods += 1
            elif '"com.android.tools.r8.outline"' in stripped:
                info.outline_count += 1
            elif '"com.android.tools.r8.outlineCallsite"' in stripped:
                info.outline_callsite_count += 1
            continue

        mc = _RE_MAP_CLASS.match(raw)
        if mc:
            cur_orig_cls = mc.group(1).strip()
            cur_obf_cls = mc.group(2).strip()
            info.orig_to_obf[cur_orig_cls] = cur_obf_cls
            info.obf_to_orig[cur_obf_cls] = cur_orig_cls
            last_kind = "class"
            continue

        if cur_obf_cls is None:
            continue

        mm = _RE_MAP_METHOD.match(raw)
        if mm:
            ret_t, orig_name, args_s, obf_name = mm.group(3), mm.group(4), mm.group(5), mm.group(8)
            info.obf_method_to_orig.setdefault((cur_obf_cls, obf_name), set()).add(
                (ret_t, orig_name, args_s)
            )
            last_kind = "member"
            continue

        mf = _RE_MAP_FIELD.match(raw)
        if mf:
            ftype, orig_name, obf_name = mf.group(1), mf.group(2), mf.group(3)
            info.obf_field_to_orig.setdefault((cur_obf_cls, obf_name), set()).add(
                (ftype, orig_name)
            )
            last_kind = "member"
            continue

    return info


def verify_mapping_hash(mapping_path: Path | None, toolchain: Toolchain) -> tuple[bool, str]:
    if not mapping_path or not mapping_path.is_file():
        return False, "mapping file missing"
    rc, out, err, _ = run_cmd(
        [
            "java",
            "-cp",
            str(toolchain.r8_jar),
            "com.android.tools.r8.retrace.Retrace",
            "--verify-mapping-file-hash",
            str(mapping_path),
        ],
        timeout=60,
    )
    return rc == 0, (out + err).strip()


def _is_synthetic_class_name(name: str, synthesized: set[str]) -> bool:
    if name in synthesized:
        return True
    return (
        "$$ExternalSynthetic" in name
        or "$r8x$" in name
        or "R8$$" in name
        or "$$SyntheticClass" in name
        or "-$$Lambda$" in name
    )


def _unmap_type_name(obf_java_name: str, mp: MappingInfo) -> str:
    arr = 0
    base = obf_java_name
    while base.endswith("[]"):
        arr += 1
        base = base[:-2]
    orig = mp.obf_to_orig.get(base, base)
    return orig + "[]" * arr


def _unmap_method_desc(desc: str, mp: MappingInfo) -> str:
    # desc looks like "(La/b;I)Lc/d;"
    if not desc.startswith("(") or ")" not in desc:
        return desc
    args_part, ret_part = desc[1:].split(")", 1)
    out_args: list[str] = []
    i = 0
    while i < len(args_part):
        start = i
        while i < len(args_part) and args_part[i] == "[":
            i += 1
        if i < len(args_part) and args_part[i] == "L":
            end = args_part.index(";", i) + 1
            jtype = _unmap_type_name(desc_to_java_type(args_part[start:end]), mp)
            out_args.append(jtype)
            i = end
        else:
            jtype = desc_to_java_type(args_part[start : i + 1])
            out_args.append(jtype)
            i += 1
    ret_j = _unmap_type_name(desc_to_java_type(ret_part), mp)
    return f"({','.join(out_args)}){ret_j}"


def _extract_orig_class_set(dex: DexSummary, mp: MappingInfo) -> tuple[dict[str, DexClass], set[str]]:
    """Return (non_synthetic_orig_name -> DexClass, synthetic_orig_names)."""
    regular: dict[str, DexClass] = {}
    synth: set[str] = set()
    for obf_name, cls in dex.classes.items():
        orig_name = mp.obf_to_orig.get(obf_name, obf_name)
        if _is_synthetic_class_name(orig_name, mp.synthesized_classes):
            synth.add(orig_name)
        else:
            regular[orig_name] = cls
    return regular, synth


def _orig_member_sets(cls: DexClass, mp: MappingInfo) -> tuple[set[str], set[str]]:
    """Return normalized (orig_fields, orig_methods) sets for a class."""
    fields: set[str] = set()
    for f in cls.fields:
        mapped = mp.obf_field_to_orig.get((cls.java_name, f.name))
        if mapped:
            for ft, fn in mapped:
                fields.add(f"{ft} {fn}")
        else:
            ft = _unmap_type_name(desc_to_java_type(f.desc), mp)
            fields.add(f"{ft} {f.name}")

    methods: set[str] = set()
    for m in cls.methods:
        if m.name in ("<init>", "<clinit>"):
            methods.add(f"{m.name}{_unmap_method_desc(m.desc, mp)}")
            continue
        mapped = mp.obf_method_to_orig.get((cls.java_name, m.name))
        if mapped:
            for ret_t, orig_n, args_s in mapped:
                # Filter out inlined foreign frames (which have dots in orig_n)
                if "." in orig_n:
                    continue
                methods.add(f"{orig_n}({args_s}){ret_t}")
        else:
            methods.add(f"{m.name}{_unmap_method_desc(m.desc, mp)}")
    return fields, methods


def _normalize_service_file(content: str, mp: MappingInfo) -> list[str]:
    lines: list[str] = []
    for raw in content.splitlines():
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        lines.append(mp.obf_to_orig.get(s, s))
    return sorted(lines)


def compare_data_resources(
    oracle_zip: Path | None,
    oracle_map: MappingInfo,
    r8x_zip: Path | None,
    r8x_map: MappingInfo,
) -> dict[str, Any]:
    def read_zip(p: Path | None) -> dict[str, bytes]:
        if not p or not p.is_file():
            return {}
        out: dict[str, bytes] = {}
        with zipfile.ZipFile(p, "r") as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    out[info.filename] = zf.read(info.filename)
        return out

    o_files = read_zip(oracle_zip)
    x_files = read_zip(r8x_zip)

    # Normalize META-INF/services/<iface> filename via mapping too
    def norm_entries(files: dict[str, bytes], mp: MappingInfo) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for k, v in files.items():
            if k.startswith("META-INF/services/"):
                svc_obf = k[len("META-INF/services/") :]
                svc_orig = mp.obf_to_orig.get(svc_obf, svc_obf)
                res[f"META-INF/services/{svc_orig}"] = {
                    "raw_key": k,
                    "providers_orig": _normalize_service_file(v.decode("utf-8", errors="replace"), mp),
                    "providers_raw": [ln.strip() for ln in v.decode("utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")],
                }
            else:
                res[k] = {"len": len(v), "preview": v[:128].decode("utf-8", errors="replace")}
        return res

    on = norm_entries(o_files, oracle_map)
    xn = norm_entries(x_files, r8x_map)
    only_oracle = sorted(set(on) - set(xn))
    only_r8x = sorted(set(xn) - set(on))
    content_diffs: dict[str, Any] = {}
    for k in sorted(set(on) & set(xn)):
        if k.startswith("META-INF/services/"):
            if on[k]["providers_orig"] != xn[k]["providers_orig"]:
                content_diffs[k] = {"oracle": on[k], "r8x": xn[k]}
        else:
            if o_files.get(k) != x_files.get(k):
                content_diffs[k] = {"oracle_len": len(o_files.get(k, b"")), "r8x_len": len(x_files.get(k, b""))}
    return {
        "only_in_oracle": only_oracle,
        "only_in_r8x": only_r8x,
        "content_diffs": content_diffs,
    }


# --- Kotlin @kotlin.Metadata binary DEX extractor + KotlinClassMetadata.readStrict validator ---

def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return result, pos


def _read_mutf8_string(data: bytes, string_data_off: int) -> str:
    _utf16_len, pos = _read_uleb128(data, string_data_off)
    end = data.index(0, pos)
    raw = data[pos:end]
    # Decode MUTF-8 (handles 0xC0 0x80 -> NUL and surrogate pairs)
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == 0xC0 and i + 1 < n and raw[i + 1] == 0x80:
            out.append(0)
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return out.decode("utf-8", errors="surrogatepass")


def _parse_encoded_value(data: bytes, pos: int, strings: list[str]) -> tuple[Any, int]:
    header = data[pos]
    pos += 1
    val_type = header & 0x1F
    val_arg = (header >> 5) & 0x07

    if val_type == 0x00:  # BYTE
        v = struct.unpack_from("<b", data, pos)[0]
        return v, pos + 1
    elif val_type in (0x02, 0x04, 0x06):  # SHORT, INT, LONG (signed)
        sz = val_arg + 1
        b = data[pos : pos + sz]
        return int.from_bytes(b, "little", signed=True), pos + sz
    elif val_type in (0x03, 0x17, 0x18, 0x19, 0x1A, 0x1B):  # CHAR, STRING, TYPE, FIELD, METHOD, ENUM (unsigned)
        sz = val_arg + 1
        v = int.from_bytes(data[pos : pos + sz], "little", signed=False)
        if val_type == 0x17:
            return strings[v], pos + sz
        return v, pos + sz
    elif val_type in (0x10, 0x11):  # FLOAT, DOUBLE
        sz = val_arg + 1
        return data[pos : pos + sz], pos + sz
    elif val_type == 0x1C:  # ARRAY
        count, pos = _read_uleb128(data, pos)
        arr = []
        for _ in range(count):
            elem, pos = _parse_encoded_value(data, pos, strings)
            arr.append(elem)
        return arr, pos
    elif val_type == 0x1D:  # ANNOTATION
        _tid, pos = _read_uleb128(data, pos)
        count, pos = _read_uleb128(data, pos)
        for _ in range(count):
            _nid, pos = _read_uleb128(data, pos)
            _, pos = _parse_encoded_value(data, pos, strings)
        return None, pos
    elif val_type == 0x1E:  # NULL
        return None, pos
    elif val_type == 0x1F:  # BOOLEAN
        return bool(val_arg), pos
    else:
        sz = val_arg + 1
        return data[pos : pos + sz], pos + sz


def extract_kotlin_metadata_from_dex(dex_files: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in dex_files:
        data = path.read_bytes()
        if len(data) < 0x70 or data[:4] != b"dex\n":
            continue
        str_cnt, str_off = struct.unpack_from("<II", data, 0x38)
        type_cnt, type_off = struct.unpack_from("<II", data, 0x40)
        cls_cnt, cls_off = struct.unpack_from("<II", data, 0x60)

        strings = [
            _read_mutf8_string(data, struct.unpack_from("<I", data, str_off + i * 4)[0])
            for i in range(str_cnt)
        ]
        types = [
            strings[struct.unpack_from("<I", data, type_off + i * 4)[0]]
            for i in range(type_cnt)
        ]

        km_type_idx = None
        for idx, t in enumerate(types):
            if t == "Lkotlin/Metadata;":
                km_type_idx = idx
                break
        if km_type_idx is None:
            continue

        for i in range(cls_cnt):
            base = cls_off + i * 32
            class_idx, _acc, _sup, _ifaces, _sf, ann_dir_off, _cd, _sv = struct.unpack_from("<IIIIIIII", data, base)
            if ann_dir_off == 0:
                continue
            cls_ann_set_off = struct.unpack_from("<I", data, ann_dir_off)[0]
            if cls_ann_set_off == 0:
                continue
            aset_size = struct.unpack_from("<I", data, cls_ann_set_off)[0]
            for j in range(aset_size):
                ann_item_off = struct.unpack_from("<I", data, cls_ann_set_off + 4 + j * 4)[0]
                # byte visibility + encoded_annotation
                pos = ann_item_off + 1
                tid, pos = _read_uleb128(data, pos)
                if tid != km_type_idx:
                    continue
                elem_cnt, pos = _read_uleb128(data, pos)
                fields: dict[str, Any] = {}
                for _ in range(elem_cnt):
                    name_idx, pos = _read_uleb128(data, pos)
                    val, pos = _parse_encoded_value(data, pos, strings)
                    fields[strings[name_idx]] = val
                records.append(
                    {
                        "class": desc_to_java_type(types[class_idx]),
                        "k": fields.get("k", 1),
                        "mv": fields.get("mv", []),
                        "d1": fields.get("d1", []),
                        "d2": fields.get("d2", []),
                        "xs": fields.get("xs", ""),
                        "pn": fields.get("pn", ""),
                        "xi": fields.get("xi", 0),
                    }
                )
    return records


_VERIFY_KM_JAVA = r"""
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import kotlin.Metadata;
import kotlin.metadata.jvm.KotlinClassMetadata;

public class VerifyKmBatch {
    private static String unescape(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 5 < s.length() && s.charAt(i + 1) == 'u') {
                sb.append((char) Integer.parseInt(s.substring(i + 2, i + 6), 16));
                i += 5;
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(args[0]), StandardCharsets.UTF_8));
        String line;
        int total = 0, ok = 0, fail = 0;
        while ((line = br.readLine()) != null) {
            if (line.isEmpty()) continue;
            total++;
            String[] parts = line.split("\t", -1);
            String cls = parts[0];
            int k = Integer.parseInt(parts[1]);
            int[] mv = parts[2].isEmpty() ? new int[0] : Arrays.stream(parts[2].split(",")).mapToInt(Integer::parseInt).toArray();
            String[] d1 = parts[3].isEmpty() ? new String[0] : Arrays.stream(parts[3].split("\u0001", -1)).map(VerifyKmBatch::unescape).toArray(String[]::new);
            String[] d2 = parts[4].isEmpty() ? new String[0] : Arrays.stream(parts[4].split("\u0001", -1)).map(VerifyKmBatch::unescape).toArray(String[]::new);
            String xs = unescape(parts[5]);
            String pn = unescape(parts[6]);
            int xi = Integer.parseInt(parts[7]);
            Metadata md = kotlin.metadata.jvm.JvmMetadataUtil.Metadata(k, mv, d1, d2, xs, pn, xi);
            try {
                KotlinClassMetadata km = KotlinClassMetadata.readStrict(md);
                ok++;
                System.out.println("OK\t" + cls + "\t" + km.getClass().getSimpleName());
            } catch (Throwable t) {
                fail++;
                System.out.println("FAIL\t" + cls + "\t" + t.getClass().getName() + ": " + t.getMessage());
            }
        }
        System.out.println("SUMMARY\ttotal=" + total + "\tok=" + ok + "\tfail=" + fail);
    }
}
"""


def _escape_km_str(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if ch in ("\\", "\t", "\n", "\r", "\x01") or code < 0x20 or code >= 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def validate_kotlin_metadata(dex_files: list[Path], toolchain: Toolchain) -> dict[str, Any]:
    records = extract_kotlin_metadata_from_dex(dex_files)
    if not records:
        return {"total": 0, "ok": 0, "fail": 0, "failures": [], "classes": []}
    if not toolchain.kotlin_metadata_cp:
        return {
            "total": len(records),
            "ok": 0,
            "fail": 0,
            "skipped": "kotlin-metadata-jvm jar unavailable",
            "classes": [r["class"] for r in records],
            "failures": [],
        }

    cache = toolchain.helper_cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    cls_file = cache / "VerifyKmBatch.class"
    src_file = cache / "VerifyKmBatch.java"
    cp_str = os.pathsep.join(toolchain.kotlin_metadata_cp)
    if not cls_file.is_file():
        src_file.write_text(_VERIFY_KM_JAVA, encoding="utf-8")
        rc, out, err, _ = run_cmd(["javac", "-cp", cp_str, "-d", str(cache), str(src_file)], timeout=60)
        if rc != 0:
            return {
                "total": len(records),
                "ok": 0,
                "fail": len(records),
                "failures": [f"VerifyKmBatch compile failed: {err}"],
                "classes": [r["class"] for r in records],
            }

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as tf:
        tsv_path = Path(tf.name)
        for r in records:
            mv_s = ",".join(str(x) for x in r["mv"])
            d1_s = "\x01".join(_escape_km_str(str(x)) for x in r["d1"])
            d2_s = "\x01".join(_escape_km_str(str(x)) for x in r["d2"])
            tf.write(
                f"{r['class']}\t{r['k']}\t{mv_s}\t{d1_s}\t{d2_s}\t"
                f"{_escape_km_str(str(r['xs']))}\t{_escape_km_str(str(r['pn']))}\t{r['xi']}\n"
            )
    try:
        rc, out, err, _ = run_cmd(
            ["java", "-cp", f"{cache}{os.pathsep}{cp_str}", "VerifyKmBatch", str(tsv_path)],
            timeout=60,
        )
    finally:
        tsv_path.unlink(missing_ok=True)

    ok_cnt = 0
    fail_cnt = 0
    failures: list[str] = []
    if rc != 0:
        fail_cnt = len(records)
        failures.append(f"VerifyKmBatch exited rc={rc}: {err[:400]}")
    else:
        for line in out.splitlines():
            if line.startswith("OK\t"):
                ok_cnt += 1
            elif line.startswith("FAIL\t"):
                fail_cnt += 1
                failures.append(line[5:])

    return {
        "total": len(records),
        "ok": ok_cnt,
        "fail": fail_cnt,
        "failures": failures,
        "classes": [r["class"] for r in records],
        "d2_by_class": {r["class"]: r["d2"] for r in records},
    }


def _check_art_profile_against_dex(profile_path: Path, dex: DexSummary) -> dict[str, Any]:
    lines = [
        ln.strip()
        for ln in profile_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    dangling_classes: list[str] = []
    dangling_methods: list[str] = []
    for ln in lines:
        # Strip leading H/S/P flags
        i = 0
        while i < len(ln) and ln[i] in "HSP":
            i += 1
        body = ln[i:]
        if "->" in body:
            cls_desc, meth_sig = body.split("->", 1)
            jcls = desc_to_java_type(cls_desc)
            dc = dex.classes.get(jcls)
            if dc is None:
                dangling_classes.append(ln)
                continue
            mname, mdesc = meth_sig.split("(", 1)
            mdesc = "(" + mdesc
            if not any(m.name == mname and m.desc == mdesc for m in dc.methods):
                dangling_methods.append(ln)
        elif body.startswith("L") and body.endswith(";"):
            jcls = desc_to_java_type(body)
            if jcls not in dex.classes:
                dangling_classes.append(ln)
    return {
        "rule_count": len(lines),
        "dangling_classes": dangling_classes,
        "dangling_methods": dangling_methods,
    }


def compare_art_profiles(
    oracle_prof: Path | None,
    oracle_dex: DexSummary,
    r8x_prof: Path | None,
    r8x_dex: DexSummary,
) -> dict[str, Any] | None:
    if not oracle_prof and not r8x_prof:
        return None
    res: dict[str, Any] = {}
    if oracle_prof and oracle_prof.is_file():
        res["oracle"] = _check_art_profile_against_dex(oracle_prof, oracle_dex)
    else:
        res["oracle"] = {"missing": True}
    if r8x_prof and r8x_prof.is_file():
        res["r8x"] = _check_art_profile_against_dex(r8x_prof, r8x_dex)
    else:
        res["r8x"] = {"missing": True}
    return res


def compare_android_resources(
    oracle_ap: Path | None,
    r8x_ap: Path | None,
    toolchain: Toolchain,
) -> dict[str, Any] | None:
    if not oracle_ap and not r8x_ap:
        return None

    def inspect_ap(ap: Path | None) -> dict[str, Any]:
        if not ap or not ap.is_file():
            return {"missing": True}
        with zipfile.ZipFile(ap, "r") as zf:
            files = sorted(i.filename for i in zf.infolist() if not i.is_dir())
        # Convert proto to binary if resources.pb present, then aapt2 dump resources
        with tempfile.TemporaryDirectory(prefix="r8x_diff_ap_") as td:
            tdp = Path(td)
            target_ap = ap
            if "resources.pb" in files:
                bin_ap = tdp / "bin.ap_"
                rc_c, out_c, err_c, _ = run_cmd(
                    [str(toolchain.aapt2), "convert", "--output-format", "binary", "-o", str(bin_ap), str(ap)],
                    timeout=60,
                )
                if rc_c != 0:
                    return {
                        "size_bytes": ap.stat().st_size,
                        "file_count": len(files),
                        "files": files,
                        "aapt2_ok": False,
                        "aapt2_error": (out_c + err_c).strip()[:500],
                    }
                target_ap = bin_ap
            rc_d, out_d, err_d, _ = run_cmd([str(toolchain.aapt2), "dump", "resources", str(target_ap)], timeout=60)
            if rc_d != 0:
                return {
                    "size_bytes": ap.stat().st_size,
                    "file_count": len(files),
                    "files": files,
                    "aapt2_ok": False,
                    "aapt2_error": (out_d + err_d).strip()[:500],
                }
            # Extract live resource entries (those that have at least one value line under resource 0x...)
            live_ids: set[str] = set()
            cur_res: str | None = None
            for ln in out_d.splitlines():
                m = re.match(r"^\s*resource\s+(0x[0-9a-fA-F]+)\s+(\S+)", ln)
                if m:
                    cur_res = f"{m.group(1)} {m.group(2)}"
                elif cur_res and ln.strip().startswith("("):
                    live_ids.add(cur_res)
            return {
                "size_bytes": ap.stat().st_size,
                "file_count": len(files),
                "files": files,
                "aapt2_ok": True,
                "live_resource_count": len(live_ids),
                "live_resources": sorted(live_ids),
            }

    oi = inspect_ap(oracle_ap)
    xi = inspect_ap(r8x_ap)
    o_files = set(oi.get("files", []))
    x_files = set(xi.get("files", []))
    o_res = set(oi.get("live_resources", []))
    x_res = set(xi.get("live_resources", []))
    return {
        "oracle": {k: v for k, v in oi.items() if k not in ("files", "live_resources")},
        "r8x": {k: v for k, v in xi.items() if k not in ("files", "live_resources")},
        "files_only_in_oracle": sorted(o_files - x_files),
        "files_only_in_r8x": sorted(x_files - o_files),
        "resources_only_in_oracle": sorted(o_res - x_res),
        "resources_only_in_r8x": sorted(x_res - o_res),
    }


def diff_structural(
    oracle_run: ToolRun,
    r8x_run: ToolRun,
    toolchain: Toolchain,
    check_kotlin_metadata: bool = True,
    max_member_diffs: int = 40,
) -> dict[str, Any]:
    o_metrics = compute_dex_metrics(oracle_run.dex_files)
    x_metrics = compute_dex_metrics(r8x_run.dex_files)

    o_dex = parse_dexdump(oracle_run.dex_files, toolchain.dexdump)
    x_dex = parse_dexdump(r8x_run.dex_files, toolchain.dexdump)

    o_map = parse_mapping(oracle_run.mapping_file)
    x_map = parse_mapping(r8x_run.mapping_file)

    o_reg, o_synth = _extract_orig_class_set(o_dex, o_map)
    x_reg, x_synth = _extract_orig_class_set(x_dex, x_map)

    classes_only_in_oracle = sorted(set(o_reg) - set(x_reg))
    classes_only_in_r8x = sorted(set(x_reg) - set(o_reg))
    shared_classes = sorted(set(o_reg) & set(x_reg))

    obfuscation_diffs: list[dict[str, Any]] = []
    member_diffs: dict[str, Any] = {}
    annotation_diffs: dict[str, Any] = {}
    source_file_diffs: dict[str, Any] = {}

    for orig in shared_classes:
        oc = o_reg[orig]
        xc = x_reg[orig]

        o_renamed = oc.java_name != orig
        x_renamed = xc.java_name != orig
        if o_renamed != x_renamed:
            obfuscation_diffs.append(
                {
                    "class": orig,
                    "oracle_obf": oc.java_name,
                    "r8x_obf": xc.java_name,
                    "oracle_renamed": o_renamed,
                    "r8x_renamed": x_renamed,
                }
            )

        if len(member_diffs) < max_member_diffs:
            o_f, o_m = _orig_member_sets(oc, o_map)
            x_f, x_m = _orig_member_sets(xc, x_map)
            f_only_o = sorted(o_f - x_f)
            f_only_x = sorted(x_f - o_f)
            m_only_o = sorted(o_m - x_m)
            m_only_x = sorted(x_m - o_m)
            if f_only_o or f_only_x or m_only_o or m_only_x:
                member_diffs[orig] = {
                    "fields_only_in_oracle": f_only_o,
                    "fields_only_in_r8x": f_only_x,
                    "methods_only_in_oracle": m_only_o,
                    "methods_only_in_r8x": m_only_x,
                }

        # Compare normalized annotations (unmapping custom annotation names)
        o_anns = {_unmap_type_name(a.split(":", 1)[-1], o_map) if ":" not in a else f"{a.split(':',1)[0]}:{_unmap_type_name(a.split(':',1)[1], o_map)}" for a in oc.annotations}
        x_anns = {_unmap_type_name(a.split(":", 1)[-1], x_map) if ":" not in a else f"{a.split(':',1)[0]}:{_unmap_type_name(a.split(':',1)[1], x_map)}" for a in xc.annotations}
        if o_anns != x_anns:
            annotation_diffs[orig] = {
                "only_in_oracle": sorted(o_anns - x_anns),
                "only_in_r8x": sorted(x_anns - o_anns),
            }

        if oc.source_file != xc.source_file:
            source_file_diffs[orig] = {"oracle": oc.source_file, "r8x": xc.source_file}

    o_hash_ok, o_hash_msg = verify_mapping_hash(oracle_run.mapping_file, toolchain)
    x_hash_ok, x_hash_msg = verify_mapping_hash(r8x_run.mapping_file, toolchain)

    km_diff = None
    if check_kotlin_metadata:
        o_km = validate_kotlin_metadata(oracle_run.dex_files, toolchain)
        x_km = validate_kotlin_metadata(r8x_run.dex_files, toolchain)
        if o_km["total"] > 0 or x_km["total"] > 0:
            o_km_orig = sorted(o_map.obf_to_orig.get(c, c) for c in o_km["classes"])
            x_km_orig = sorted(x_map.obf_to_orig.get(c, c) for c in x_km["classes"])
            km_diff = {
                "oracle": {k: v for k, v in o_km.items() if k != "d2_by_class"},
                "r8x": {k: v for k, v in x_km.items() if k != "d2_by_class"},
                "metadata_only_in_oracle": sorted(set(o_km_orig) - set(x_km_orig)),
                "metadata_only_in_r8x": sorted(set(x_km_orig) - set(o_km_orig)),
            }

    res_diff = compare_data_resources(oracle_run.res_jar, o_map, r8x_run.res_jar, x_map)
    prof_diff = compare_art_profiles(oracle_run.art_profile_out, o_dex, r8x_run.art_profile_out, x_dex)
    ap_diff = compare_android_resources(oracle_run.shrunk_resources_out, r8x_run.shrunk_resources_out, toolchain)

    return {
        "metrics": {
            "oracle": o_metrics.to_dict(),
            "r8x": x_metrics.to_dict(),
            "delta_bytes": x_metrics.total_bytes - o_metrics.total_bytes,
        },
        "dexdump_ok": {"oracle": o_dex.dexdump_ok, "r8x": x_dex.dexdump_ok},
        "dexdump_errors": {"oracle": o_dex.dexdump_errors, "r8x": x_dex.dexdump_errors},
        "mapping": {
            "oracle": {
                "hash_ok": o_hash_ok,
                "hash_msg": o_hash_msg,
                "mapped_classes": len(o_map.orig_to_obf),
                "synthesized_classes": len(o_map.synthesized_classes),
                "synthesized_methods": o_map.synthesized_methods,
                "outline_count": o_map.outline_count,
                "outline_callsite_count": o_map.outline_callsite_count,
            },
            "r8x": {
                "hash_ok": x_hash_ok,
                "hash_msg": x_hash_msg,
                "mapped_classes": len(x_map.orig_to_obf),
                "synthesized_classes": len(x_map.synthesized_classes),
                "synthesized_methods": x_map.synthesized_methods,
                "outline_count": x_map.outline_count,
                "outline_callsite_count": x_map.outline_callsite_count,
            },
        },
        "classes": {
            "shared_count": len(shared_classes),
            "only_in_oracle": classes_only_in_oracle,
            "only_in_r8x": classes_only_in_r8x,
            "synthesized_oracle_count": len(o_synth),
            "synthesized_r8x_count": len(x_synth),
        },
        "obfuscation_diffs": obfuscation_diffs,
        "member_diffs": member_diffs,
        "annotation_diffs": annotation_diffs,
        "source_file_diffs": source_file_diffs,
        "data_resources": res_diff,
        "kotlin_metadata": km_diff,
        "art_profile": prof_diff,
        "android_resources": ap_diff,
    }
