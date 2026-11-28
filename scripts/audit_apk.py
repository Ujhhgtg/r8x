#!/usr/bin/env python3
"""Deep static APK verifier: full-bytecode Dalvik link/access/opcode validation,
concrete abstract-method completeness, manifest components, ServiceLoader/Xposed contracts,
and XML layout/resource custom class retention against android.jar."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import re
import struct
import subprocess
import zipfile
from pathlib import Path

from _common import find_android_build_tools

ACC_PUBLIC = 0x0001
ACC_PRIVATE = 0x0002
ACC_PROTECTED = 0x0004
ACC_STATIC = 0x0008
ACC_SYNCHRONIZED = 0x0020
ACC_VOLATILE = 0x0040
ACC_NATIVE = 0x0100
ACC_INTERFACE = 0x0200
ACC_ABSTRACT = 0x0400
DEX_ACC_DECLARED_SYNCHRONIZED = 0x20000

# Dalvik instruction lengths in 16-bit code units (standard DEX 039 opcode widths).
INSN_LEN = [1] * 256
for _op in (
    0x02, 0x05, 0x08, 0x13, 0x15, 0x16, 0x19, 0x1A, 0x1C, 0x1F, 0x20, 0x22, 0x23,
    0x29, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x3B, 0x3C, 0x3D,
):
    INSN_LEN[_op] = 2
for _op in range(0x44, 0x6E):
    INSN_LEN[_op] = 2
for _op in range(0x90, 0xB0):
    INSN_LEN[_op] = 2
for _op in range(0xD0, 0xE3):
    INSN_LEN[_op] = 2
for _op in (
    0x03, 0x06, 0x09, 0x14, 0x17, 0x1B, 0x24, 0x25, 0x26, 0x2A, 0x2B, 0x2C, 0x6E,
    0x6F, 0x70, 0x71, 0x72, 0x74, 0x75, 0x76, 0x77, 0x78,
):
    INSN_LEN[_op] = 3
INSN_LEN[0x18] = 5
INSN_LEN[0xFA] = 4
INSN_LEN[0xFB] = 4
INSN_LEN[0xFC] = 3
INSN_LEN[0xFD] = 3
INSN_LEN[0xFE] = 2
INSN_LEN[0xFF] = 2


def find_android_jar(build_tools: Path, badging: str | None = None) -> Path:
    sdk_root = build_tools.parent.parent
    platforms_dir = sdk_root / "platforms"
    if not platforms_dir.is_dir():
        raise RuntimeError(f"missing Android platforms dir: {platforms_dir}")

    if badging:
        m = re.search(r"compileSdkVersion='([^']+)'", badging)
        if m:
            candidate = platforms_dir / f"android-{m.group(1)}" / "android.jar"
            if candidate.is_file():
                return candidate
        m2 = re.search(r"platformBuildVersionName='([^']+)'", badging)
        if m2:
            candidate = platforms_dir / f"android-{m2.group(1)}" / "android.jar"
            if candidate.is_file():
                return candidate

    candidates = [
        p / "android.jar"
        for p in platforms_dir.iterdir()
        if p.is_dir() and (p / "android.jar").is_file()
    ]
    if not candidates:
        raise RuntimeError(f"no android.jar found under {platforms_dir}")
    return sorted(
        candidates,
        key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.name)],
    )[-1]


def _parse_class_header_and_members(data: bytes):
    pos = 8
    cp_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    cp: list[object] = [None] * cp_count
    i = 1
    while i < cp_count:
        tag = data[pos]
        pos += 1
        if tag == 1:
            ln = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            cp[i] = data[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
            pos += 4
        elif tag in (5, 6):
            pos += 8
            i += 1
        elif tag in (7, 8, 16, 19, 20):
            cp[i] = struct.unpack_from(">H", data, pos)[0]
            pos += 2
        elif tag == 15:
            pos += 3
        else:
            break
        i += 1

    acc, this_i, sup_i, iface_cnt = struct.unpack_from(">HHHH", data, pos)
    pos += 8

    def cls_name(idx: int) -> str | None:
        if idx == 0:
            return None
        u = cp[idx]
        return cp[u] if isinstance(u, int) and u < cp_count else None  # type: ignore[return-value]

    this_cls = cls_name(this_i)
    sup_cls = cls_name(sup_i)
    ifaces: list[str] = []
    for _ in range(iface_cnt):
        ii = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        n = cls_name(ii)
        if n:
            ifaces.append(n)

    fields: dict[tuple[str, str], int] = {}
    f_cnt = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    for _ in range(f_cnt):
        fa, fn, fd, ac = struct.unpack_from(">HHHH", data, pos)
        pos += 8
        fields[(cp[fn], cp[fd])] = fa  # type: ignore[index]
        for _ in range(ac):
            _, al = struct.unpack_from(">HI", data, pos)
            pos += 6 + al

    methods: dict[tuple[str, str], int] = {}
    m_cnt = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    for _ in range(m_cnt):
        ma, mn, md, ac = struct.unpack_from(">HHHH", data, pos)
        pos += 8
        methods[(cp[mn], cp[md])] = ma  # type: ignore[index]
        for _ in range(ac):
            _, al = struct.unpack_from(">HI", data, pos)
            pos += 6 + al

    return this_cls, acc, sup_cls, ifaces, fields, methods


def _read_uleb(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return res, pos
        shift += 7


def _read_sleb(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            if b & 0x40:
                res |= -(1 << shift)
            return res, pos


def _pc_catches_no_such_field(
    buf: bytes, co: int, insns_size: int, types: list[str], pc: int
) -> bool:
    tries_size = struct.unpack_from("<H", buf, co + 6)[0]
    if tries_size == 0:
        return False
    tries_off = co + 16 + insns_size * 2 + (2 if (insns_size & 1) else 0)
    handlers_base = tries_off + tries_size * 8
    for i in range(tries_size):
        start_addr, insn_count, handler_off = struct.unpack_from(
            "<IHH", buf, tries_off + i * 8
        )
        if start_addr <= pc < start_addr + insn_count:
            pos = handlers_base + handler_off
            size, pos = _read_sleb(buf, pos)
            for _ in range(abs(size)):
                type_idx, pos = _read_uleb(buf, pos)
                _, pos = _read_uleb(buf, pos)
                if types[type_idx] == "Ljava/lang/NoSuchFieldException;":
                    return True
    return False


def _desc_to_internal(d: str) -> str:
    return d[1:-1] if d.startswith("L") and d.endswith(";") else d


def audit_apk(
    apk_path: Path,
    build_tools: Path,
    android_jar: Path | None = None,
    mapping_path: Path | None = None,
) -> dict[str, int]:
    aapt2 = build_tools / "aapt2"
    badging = subprocess.check_output(
        [str(aapt2), "dump", "badging", str(apk_path)],
        text=True,
        errors="replace",
    )
    if android_jar is None:
        android_jar = find_android_jar(build_tools, badging)

    boot: dict[str, tuple[int, str | None, list[str], dict, dict]] = {}
    with zipfile.ZipFile(android_jar, "r") as zf:
        for n in zf.namelist():
            if n.endswith(".class"):
                c, acc, sup, ifaces, fields, methods = _parse_class_header_and_members(zf.read(n))
                if c:
                    boot[c] = (acc, sup, ifaces, fields, methods)

    prog: dict[str, tuple[int, str | None, list[str], dict, dict, str]] = {}
    dex_parsed = []
    manifest_comps: list[tuple[str, str]] = []
    res_xml_classes: set[tuple[str, str]] = set()
    service_entries: list[tuple[str, list[str]]] = []
    xposed_entries: list[str] = []

    manifest_xml = subprocess.check_output(
        [str(aapt2), "dump", "xmltree", str(apk_path), "--file", "AndroidManifest.xml"],
        text=True,
        errors="replace",
    )
    pkg_m = re.search(r'package="([^"]+)"', manifest_xml)
    manifest_pkg = pkg_m.group(1) if pkg_m else "dev.ujhhgtg.wekit"
    comp_tags = {"application", "activity", "service", "receiver", "provider"}
    cur_tag = None
    for line in manifest_xml.splitlines():
        s = line.strip()
        em = re.match(r"E: (\S+)", s)
        if em:
            cur_tag = em.group(1)
        elif cur_tag in comp_tags:
            am = re.search(
                r'A: http://schemas\.android\.com/apk/res/android:name\(0x[0-9a-f]+\)="([^"]+)"',
                s,
            )
            if am:
                val = am.group(1)
                if val.startswith("."):
                    val = manifest_pkg + val
                manifest_comps.append((cur_tag, val))

    with zipfile.ZipFile(apk_path, "r") as zf:
        all_names = zf.namelist()
        res_xmls = [n for n in all_names if n.startswith("res/") and n.endswith(".xml")]
        class_tag_re = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_$]+)+$")
        for i in range(0, len(res_xmls), 200):
            chunk = res_xmls[i : i + 200]
            cmd = [str(aapt2), "dump", "xmltree", str(apk_path)]
            for x in chunk:
                cmd.extend(["--file", x])
            xml_dump = subprocess.check_output(cmd, text=True, errors="replace")
            cur_file = "<res>"
            for line in xml_dump.splitlines():
                s = line.strip()
                if line.startswith("FILE:") or line.startswith("---"):
                    cur_file = line
                elif s.startswith("E: "):
                    tag = s[3:].split(" ", 1)[0]
                    if "." in tag and class_tag_re.match(tag):
                        res_xml_classes.add((cur_file, tag))
                else:
                    cm = re.search(r'A: (?:class|http://schemas\.android\.com/apk/res-auto:action(?:View|Provider)Class)(?:\(0x[0-9a-f]+\))?="([^"]+)"', s)
                    if cm and class_tag_re.match(cm.group(1)):
                        res_xml_classes.add((cur_file, cm.group(1)))

        for n in sorted(all_names):
            if n.startswith("META-INF/services/") and not n.endswith("/"):
                impls = []
                for line in zf.read(n).decode("utf-8", errors="replace").splitlines():
                    line = line.split("#", 1)[0].strip()
                    if line:
                        impls.append(line)
                service_entries.append((n, impls))
            elif n == "META-INF/xposed/java_init.list":
                for line in zf.read(n).decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        xposed_entries.append(line)

        dex_names = sorted(
            [n for n in all_names if re.fullmatch(r"classes\d*\.dex", n)],
            key=lambda x: 1 if x == "classes.dex" else int(re.findall(r"\d+", x)[0]),
        )
        for dn in dex_names:
            buf = zf.read(dn)
            (
                str_sz, str_off, typ_sz, typ_off, pro_sz, pro_off,
                fld_sz, fld_off, mth_sz, mth_off, cls_sz, cls_off,
            ) = struct.unpack_from("<12I", buf, 56)
            strings: list[str] = []
            for i in range(str_sz):
                off = struct.unpack_from("<I", buf, str_off + i * 4)[0]
                _, p = _read_uleb(buf, off)
                end = buf.index(0, p)
                strings.append(buf[p:end].decode("utf-8", errors="replace"))
            types = [strings[struct.unpack_from("<I", buf, typ_off + i * 4)[0]] for i in range(typ_sz)]
            protos: list[str] = []
            for i in range(pro_sz):
                _, ret_i, par_off = struct.unpack_from("<III", buf, pro_off + i * 12)
                params: list[str] = []
                if par_off != 0:
                    pc = struct.unpack_from("<I", buf, par_off)[0]
                    for k in range(pc):
                        params.append(types[struct.unpack_from("<H", buf, par_off + 4 + k * 2)[0]])
                protos.append("(" + "".join(params) + ")" + types[ret_i])
            fields_tbl = [
                (_desc_to_internal(types[ci]), strings[ni], types[ti])
                for ci, ti, ni in (struct.unpack_from("<HHI", buf, fld_off + i * 8) for i in range(fld_sz))
            ]
            methods_tbl = [
                (_desc_to_internal(types[ci]), strings[ni], protos[pi])
                for ci, pi, ni in (struct.unpack_from("<HHI", buf, mth_off + i * 8) for i in range(mth_sz))
            ]
            cls_codes = []
            for i in range(cls_sz):
                ci, acc, si, if_off, _, _, cd_off, _ = struct.unpack_from("<8I", buf, cls_off + i * 32)
                cname = _desc_to_internal(types[ci])
                sname = _desc_to_internal(types[si]) if si != 0xFFFFFFFF else None
                ifaces = []
                if if_off != 0:
                    ic = struct.unpack_from("<I", buf, if_off)[0]
                    for k in range(ic):
                        ifaces.append(_desc_to_internal(types[struct.unpack_from("<H", buf, if_off + 4 + k * 2)[0]]))
                c_fields = {}
                c_methods = {}
                if cd_off != 0:
                    p = cd_off
                    sf, p = _read_uleb(buf, p)
                    inf, p = _read_uleb(buf, p)
                    dm, p = _read_uleb(buf, p)
                    vm, p = _read_uleb(buf, p)
                    for cnt in (sf, inf):
                        fidx = 0
                        for _ in range(cnt):
                            diff, p = _read_uleb(buf, p)
                            fidx += diff
                            fa, p = _read_uleb(buf, p)
                            _, fn, fd = fields_tbl[fidx]
                            c_fields[(fn, fd)] = fa
                    for cnt in (dm, vm):
                        midx = 0
                        for _ in range(cnt):
                            diff, p = _read_uleb(buf, p)
                            midx += diff
                            ma, p = _read_uleb(buf, p)
                            co, p = _read_uleb(buf, p)
                            _, mn, md = methods_tbl[midx]
                            c_methods[(mn, md)] = (ma, co)
                            if co != 0:
                                cls_codes.append((cname, mn, md, ma, co))
                prog[cname] = (acc, sname, ifaces, c_fields, c_methods, dn)
            dex_parsed.append((dn, buf, strings, types, fields_tbl, methods_tbl, cls_codes))

    def pkg(c: str) -> str:
        return c.rsplit("/", 1)[0] if "/" in c else ""

    def get_cls(c: str):
        if c in prog:
            a, s, i, f, m, _ = prog[c]
            return ("prog", a, s, i, f, {k: v[0] for k, v in m.items()})
        if c in boot:
            a, s, i, f, m = boot[c]
            return ("boot", a, s, i, f, m)
        return None

    def all_ancestors(start: str):
        out = []
        q = deque([start])
        seen = set()
        while q:
            c = q.popleft()
            if c in seen:
                continue
            seen.add(c)
            info = get_cls(c)
            if not info:
                continue
            out.append((c, info))
            if info[2]:
                q.append(info[2])
            for iface in info[3]:
                q.append(iface)
        return out

    def is_sub(sub: str, sup: str) -> bool:
        if sub == sup:
            return True
        return any(c == sup for c, _ in all_ancestors(sub))

    def can_access_cls(caller: str, target: str) -> bool:
        info = get_cls(target)
        if not info:
            return True
        return (info[1] & ACC_PUBLIC) != 0 or pkg(caller) == pkg(target)

    def can_access_member(
        caller: str,
        recv_owner: str,
        decl_cls: str,
        m_acc: int,
        skip_recv_sub_check: bool = False,
    ) -> bool:
        if caller == decl_cls:
            return True
        if not can_access_cls(caller, decl_cls):
            return False
        if (m_acc & ACC_PUBLIC) != 0:
            return True
        if (m_acc & ACC_PRIVATE) != 0:
            return False
        if (m_acc & ACC_PROTECTED) != 0:
            if pkg(caller) == pkg(decl_cls):
                return True
            is_static = (m_acc & ACC_STATIC) != 0
            return is_sub(caller, decl_cls) and (
                is_static or skip_recv_sub_check or is_sub(recv_owner, caller)
            )
        return pkg(caller) == pkg(decl_cls)

    def resolve_field(owner: str, sig: tuple[str, str]):
        seen = set()

        def rec(c: str):
            if c in seen:
                return None
            seen.add(c)
            info = get_cls(c)
            if not info:
                return None
            if sig in info[4]:
                return (c, info[4][sig])
            for iface in info[3]:
                r = rec(iface)
                if r:
                    return r
            if info[2]:
                return rec(info[2])
            return None

        return rec(owner)

    def resolve_method(owner: str, sig: tuple[str, str]):
        cur: str | None = owner
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            info = get_cls(cur)
            if not info:
                break
            if sig in info[5]:
                return (cur, info[5][sig])
            cur = info[2]
        for anc, info in all_ancestors(owner):
            if sig in info[5]:
                return (anc, info[5][sig])
        return None

    def resolve_concrete_method(cls_name: str, sig: tuple[str, str]):
        cur: str | None = cls_name
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            info = get_cls(cur)
            if not info:
                break
            if sig in info[5]:
                ma = info[5][sig]
                if (ma & (ACC_PRIVATE | ACC_STATIC)) == 0:
                    return (cur, ma)
            cur = info[2]
        for anc, info in all_ancestors(cls_name):
            if (info[1] & ACC_INTERFACE) != 0 and sig in info[5]:
                ma = info[5][sig]
                if (ma & (ACC_ABSTRACT | ACC_PRIVATE | ACC_STATIC)) == 0:
                    return (anc, ma)
        return None

    failures: dict[str, list[str]] = defaultdict(list)

    # 1. Abstract method completeness & visibility narrowing on concrete program classes.
    for cname, (acc, _, _, _, _, _) in prog.items():
        if (acc & (ACC_INTERFACE | ACC_ABSTRACT)) != 0:
            continue
        ancs = all_ancestors(cname)
        required_abstract: dict[tuple[str, str], tuple[str, int]] = {}
        for anc_name, (_, _, _, _, _, a_meths) in ancs:
            if anc_name == cname:
                continue
            for sig, ma in a_meths.items():
                if sig[0] in ("<init>", "<clinit>") or (ma & (ACC_STATIC | ACC_PRIVATE)) != 0:
                    continue
                if (ma & ACC_ABSTRACT) != 0:
                    required_abstract.setdefault(sig, (anc_name, ma))
        for sig, (decl_cls, decl_ma) in required_abstract.items():
            impl = resolve_concrete_method(cname, sig)
            if impl is None or (impl[1] & ACC_ABSTRACT) != 0:
                failures["missing_abstract_impl"].append(
                    f"{cname} missing {decl_cls}.{sig[0]}{sig[1]}"
                )
            elif (decl_ma & ACC_PUBLIC) != 0 and (impl[1] & ACC_PUBLIC) == 0:
                failures["narrowed_visibility"].append(
                    f"{cname} -> {impl[0]}.{sig[0]}{sig[1]} (decl by {decl_cls} was public)"
                )

    # 1b. Static/virtual override checks across inheritance chains.
    for cname, (cacc, _, _, _, c_methods, _) in prog.items():
        ancs = all_ancestors(cname)
        for (mn, md), (ma, _) in c_methods.items():
            if mn in ("<init>", "<clinit>") or (ma & ACC_PRIVATE) != 0:
                continue
            is_static = (ma & ACC_STATIC) != 0
            for anc_name, (_, a_acc, _, _, _, a_meths) in ancs:
                if anc_name == cname or (mn, md) not in a_meths:
                    continue
                a_ma = a_meths[(mn, md)]
                if (a_ma & ACC_PRIVATE) != 0:
                    continue
                if (a_ma & (ACC_PUBLIC | ACC_PROTECTED)) == 0 and pkg(cname) != pkg(anc_name):
                    continue
                a_is_static = (a_ma & ACC_STATIC) != 0
                if is_static and (cacc & ACC_INTERFACE) == 0 and not a_is_static:
                    failures["static_overrides_virtual"].append(
                        f"{cname}.{mn}{md} overrides virtual {anc_name}.{mn}{md}"
                    )
                elif not is_static and a_is_static and (a_acc & ACC_INTERFACE) == 0:
                    failures["virtual_overrides_static"].append(
                        f"{cname}.{mn}{md} overrides static {anc_name}.{mn}{md}"
                    )

    # 1c. Diamond / multi-ancestor obfuscated virtual method collision check via mapping.txt.
    if mapping_path is not None and mapping_path.exists():
        orig_to_obf_cls: dict[str, str] = {}
        raw_lines = mapping_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in raw_lines:
            if not line.startswith(" ") and " -> " in line and line.endswith(":"):
                o, n = line[:-1].split(" -> ", 1)
                orig_to_obf_cls[o] = n

        prim_descs = {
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

        def _jtype_to_desc(t: str) -> str:
            t = t.strip()
            arr = ""
            while t.endswith("[]"):
                arr += "["
                t = t[:-2].strip()
            if t in prim_descs:
                return arr + prim_descs[t]
            obf = orig_to_obf_cls.get(t, t).replace(".", "/")
            return f"{arr}L{obf};"

        meth_orig_exact: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        cur_obf_cls: str | None = None
        for line in raw_lines:
            if not line.startswith(" ") and " -> " in line and line.endswith(":"):
                _, obf_cls_dot = line[:-1].split(" -> ", 1)
                cur_obf_cls = obf_cls_dot.replace(".", "/")
            elif cur_obf_cls and line.startswith("    ") and "(" in line and " -> " in line:
                left, obf_name = line.strip().rsplit(" -> ", 1)
                parts = left.split(":")
                sig = parts[2] if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit() else parts[0]
                if " " not in sig or "(" not in sig:
                    continue
                ret_j, rest = sig.split(" ", 1)
                orig_name, parens = rest.split("(", 1)
                if "." in orig_name or orig_name in ("<init>", "<clinit>"):
                    continue
                pargs = parens.split(")", 1)[0]
                pdesc = "".join(_jtype_to_desc(a) for a in pargs.split(",") if a.strip())
                obf_desc = f"({pdesc}){_jtype_to_desc(ret_j)}"
                meth_orig_exact[(cur_obf_cls, obf_name, obf_desc)].add(orig_name)

        for cname in prog:
            decls_by_sig: dict[tuple[str, str], list[tuple[str, set[str]]]] = defaultdict(list)
            for anc_name, (kind, _, _, _, _, a_meths) in all_ancestors(cname):
                if kind != "prog":
                    continue
                for (mn, md), ma in a_meths.items():
                    if mn in ("<init>", "<clinit>") or (ma & (ACC_STATIC | ACC_PRIVATE)) != 0:
                        continue
                    if (ma & (ACC_PUBLIC | ACC_PROTECTED)) == 0 and pkg(anc_name) != pkg(cname):
                        continue
                    origs = meth_orig_exact.get((anc_name, mn, md))
                    if origs:
                        decls_by_sig[(mn, md)].append((anc_name, origs))
            for (mn, md), ds in decls_by_sig.items():
                if len(ds) < 2:
                    continue
                for i in range(len(ds)):
                    for j in range(i + 1, len(ds)):
                        c1, o1 = ds[i]
                        c2, o2 = ds[j]
                        if o1.isdisjoint(o2):
                            failures["obfuscated_virtual_method_collision"].append(
                                f"{cname}: {mn}{md} -> {c1}{sorted(o1)} vs {c2}{sorted(o2)}"
                            )

    # 2. Full-DEX instruction verification (7M+ instructions).
    for cname, (_, _, _, _, c_methods, _) in prog.items():
        for (mn, md), (ma, co) in c_methods.items():
            if (
                co == 0
                and (ma & ACC_NATIVE) != 0
                and (ma & DEX_ACC_DECLARED_SYNCHRONIZED) != 0
                and (ma & ACC_SYNCHRONIZED) == 0
            ):
                failures["native_synchronized_missing_flag"].append(
                    f"{cname}.{mn}{md} ma=0x{ma:x}"
                )

    def _clear_reg(reg: int, reg_cls: dict[int, str], reg_str: dict[int, str]) -> None:
        reg_cls.pop(reg, None)
        reg_str.pop(reg, None)

    def _copy_reg(dst: int, src: int, reg_cls: dict[int, str], reg_str: dict[int, str]) -> None:
        if src in reg_cls:
            reg_cls[dst] = reg_cls[src]
        else:
            reg_cls.pop(dst, None)
        if src in reg_str:
            reg_str[dst] = reg_str[src]
        else:
            reg_str.pop(dst, None)

    total_insns = 0
    for _, buf, strings, types, fields_tbl, methods_tbl, cls_codes in dex_parsed:
        for caller, mn, md, ma, co in cls_codes:
            insns_size = struct.unpack_from("<I", buf, co + 12)[0]
            if insns_size == 0:
                failures["empty_code_item"].append(f"{caller}.{mn}{md}")
            base = co + 16
            pc = 0
            has_monitor_enter = False
            has_monitor_exit = False
            reg_cls: dict[int, str] = {}
            reg_str: dict[int, str] = {}
            while pc < insns_size:
                w0 = struct.unpack_from("<H", buf, base + pc * 2)[0]
                op = w0 & 0xFF
                if w0 == 0x0100:
                    sz = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    pc += sz * 2 + 4
                    continue
                if w0 == 0x0200:
                    sz = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    pc += sz * 4 + 2
                    continue
                if w0 == 0x0300:
                    ew, sz = struct.unpack_from("<HI", buf, base + (pc + 1) * 2)
                    pc += (sz * ew + 1) // 2 + 4
                    continue
                total_insns += 1
                ln = INSN_LEN[op]
                if op == 0x07:
                    _copy_reg((w0 >> 8) & 0xF, (w0 >> 12) & 0xF, reg_cls, reg_str)
                elif op == 0x08:
                    _copy_reg(
                        (w0 >> 8) & 0xFF,
                        struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0],
                        reg_cls,
                        reg_str,
                    )
                elif op == 0x09:
                    _copy_reg(
                        struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0],
                        struct.unpack_from("<H", buf, base + (pc + 2) * 2)[0],
                        reg_cls,
                        reg_str,
                    )
                elif op == 0x1A:
                    va = (w0 >> 8) & 0xFF
                    sidx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    reg_cls.pop(va, None)
                    reg_str[va] = strings[sidx]
                elif op == 0x1B:
                    va = (w0 >> 8) & 0xFF
                    sidx = struct.unpack_from("<I", buf, base + (pc + 1) * 2)[0]
                    reg_cls.pop(va, None)
                    reg_str[va] = strings[sidx]
                elif op == 0x1C:
                    va = (w0 >> 8) & 0xFF
                    tidx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    reg_str.pop(va, None)
                    reg_cls[va] = _desc_to_internal(types[tidx])
                elif op == 0x1D:
                    has_monitor_enter = True
                elif op == 0x1E:
                    has_monitor_exit = True
                elif op in (0x01, 0x04, 0x12, 0x20, 0x21, 0x23) or (0x7B <= op <= 0x8F) or (0xB0 <= op <= 0xE2):
                    _clear_reg((w0 >> 8) & 0xF, reg_cls, reg_str)
                elif op in (0x02, 0x05, 0x0A, 0x0B, 0x0C, 0x0D, 0x22) or (0x13 <= op <= 0x19) or (0x44 <= op <= 0x4A) or (0x90 <= op <= 0xAF):
                    _clear_reg((w0 >> 8) & 0xFF, reg_cls, reg_str)
                elif op in (0x03, 0x06):
                    _clear_reg(struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0], reg_cls, reg_str)
                elif op in (0x0E, 0x0F, 0x10, 0x11, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C):
                    reg_cls.clear()
                    reg_str.clear()

                if 0x52 <= op <= 0x6D:
                    if 0x52 <= op <= 0x58:
                        _clear_reg((w0 >> 8) & 0xF, reg_cls, reg_str)
                    elif 0x60 <= op <= 0x66:
                        _clear_reg((w0 >> 8) & 0xFF, reg_cls, reg_str)
                    fidx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    owner, fn, fd = fields_tbl[fidx]
                    is_static_op = op >= 0x60
                    res = resolve_field(owner, (fn, fd))
                    if owner in prog and res is None:
                        failures["missing_field"].append(f"{caller} -> {owner}.{fn}:{fd}")
                    elif owner not in prog and ("$$ExternalSyntheticLambda" in owner or "$r8x$" in owner):
                        failures["dangling_synthetic_class_ref"].append(f"{caller} -> field {owner}.{fn}:{fd}")
                    elif res is not None:
                        decl_c, fa = res
                        if is_static_op != bool(fa & ACC_STATIC):
                            failures["field_static_mismatch"].append(
                                f"{caller} -> {owner}.{fn}:{fd} op_static={is_static_op}"
                            )
                        if not can_access_member(caller, owner, decl_c, fa):
                            failures["illegal_field_access"].append(
                                f"{caller} -> {decl_c}.{fn} acc=0x{fa:x}"
                            )
                elif op in (0x6E, 0x6F, 0x70, 0x71, 0x72, 0x74, 0x75, 0x76, 0x77, 0x78):
                    midx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    owner, tname, tdesc = methods_tbl[midx]
                    base_op = op - 6 if op >= 0x74 else op
                    if op <= 0x72:
                        cnt = (w0 >> 12) & 0xF
                        w2 = struct.unpack_from("<H", buf, base + (pc + 2) * 2)[0]
                        cand = [
                            w2 & 0xF,
                            (w2 >> 4) & 0xF,
                            (w2 >> 8) & 0xF,
                            (w2 >> 12) & 0xF,
                            (w0 >> 8) & 0xF,
                        ]
                        arg_regs = cand[:cnt]
                    else:
                        cnt = (w0 >> 8) & 0xFF
                        r0 = struct.unpack_from("<H", buf, base + (pc + 2) * 2)[0]
                        arg_regs = list(range(r0, r0 + cnt))

                    if (
                        base_op == 0x71
                        and tname == "newUpdater"
                        and owner
                        in (
                            "java/util/concurrent/atomic/AtomicReferenceFieldUpdater",
                            "java/util/concurrent/atomic/AtomicIntegerFieldUpdater",
                            "java/util/concurrent/atomic/AtomicLongFieldUpdater",
                        )
                        and len(arg_regs) >= 2
                    ):
                        t_cls = reg_cls.get(arg_regs[0])
                        f_name = reg_str.get(arg_regs[-1])
                        if t_cls in prog and f_name is not None:
                            c_fields = prog[t_cls][3]
                            ok = False
                            for (fn, fd), fa in c_fields.items():
                                if fn != f_name or (fa & ACC_STATIC) != 0 or (fa & ACC_VOLATILE) == 0:
                                    continue
                                if owner.endswith("AtomicIntegerFieldUpdater") and fd == "I":
                                    ok = True
                                elif owner.endswith("AtomicLongFieldUpdater") and fd == "J":
                                    ok = True
                                elif owner.endswith("AtomicReferenceFieldUpdater") and fd.startswith(("L", "[")):
                                    ok = True
                            if not ok:
                                failures["broken_atomic_field_updater"].append(
                                    f"{caller} -> {t_cls}.{f_name}"
                                )
                    elif (
                        base_op == 0x6E
                        and owner == "java/lang/Class"
                        and tname in ("getDeclaredField", "getField")
                        and len(arg_regs) >= 2
                    ):
                        t_cls = reg_cls.get(arg_regs[0])
                        f_name = reg_str.get(arg_regs[1])
                        if t_cls in prog and f_name is not None:
                            if tname == "getDeclaredField":
                                ok = any(fn == f_name for fn, _ in prog[t_cls][3])
                            else:
                                ok = any(
                                    fn == f_name and (fa & ACC_PUBLIC) != 0
                                    for _, info in all_ancestors(t_cls)
                                    for (fn, _), fa in info[4].items()
                                )
                            if not ok and not (
                                tname == "getDeclaredField"
                                and _pc_catches_no_such_field(buf, co, insns_size, types, pc)
                            ):
                                failures["broken_reflective_field_lookup"].append(
                                    f"{caller} -> {t_cls}.{tname}(\"{f_name}\")"
                                )
                    if owner in prog:
                        o_acc = prog[owner][0]
                        if base_op == 0x72 and (o_acc & ACC_INTERFACE) == 0:
                            failures["invoke_interface_on_class"].append(
                                f"{caller} -> {owner}.{tname}{tdesc}"
                            )
                        if base_op == 0x6E and (o_acc & ACC_INTERFACE) != 0:
                            failures["invoke_virtual_on_interface"].append(
                                f"{caller} -> {owner}.{tname}{tdesc}"
                            )
                    if base_op == 0x6F and caller in prog and (prog[caller][0] & ACC_INTERFACE) == 0:
                        c_super = prog[caller][1]
                        if owner == caller:
                            failures["invoke_super_targets_self"].append(
                                f"{caller} -> {owner}.{tname}{tdesc}"
                            )
                        elif c_super and (c_super in prog or owner in prog):
                            owner_info = get_cls(owner)
                            if (
                                not owner_info or (owner_info[1] & ACC_INTERFACE) == 0
                            ) and resolve_method(c_super, (tname, tdesc)) is None:
                                failures["missing_super_method"].append(
                                    f"{caller} (super={c_super}) -> {owner}.{tname}{tdesc}"
                                )
                    res = resolve_method(owner, (tname, tdesc))
                    if owner in prog and res is None:
                        failures["missing_method"].append(
                            f"{caller} -> {owner}.{tname}{tdesc} op=0x{op:x}"
                        )
                    elif owner not in prog and ("$$ExternalSyntheticLambda" in owner or "$r8x$" in owner):
                        failures["dangling_synthetic_class_ref"].append(
                            f"{caller} -> method {owner}.{tname}{tdesc}"
                        )
                    elif res is not None:
                        decl_c, ma_target = res
                        is_static_m = bool(ma_target & ACC_STATIC)
                        is_priv_m = bool(ma_target & ACC_PRIVATE)
                        is_ctor = tname == "<init>"
                        if base_op == 0x71 and not is_static_m:
                            failures["invoke_static_on_instance"].append(
                                f"{caller} -> {owner}.{tname}{tdesc}"
                            )
                        elif base_op != 0x71 and is_static_m:
                            failures["invoke_nonstatic_on_static"].append(
                                f"{caller} -> {owner}.{tname}{tdesc}"
                            )
                        elif base_op == 0x70 and not (is_priv_m or is_ctor):
                            failures["invoke_direct_on_non_private_non_init"].append(
                                f"{caller} -> {owner}.{tname}{tdesc} acc=0x{ma_target:x}"
                            )
                        elif base_op == 0x6E and (is_priv_m or is_ctor):
                            failures["invoke_virtual_on_private_or_init"].append(
                                f"{caller} -> {owner}.{tname}{tdesc} acc=0x{ma_target:x}"
                            )
                        if not ((owner.startswith("[") or decl_c == "java/lang/Object") and tname == "clone") and not can_access_member(
                            caller,
                            owner,
                            decl_c,
                            ma_target,
                            skip_recv_sub_check=(base_op == 0x6F or is_ctor),
                        ):
                            failures["illegal_method_access"].append(
                                f"{caller} -> {decl_c}.{tname}{tdesc} acc=0x{ma_target:x}"
                            )
                if op in (0x1C, 0x1F, 0x20, 0x22, 0x23):
                    tidx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    tcls = _desc_to_internal(types[tidx])
                    if tcls and tcls not in prog and ("$$ExternalSyntheticLambda" in tcls or "$r8x$" in tcls):
                        failures["dangling_synthetic_class_ref"].append(
                            f"{caller} -> type {tcls} op=0x{op:x}"
                        )
                if op == 0x22:
                    tidx = struct.unpack_from("<H", buf, base + (pc + 1) * 2)[0]
                    tcls = _desc_to_internal(types[tidx])
                    info = get_cls(tcls)
                    if info is not None:
                        if (info[1] & (ACC_INTERFACE | ACC_ABSTRACT)) != 0:
                            failures["new_instance_abstract"].append(f"{caller} -> {tcls}")
                        if not can_access_cls(caller, tcls):
                            failures["illegal_class_access"].append(f"{caller} -> {tcls}")
                pc += ln

            if (
                (ma & DEX_ACC_DECLARED_SYNCHRONIZED) != 0
                and (ma & (ACC_NATIVE | ACC_ABSTRACT)) == 0
                and not (has_monitor_enter and has_monitor_exit)
            ):
                failures["synchronized_missing_monitor"].append(
                    f"{caller}.{mn}{md} enter={has_monitor_enter} exit={has_monitor_exit}"
                )

    # 3. Manifest component verification.
    for tag, dot_cls in manifest_comps:
        internal = dot_cls.replace(".", "/")
        info = get_cls(internal)
        if info is None:
            failures["missing_manifest_component"].append(f"<{tag}> {dot_cls}")
        else:
            if (info[1] & ACC_ABSTRACT) != 0 or (info[1] & ACC_PUBLIC) == 0:
                failures["bad_manifest_component_flags"].append(f"<{tag}> {dot_cls} acc=0x{info[1]:x}")
            if ("<init>", "()V") not in info[5]:
                failures["missing_manifest_component_init"].append(f"<{tag}> {dot_cls}")

    # 4. ServiceLoader & Xposed contracts.
    for svc_file, impls in service_entries:
        iface = svc_file.removeprefix("META-INF/services/").replace(".", "/")
        if get_cls(iface) is None:
            failures["missing_service_interface"].append(svc_file)
        for impl_dot in impls:
            impl = impl_dot.replace(".", "/")
            info = get_cls(impl)
            if info is None:
                failures["missing_service_impl"].append(f"{svc_file} -> {impl_dot}")
                continue
            if (info[1] & (ACC_INTERFACE | ACC_ABSTRACT)) != 0 or (info[1] & ACC_PUBLIC) == 0:
                failures["bad_service_impl_flags"].append(f"{svc_file} -> {impl_dot} acc=0x{info[1]:x}")
            if ("<init>", "()V") not in info[5]:
                failures["missing_service_impl_init"].append(f"{svc_file} -> {impl_dot}")
            if not is_sub(impl, iface):
                failures["service_impl_not_subtype"].append(f"{svc_file} -> {impl_dot}")

    for x_dot in xposed_entries:
        if x_dot.replace(".", "/") not in prog:
            failures["missing_xposed_entry"].append(x_dot)

    # 5. XML layout/menu/resource custom View/Drawable class retention check.
    for res_file, dot_cls in sorted(res_xml_classes):
        internal = dot_cls.replace(".", "/")
        info = get_cls(internal)
        if info is None:
            failures["missing_xml_class"].append(f"{res_file}: {dot_cls}")
        elif not any(m == "<init>" and (acc & ACC_PUBLIC) != 0 for (m, _), acc in info[5].items()):
            failures["missing_xml_public_ctor"].append(f"{res_file}: {dot_cls}")

    if failures:
        lines = [
            f"APK audit FAILED on {apk_path} ({total_insns:,} Dalvik insns across {len(prog)} classes):"
        ]
        for k in sorted(failures):
            uniq = sorted(set(failures[k]))
            lines.append(f"  {k}: {len(failures[k])} total ({len(uniq)} unique)")
            for sample in uniq[:8]:
                lines.append(f"    - {sample}")
        raise AssertionError("\n".join(lines))

    return {
        "boot_classes": len(boot),
        "program_classes": len(prog),
        "dex_insns": total_insns,
        "manifest_components": len(manifest_comps),
        "services": len(service_entries),
        "xml_classes": len(res_xml_classes),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("apk", type=Path)
    parser.add_argument("--android-jar", type=Path, default=None)
    parser.add_argument("--mapping", type=Path, default=None)
    args = parser.parse_args()

    build_tools = find_android_build_tools()
    stats = audit_apk(
        args.apk, build_tools, android_jar=args.android_jar, mapping_path=args.mapping
    )
    print(
        f"PASS audit_apk: {stats['program_classes']} classes, {stats['dex_insns']:,} Dalvik insns, "
        f"{stats['manifest_components']} manifest comps, {stats['services']} services, "
        f"{stats['xml_classes']} XML classes, 0 errors (boot={stats['boot_classes']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
