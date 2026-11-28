//! Whole-program obfuscation, `-repackageclasses` / `-flattenpackagehierarchy`, union-find
//! virtual method congruence, structural attribute rewriting, and `@kotlin.Metadata` policy.

mod kotlin_metadata;

use crate::ir::{
    AnnotationValue, ExternalHierarchy, IrClass, IrInsn, IrMethod, IrProgram, IrType,
    MappedLineRange, RawAnnotation, parse_method_descriptor,
};
use r8x_proguard::RuleSet;
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

fn descriptor_to_internal(desc: &str) -> &str {
    desc.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc)
}

const ACC_PUBLIC: u16 = 0x0001;
const ACC_PRIVATE: u16 = 0x0002;
const ACC_PROTECTED: u16 = 0x0004;
const ACC_STATIC: u16 = 0x0008;
const ACC_NATIVE: u16 = 0x0100;
const ACC_ANNOTATION: u16 = 0x2000;

/// Per-field mapping entry for ProGuard/Retrace `mapping.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldMapping {
    pub synthesized: bool,
    pub orig_name: String,
    pub obf_name: String,
    pub orig_descriptor: String,
}

/// Per-method mapping entry for ProGuard/Retrace `mapping.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodMapping {
    pub synthesized: bool,
    pub outline: bool,
    pub orig_name: String,
    pub obf_name: String,
    pub orig_descriptor: String,
    /// Disjoint sorted contiguous `(start, end)` line spans belonging directly to this method.
    pub non_inlined_line_ranges: Vec<(u32, u32)>,
    /// Synthetic mapped line ranges holding innermost-first inlined `InlineFrame` stacks.
    pub mapped_lines: Vec<MappedLineRange>,
    /// PC-to-PC `(obf_start_1based, obf_end_1based, orig_line)` line spans when `pc2pc` is active.
    pub pc_line_ranges: Vec<(u32, u32, u32)>,
}

/// Per-class mapping entry for ProGuard/Retrace `mapping.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassMapping {
    pub synthesized: bool,
    pub orig_name: String,
    pub obf_name: String,
    pub orig_source_file: Option<String>,
    pub fields: Vec<FieldMapping>,
    pub methods: Vec<MethodMapping>,
}

/// Complete obfuscation & inline line mapping output across the surviving program.
#[derive(Clone, Debug, Default)]
pub struct MappingReport {
    pub classes: Vec<ClassMapping>,
}

/// Deterministic shortest-name identifier generator skipping Java keywords.
struct NameGen {
    idx: usize,
}

impl NameGen {
    fn new() -> Self {
        Self { idx: 0 }
    }

    fn next(&mut self) -> String {
        loop {
            let cand = encode_ident(self.idx);
            self.idx += 1;
            if !is_java_keyword(&cand) {
                return cand;
            }
        }
    }
}

fn encode_ident(mut n: usize) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let base = ALPHABET.len();
    let mut len = 1usize;
    let mut cap = base;
    while n >= cap {
        n -= cap;
        len += 1;
        cap *= base;
    }
    let mut chars = vec![0u8; len];
    for pos in (0..len).rev() {
        chars[pos] = ALPHABET[n % base];
        n /= base;
    }
    String::from_utf8(chars).unwrap()
}

fn is_java_keyword(s: &str) -> bool {
    matches!(
        s,
        "abstract"
            | "assert"
            | "boolean"
            | "break"
            | "byte"
            | "case"
            | "catch"
            | "char"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extends"
            | "false"
            | "final"
            | "finally"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "implements"
            | "import"
            | "instanceof"
            | "int"
            | "interface"
            | "long"
            | "native"
            | "new"
            | "null"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "short"
            | "static"
            | "strictfp"
            | "super"
            | "switch"
            | "synchronized"
            | "this"
            | "throw"
            | "throws"
            | "transient"
            | "true"
            | "try"
            | "void"
            | "volatile"
            | "while"
    )
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

fn is_jvm_primitive_name(s: &str) -> bool {
    matches!(s, "B" | "C" | "D" | "F" | "I" | "J" | "S" | "V" | "Z")
}

/// Obfuscate/repackage `program` per `rules` and `ext`, returning `(MappingReport, orig_internal -> obf_internal)`.
pub fn obfuscate_program(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
) -> (MappingReport, FxHashMap<String, String>) {
    obfuscate_program_with_options(program, rules, ext, false)
}

/// Obfuscate/repackage `program` per `rules`, `ext`, and R8 Full Mode (`full_mode`), returning
/// `(MappingReport, orig_internal -> obf_internal)`.
pub fn obfuscate_program_with_options(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
    full_mode: bool,
) -> (MappingReport, FxHashMap<String, String>) {
    obfuscate_program_with_inputs(program, rules, ext, full_mode, &FxHashSet::default())
}

#[derive(Default)]
struct InputMapping {
    classes: FxHashMap<String, String>,
    fields: FxHashMap<(String, String, String), String>,
    methods: FxHashMap<(String, String, String), String>,
}

impl InputMapping {
    fn parse(text: &str) -> Self {
        fn dot_type_to_desc(t: &str) -> String {
            let mut arr = 0usize;
            let mut base = t.trim();
            while let Some(s) = base.strip_suffix("[]") {
                arr += 1;
                base = s;
            }
            let prim = match base {
                "void" => "V",
                "boolean" => "Z",
                "byte" => "B",
                "short" => "S",
                "char" => "C",
                "int" => "I",
                "long" => "J",
                "float" => "F",
                "double" => "D",
                other => {
                    let mut out = "[".repeat(arr);
                    out.push('L');
                    out.push_str(&other.replace('.', "/"));
                    out.push(';');
                    return out;
                }
            };
            let mut out = "[".repeat(arr);
            out.push_str(prim);
            out
        }

        let mut out = Self::default();
        let mut cur_orig: Option<String> = None;
        for raw in text.lines() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if !raw.starts_with(' ') && !raw.starts_with('\t') {
                if let Some((lhs, rhs)) = trimmed.split_once("->") {
                    let orig = lhs.trim().replace('.', "/");
                    let obf = rhs.trim().trim_end_matches(':').trim().replace('.', "/");
                    out.classes.insert(orig.clone(), obf);
                    cur_orig = Some(orig);
                }
                continue;
            }
            let Some(ref orig_cls) = cur_orig else {
                continue;
            };
            let Some((lhs, rhs)) = trimmed.split_once("->") else {
                continue;
            };
            let obf_name = rhs.trim().to_owned();
            let lhs = lhs.trim();
            if let Some(open) = lhs.find('(')
                && let Some(close) = lhs[open..].find(')')
            {
                let close = open + close;
                let before_paren = lhs[..open].trim();
                let args_str = &lhs[open + 1..close];
                // Strip optional leading `start:end:` line range
                let mut rest = before_paren;
                for _ in 0..2 {
                    if let Some((num, tail)) = rest.split_once(':')
                        && num.chars().all(|c| c.is_ascii_digit())
                    {
                        rest = tail;
                    } else {
                        break;
                    }
                }
                let Some((ret_t, mname)) = rest.rsplit_once(' ') else {
                    continue;
                };
                if mname.contains('.') {
                    // Inlined foreign frame; skip
                    continue;
                }
                let mut desc = String::from("(");
                if !args_str.trim().is_empty() {
                    for arg in args_str.split(',') {
                        desc.push_str(&dot_type_to_desc(arg));
                    }
                }
                desc.push(')');
                desc.push_str(&dot_type_to_desc(ret_t));
                out.methods
                    .entry((orig_cls.clone(), mname.trim().to_owned(), desc))
                    .or_insert(obf_name);
            } else if let Some((ftype, fname)) = lhs.rsplit_once(' ') {
                let fdesc = dot_type_to_desc(ftype);
                out.fields
                    .entry((orig_cls.clone(), fname.trim().to_owned(), fdesc))
                    .or_insert(obf_name);
            }
        }
        out
    }
}

/// Includes pre-shake input names so metadata can distinguish removed classes from library types.
pub fn obfuscate_program_with_inputs(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
    full_mode: bool,
    all_program_classes: &FxHashSet<String>,
) -> (MappingReport, FxHashMap<String, String>) {
    obfuscate_program_with_mapping(program, rules, ext, full_mode, all_program_classes, None)
}

/// Full obfuscation entry point supporting `-applymapping` / `input_proguard_mapping`.
pub fn obfuscate_program_with_mapping(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
    full_mode: bool,
    all_program_classes: &FxHashSet<String>,
    input_mapping_text: Option<&str>,
) -> (MappingReport, FxHashMap<String, String>) {
    let input_map = input_mapping_text.map(InputMapping::parse);
    let orig_source_files: Vec<Option<String>> = program
        .classes
        .iter()
        .map(|c| c.source_file.clone())
        .collect();

    if let Some(sf_name) = &rules.rename_source_file {
        for cls in &mut program.classes {
            cls.source_file = Some(sf_name.clone());
        }
    } else if full_mode && !rules.dont_obfuscate && rules.keeps_attribute("SourceFile") {
        for cls in &mut program.classes {
            if cls.source_file.is_some() {
                cls.source_file = Some("SourceFile".to_owned());
            }
        }
    }

    if rules.dont_obfuscate {
        let mut report = MappingReport::default();
        for (ci, cls) in program.classes.iter().enumerate() {
            let fields = cls
                .fields
                .iter()
                .map(|f| FieldMapping {
                    synthesized: f.keep_flags.contains(KeepFlags::SYNTHESIZED),
                    orig_name: f.name.clone(),
                    obf_name: f.name.clone(),
                    orig_descriptor: f.descriptor.clone(),
                })
                .collect();
            let methods = cls
                .methods
                .iter()
                .map(|m| MethodMapping {
                    synthesized: m.keep_flags.contains(KeepFlags::SYNTHESIZED),
                    outline: m.keep_flags.contains(KeepFlags::OUTLINE),
                    orig_name: m.name.clone(),
                    obf_name: m.name.clone(),
                    orig_descriptor: m.descriptor.clone(),
                    non_inlined_line_ranges: collect_non_inlined_line_ranges(m),
                    mapped_lines: m.mapped_lines.clone(),
                    pc_line_ranges: Vec::new(),
                })
                .collect();
            report.classes.push(ClassMapping {
                synthesized: cls.keep_flags.contains(KeepFlags::SYNTHESIZED),
                orig_name: cls.name.clone(),
                obf_name: cls.name.clone(),
                orig_source_file: orig_source_files[ci].clone(),
                fields,
                methods,
            });
        }
        let renames = FxHashMap::default();
        let index = kotlin_metadata::Index::new(&report.classes, &renames, all_program_classes);
        program.classes.par_iter_mut().zip(&report.classes).for_each(|(class, mapping)| {
            class.annotations.retain_mut(|ann| {
                ann.descriptor != kotlin_metadata::ANNOTATION || index.rewrite(ann, mapping).is_some()
            });
        });
        return (report, renames);
    }

    let n = program.classes.len();
    let cls_idx_by_orig: FxHashMap<String, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.clone(), i))
        .collect();
    let pre_super: FxHashMap<String, Option<String>> = program
        .classes
        .iter()
        .map(|c| (c.name.clone(), c.super_name.clone()))
        .collect();
    let pre_ifaces: FxHashMap<String, Vec<String>> = program
        .classes
        .iter()
        .map(|c| (c.name.clone(), c.interfaces.clone()))
        .collect();

    // 1. Class renaming & repackaging.
    let pkg_coupled = compute_package_coupled_classes(program, rules, &cls_idx_by_orig, ext);
    let mut used_class_names: FxHashSet<String> = FxHashSet::default();
    let repackage_base: Option<String> = rules
        .repackage_classes
        .as_deref()
        .map(|p| p.replace('.', "/").trim_matches('/').to_owned())
        .or_else(|| {
            if full_mode
                && rules.allow_access_modification
                && rules.flatten_package_hierarchy.is_none()
            {
                Some(String::new())
            } else {
                None
            }
        });
    let flatten_base: Option<String> = rules
        .flatten_package_hierarchy
        .as_deref()
        .map(|p| p.replace('.', "/").trim_matches('/').to_owned());
    let mut flatten_pkg_map: FxHashMap<String, String> = FxHashMap::default();
    let mut pkg_name_gen = NameGen::new();

    for cls in &mut program.classes {
        if !cls.keep_flags.intersects(KeepFlags::KEEP_METADATA | KeepFlags::PIN_NAME) {
            cls.annotations.retain(|ann| ann.descriptor != kotlin_metadata::ANNOTATION);
        }
    }

    let mut sorted_cls_indices: Vec<usize> = (0..n).collect();
    sorted_cls_indices.sort_by(|&a, &b| program.classes[a].name.cmp(&program.classes[b].name));
    let nesting = kotlin_metadata::Nesting::new(program, &cls_idx_by_orig, &sorted_cls_indices);
    let mut pinned_names = FxHashSet::default();
    for (index, class) in program.classes.iter().enumerate() {
        if class.keep_flags.contains(KeepFlags::PIN_NAME) {
            pinned_names.insert(nesting.root[index]);
        }
    }
    for &index in &pinned_names {
        for &member in nesting.group(index) {
            used_class_names.insert(program.classes[member].name.clone());
        }
    }

    // Preserve `Outer$Inner` class-name hierarchy when `-keepattributes InnerClasses` or
    // `EnclosingMethod` is active so Java reflection (`isAnonymousClass()`, `getSimpleName()`,
    // `isLocalClass()`, `getEnclosingMethod()`, and `Outer<A>.Inner<B>` generic signatures) stays
    // consistent with JVM/R8 semantics.
    let keep_inner_structure =
        rules.keeps_attribute("InnerClasses") || rules.keeps_attribute("EnclosingMethod");
    let mut java_enclosing_parent: Vec<Option<usize>> = vec![None; n];
    let mut is_anon_inner: Vec<bool> = vec![false; n];
    if keep_inner_structure {
        for (ci, cls) in program.classes.iter().enumerate() {
            let self_ic = cls
                .inner_classes
                .iter()
                .find(|entry| entry.inner_class == cls.name);
            let outer_name = cls
                .enclosing_method
                .as_ref()
                .map(|em| em.class_name.as_str())
                .or_else(|| self_ic.and_then(|e| e.outer_class.as_deref()));
            if let Some(outer) = outer_name
                && outer != cls.name
                && let Some(&outer_ci) = cls_idx_by_orig.get(outer)
                && nesting.root[ci] == ci
                && nesting.group(ci).len() == 1
            {
                // Avoid cycles
                let mut cur = Some(outer_ci);
                let mut cyclic = false;
                for _ in 0..64 {
                    let Some(x) = cur else { break };
                    if x == ci {
                        cyclic = true;
                        break;
                    }
                    cur = java_enclosing_parent[x];
                }
                if !cyclic {
                    java_enclosing_parent[ci] = Some(outer_ci);
                    is_anon_inner[ci] = self_ic.is_some_and(|e| e.inner_name.is_none());
                }
            }
        }
    }

    let mut per_pkg_gens: FxHashMap<String, NameGen> = FxHashMap::default();
    let mut obf_class_names = vec![String::new(); n];
    // Pre-apply `-applymapping` / `input_proguard_mapping` class renames before generating fresh names.
    if let Some(imap) = &input_map {
        for (ci, cls) in program.classes.iter().enumerate() {
            if let Some(mapped) = imap.classes.get(&cls.name) {
                obf_class_names[ci] = mapped.clone();
                used_class_names.insert(mapped.clone());
            }
        }
    }
    for &ci in &sorted_cls_indices {
        if nesting.root[ci] != ci || java_enclosing_parent[ci].is_some() {
            continue;
        }
        let cls = &program.classes[ci];
        let group = nesting.group(ci);
        if !obf_class_names[ci].is_empty() {
            // Root already mapped via `-applymapping`; still rename any unmapped members in its nesting group.
            let obf_root = obf_class_names[ci].clone();
            for &member in group {
                if !obf_class_names[member].is_empty() {
                    continue;
                }
                let suffix = &program.classes[member].name[cls.name.len()..];
                let mut cand = format!("{obf_root}{suffix}");
                if ext.contains_class(&cand) || used_class_names.contains(&cand) {
                    let pkg = obf_root.rsplit_once('/').map_or("", |(p, _)| p).to_owned();
                    let name_gen = per_pkg_gens.entry(pkg.clone()).or_insert_with(NameGen::new);
                    cand = loop {
                        let simple = name_gen.next();
                        if pkg.is_empty() && is_jvm_primitive_name(&simple) {
                            continue;
                        }
                        let c = if pkg.is_empty() {
                            simple
                        } else {
                            format!("{pkg}/{simple}")
                        };
                        if !ext.contains_class(&c) && !used_class_names.contains(&c) {
                            break c;
                        }
                    };
                }
                used_class_names.insert(cand.clone());
                obf_class_names[member] = cand;
            }
            continue;
        }
        if pinned_names.contains(&ci) {
            for &member in group {
                if obf_class_names[member].is_empty() {
                    obf_class_names[member] = program.classes[member].name.clone();
                }
            }
            continue;
        }
        let orig_pkg = cls.name.rsplit_once('/').map_or("", |(p, _)| p).to_owned();
        let keep_pkg = !orig_pkg.is_empty() && rules.keeps_package_name(&orig_pkg.replace('/', "."));
        let target_pkg = if group.iter().any(|member| pkg_coupled.contains(member)) || keep_pkg {
            orig_pkg.clone()
        } else if let Some(base) = &repackage_base {
            base.clone()
        } else if let Some(fbase) = &flatten_base {
            let sub = flatten_pkg_map
                .entry(orig_pkg.clone())
                .or_insert_with(|| pkg_name_gen.next())
                .clone();
            if fbase.is_empty() {
                sub
            } else {
                format!("{fbase}/{sub}")
            }
        } else {
            orig_pkg
        };

        let name_gen = per_pkg_gens.entry(target_pkg.clone()).or_insert_with(NameGen::new);
        let obf = loop {
            let simple = name_gen.next();
            if target_pkg.is_empty() && is_jvm_primitive_name(&simple) {
                continue;
            }
            let cand = if target_pkg.is_empty() {
                simple
            } else {
                format!("{target_pkg}/{simple}")
            };
            if !group.iter().any(|&member| {
                if !obf_class_names[member].is_empty() {
                    return false;
                }
                let suffix = &program.classes[member].name[cls.name.len()..];
                let proposed = format!("{cand}{suffix}");
                ext.contains_class(&proposed) || used_class_names.contains(&proposed)
            }) {
                break cand;
            }
        };
        for &member in group {
            if !obf_class_names[member].is_empty() {
                continue;
            }
            let suffix = &program.classes[member].name[cls.name.len()..];
            let name = format!("{obf}{suffix}");
            used_class_names.insert(name.clone());
            obf_class_names[member] = name;
        }
    }

    // Assign Java inner/local/anonymous classes in parent-before-child order so each gets
    // `{obf_outer}${short}` (or `{obf_outer}${num}` for anonymous classes).
    if keep_inner_structure {
        let mut inner_gens: FxHashMap<usize, NameGen> = FxHashMap::default();
        let mut anon_seqs: FxHashMap<usize, usize> = FxHashMap::default();
        let mut remaining: Vec<usize> = sorted_cls_indices
            .iter()
            .copied()
            .filter(|&ci| java_enclosing_parent[ci].is_some())
            .collect();
        while !remaining.is_empty() {
            let mut next_remaining = Vec::new();
            let mut progressed = false;
            for ci in remaining {
                if !obf_class_names[ci].is_empty() {
                    continue;
                }
                let parent_ci = java_enclosing_parent[ci].unwrap();
                if obf_class_names[parent_ci].is_empty() {
                    next_remaining.push(ci);
                    continue;
                }
                progressed = true;
                if program.classes[ci].keep_flags.contains(KeepFlags::PIN_NAME) {
                    obf_class_names[ci] = program.classes[ci].name.clone();
                    used_class_names.insert(obf_class_names[ci].clone());
                    continue;
                }
                let parent_obf = obf_class_names[parent_ci].clone();
                let parent_pkg = parent_obf.rsplit_once('/').map_or("", |(p, _)| p);
                let orig_pkg = program.classes[ci]
                    .name
                    .rsplit_once('/')
                    .map_or("", |(p, _)| p);
                // If `ci` is package-coupled to `orig_pkg` and its parent moved to another package,
                // keep `ci` in `orig_pkg` to avoid `IllegalAccessError`.
                if pkg_coupled.contains(&ci) && parent_pkg != orig_pkg {
                    let name_gen = per_pkg_gens
                        .entry(orig_pkg.to_owned())
                        .or_insert_with(NameGen::new);
                    let obf = loop {
                        let simple = name_gen.next();
                        if orig_pkg.is_empty() && is_jvm_primitive_name(&simple) {
                            continue;
                        }
                        let cand = if orig_pkg.is_empty() {
                            simple
                        } else {
                            format!("{orig_pkg}/{simple}")
                        };
                        if !ext.contains_class(&cand) && !used_class_names.contains(&cand) {
                            break cand;
                        }
                    };
                    used_class_names.insert(obf.clone());
                    obf_class_names[ci] = obf;
                    continue;
                }
                let cand = if is_anon_inner[ci] {
                    let seq = anon_seqs.entry(parent_ci).or_insert(0);
                    loop {
                        *seq += 1;
                        let proposed = format!("{parent_obf}${}", *seq);
                        if !ext.contains_class(&proposed)
                            && !used_class_names.contains(&proposed)
                        {
                            break proposed;
                        }
                    }
                } else {
                    let inner_gen = inner_gens.entry(parent_ci).or_insert_with(NameGen::new);
                    loop {
                        let simple = inner_gen.next();
                        let proposed = format!("{parent_obf}${simple}");
                        if !ext.contains_class(&proposed)
                            && !used_class_names.contains(&proposed)
                        {
                            break proposed;
                        }
                    }
                };
                used_class_names.insert(cand.clone());
                obf_class_names[ci] = cand;
            }
            if !progressed {
                // Fallback for any disconnected cycle
                for ci in next_remaining {
                    obf_class_names[ci] = program.classes[ci].name.clone();
                }
                break;
            }
            remaining = next_remaining;
        }
    }

    let mut class_rename_map: FxHashMap<String, String> = FxHashMap::default();
    for (ci, cls) in program.classes.iter().enumerate() {
        class_rename_map.insert(cls.name.clone(), obf_class_names[ci].clone());
    }

    // 2. Method renaming via Union-Find for virtual override congruence & external pinning.
    let mut method_base = Vec::with_capacity(n);
    let mut total_methods = 0usize;
    for cls in &program.classes {
        method_base.push(total_methods);
        total_methods += cls.methods.len();
    }
    let mut uf = UnionFind::new(total_methods);
    let mut pinned_roots: FxHashSet<usize> = FxHashSet::default();
    let mut virtual_sig_to_node: FxHashMap<(usize, String, String), usize> = FxHashMap::default();

    for (ci, cls) in program.classes.iter().enumerate() {
        for (mi, m) in cls.methods.iter().enumerate() {
            if is_virtual_renamable_candidate(m) {
                virtual_sig_to_node.insert(
                    (ci, m.name.clone(), m.descriptor.clone()),
                    method_base[ci] + mi,
                );
            }
        }
    }

    let ancestors_by_cls: Vec<(Vec<usize>, Vec<String>)> = (0..n)
        .into_par_iter()
        .map(|ci| collect_ancestors(ci, &program.classes, &cls_idx_by_orig))
        .collect();

    fn pkg_of(name: &str) -> &str {
        name.rsplit_once('/').map_or("", |(p, _)| p)
    }
    let mut virt_methods_by_cls: Vec<FxHashMap<(&str, &str), (usize, u16)>> =
        Vec::with_capacity(n);
    for (ci, cls) in program.classes.iter().enumerate() {
        let mut map = FxHashMap::default();
        for (mi, m) in cls.methods.iter().enumerate() {
            if is_virtual_renamable_candidate(m) {
                map.insert(
                    (m.name.as_str(), m.descriptor.as_str()),
                    (method_base[ci] + mi, m.access_flags),
                );
            }
        }
        virt_methods_by_cls.push(map);
    }

    let mut ext_virt_by_ea: FxHashMap<&str, FxHashSet<(&str, &str)>> = FxHashMap::default();
    for (_, ext_ancs) in &ancestors_by_cls {
        for ea in ext_ancs {
            if ext_virt_by_ea.contains_key(ea.as_str()) {
                continue;
            }
            let mut set: FxHashSet<(&str, &str)> = FxHashSet::default();
            let mut q = VecDeque::from([ea.as_str()]);
            let mut visited: FxHashSet<&str> = FxHashSet::default();
            while let Some(cur) = q.pop_front() {
                if !visited.insert(cur) {
                    continue;
                }
                if let Some(info) = ext.classes.get(cur) {
                    for (n, d) in &info.virtual_methods {
                        set.insert((n.as_str(), d.as_str()));
                    }
                    if let Some(sup) = &info.super_name {
                        q.push_back(sup.as_str());
                    }
                    for iface in &info.interfaces {
                        q.push_back(iface.as_str());
                    }
                }
            }
            ext_virt_by_ea.insert(ea.as_str(), set);
        }
    }

    for ci in 0..n {
        let (ref prog_ancs, ref ext_ancs) = ancestors_by_cls[ci];
        let ci_pkg = pkg_of(&program.classes[ci].name);
        for (&(name, desc), &(nid, mflags)) in &virt_methods_by_cls[ci] {
            for &aci in prog_ancs {
                if aci == ci {
                    continue;
                }
                if let Some(&(anc_nid, anc_flags)) = virt_methods_by_cls[aci].get(&(name, desc)) {
                    // Only union if `ci`'s method actually overrides `aci`'s method:
                    // `public`/`protected` ancestor methods are always overridable, whereas a
                    // package-private ancestor method is only overridden by subclasses in the
                    // same package. Keeping cross-package package-private methods in distinct
                    // groups prevents accidental overrides or `LinkageError` after repackaging.
                    let anc_visible = (anc_flags & (ACC_PUBLIC | ACC_PROTECTED)) != 0
                        || pkg_of(&program.classes[aci].name) == ci_pkg;
                    if anc_visible {
                        uf.union(nid, anc_nid);
                    }
                }
            }
            if ext_ancs.iter().any(|ea| {
                ext_virt_by_ea
                    .get(ea.as_str())
                    .is_some_and(|m| m.contains(&(name, desc)))
            }) {
                let is_pkg_priv = (mflags & (ACC_PUBLIC | ACC_PROTECTED)) == 0;
                if !is_pkg_priv
                    || ext_ancs.iter().any(|ea| {
                        pkg_of(ea) == ci_pkg
                            && ext_virt_by_ea
                                .get(ea.as_str())
                                .is_some_and(|m| m.contains(&(name, desc)))
                    })
                {
                    pinned_roots.insert(nid);
                }
            }
        }

        // Inherited interface satisfaction & diamond unification:
        // A class `ci` may extend `Base` (which does not implement `Iface`) and implement `Iface`
        // (program or external) without redeclaring the method in `ci`, or extend an external
        // class (e.g. `android.view.View`) whose method satisfies a program interface implemented
        // by `ci`. Unify all public/protected declarations of `(name, desc)` across `ci`'s program
        // ancestors, and pin any inherited program-ancestor declaration matched by `ci`'s external
        // ancestors.
        if prog_ancs.len() > 1 {
            let mut first_pub_prot: FxHashMap<(&str, &str), usize> = FxHashMap::default();
            for &aci in prog_ancs {
                for (&(name, desc), &(nid, mflags)) in &virt_methods_by_cls[aci] {
                    if (mflags & (ACC_PUBLIC | ACC_PROTECTED)) == 0 {
                        continue;
                    }
                    if let Some(&prev_nid) = first_pub_prot.get(&(name, desc)) {
                        uf.union(nid, prev_nid);
                    } else {
                        first_pub_prot.insert((name, desc), nid);
                    }
                    if aci != ci
                        && ext_ancs.iter().any(|ea| {
                            ext_virt_by_ea
                                .get(ea.as_str())
                                .is_some_and(|m| m.contains(&(name, desc)))
                        })
                    {
                        pinned_roots.insert(nid);
                    }
                }
            }
        }
    }

    let mut pinned_method_nodes = vec![false; total_methods];
    let mut group_members: FxHashMap<usize, Vec<(usize, usize)>> = FxHashMap::default();
    let mut pinned_root_final: FxHashSet<usize> = FxHashSet::default();
    for r in pinned_roots {
        pinned_root_final.insert(uf.find(r));
    }
    for (ci, cls) in program.classes.iter().enumerate() {
        let is_ann_cls = (cls.access_flags & ACC_ANNOTATION) != 0;
        for (mi, m) in cls.methods.iter().enumerate() {
            let nid = method_base[ci] + mi;
            let pinned = m.name == "<init>"
                || m.name == "<clinit>"
                || is_ann_cls
                || m.keep_flags.contains(KeepFlags::PIN_NAME)
                || (m.access_flags & ACC_NATIVE) != 0
                || pinned_root_final.contains(&uf.find(nid));
            if is_virtual_renamable_candidate(m) {
                let root = uf.find(nid);
                if pinned {
                    pinned_root_final.insert(root);
                }
                group_members.entry(root).or_default().push((ci, mi));
            } else if pinned {
                pinned_method_nodes[nid] = true;
            }
        }
    }

    for &root in &pinned_root_final {
        if let Some(members) = group_members.get(&root) {
            for &(ci, mi) in members {
                pinned_method_nodes[method_base[ci] + mi] = true;
            }
        }
    }

    // Subclasses list for collision checking across virtual groups.
    let mut subclasses: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        if let Some(sup) = &cls.super_name
            && let Some(&si) = cls_idx_by_orig.get(sup)
        {
            subclasses[si].push(ci);
        }
        for i in &cls.interfaces {
            if let Some(&ii) = cls_idx_by_orig.get(i) {
                subclasses[ii].push(ci);
            }
        }
    }

    let mut used_method_sigs_per_cls: Vec<FxHashMap<String, FxHashSet<String>>> =
        vec![FxHashMap::default(); n];
    let mut obf_method_names = vec![String::new(); total_methods];

    // Pre-populate pinned methods' `(orig_name, obf_desc)` in `used_method_sigs_per_cls`.
    for (ci, cls) in program.classes.iter().enumerate() {
        for (mi, m) in cls.methods.iter().enumerate() {
            let nid = method_base[ci] + mi;
            let mapped_from_input = input_map.as_ref().and_then(|im| {
                im.methods
                    .get(&(cls.name.clone(), m.name.clone(), m.descriptor.clone()))
                    .cloned()
            });
            let forced_name = if pinned_method_nodes[nid] {
                Some(m.name.clone())
            } else {
                mapped_from_input
            };
            if let Some(chosen_name) = forced_name {
                obf_method_names[nid] = chosen_name.clone();
                let obf_desc = rewrite_method_desc(&m.descriptor, &class_rename_map);
                used_method_sigs_per_cls[ci]
                    .entry(obf_desc.clone())
                    .or_default()
                    .insert(chosen_name.clone());
                if is_virtual_renamable_candidate(m) {
                    let root = uf.find(nid);
                    if let Some(members) = group_members.get(&root) {
                        for &(mci, mmi) in members {
                            if obf_method_names[method_base[mci] + mmi].is_empty() {
                                obf_method_names[method_base[mci] + mmi] = chosen_name.clone();
                            }
                        }
                    }
                    let mut scope: FxHashSet<usize> = FxHashSet::default();
                    scope.extend(ancestors_by_cls[ci].0.iter().copied());
                    collect_descendants_into([ci], &subclasses, &mut scope);
                    for sc in scope {
                        used_method_sigs_per_cls[sc]
                            .entry(obf_desc.clone())
                            .or_default()
                            .insert(chosen_name.clone());
                    }
                }
            }
        }
    }

    // Assign virtual equivalence groups in deterministic sorted order.
    let mut roots: Vec<usize> = group_members
        .keys()
        .copied()
        .filter(|r| !pinned_root_final.contains(r))
        .collect();
    roots.sort_by_key(|&r| {
        let &(ci, mi) = &group_members[&r][0];
        (
            program.classes[ci].name.clone(),
            program.classes[ci].methods[mi].name.clone(),
            program.classes[ci].methods[mi].descriptor.clone(),
        )
    });

    for root in roots {
        let members = &group_members[&root];
        let &(c0, m0) = &members[0];
        if !obf_method_names[method_base[c0] + m0].is_empty() {
            continue;
        }
        let obf_desc = rewrite_method_desc(&program.classes[c0].methods[m0].descriptor, &class_rename_map);

        let mut scope_classes: FxHashSet<usize> = FxHashSet::default();
        for &(ci, _) in members {
            scope_classes.extend(ancestors_by_cls[ci].0.iter().copied());
        }
        collect_descendants_into(
            members.iter().map(|&(ci, _)| ci),
            &subclasses,
            &mut scope_classes,
        );
        let mut scope_ext_ancs: FxHashSet<&str> = FxHashSet::default();
        for &sc in &scope_classes {
            scope_ext_ancs.extend(ancestors_by_cls[sc].1.iter().map(String::as_str));
        }

        let mut name_gen = NameGen::new();
        let chosen = loop {
            let cand = name_gen.next();
            let prog_conflict = scope_classes.iter().any(|&sc| {
                used_method_sigs_per_cls[sc]
                    .get(obf_desc.as_str())
                    .is_some_and(|names| names.contains(cand.as_str()))
            });
            if prog_conflict {
                continue;
            }
            let ext_conflict = scope_ext_ancs.iter().any(|&ea| {
                ext_virt_by_ea
                    .get(ea)
                    .is_some_and(|m| m.contains(&(cand.as_str(), obf_desc.as_str())))
            });
            if !ext_conflict {
                break cand;
            }
        };

        for &sc in &scope_classes {
            used_method_sigs_per_cls[sc]
                .entry(obf_desc.clone())
                .or_default()
                .insert(chosen.clone());
        }
        for &(ci, mi) in members {
            obf_method_names[method_base[ci] + mi] = chosen.clone();
        }
    }

    // Assign remaining non-virtual (`private`/`static`) unpinned methods.
    // For `static` methods, reserve chosen `(obf_desc, name)` across the entire inheritance cone
    // (ancestors and descendants) so a subclass static method can never shadow an inherited
    // superclass static method after obfuscation.
    for &ci in &sorted_cls_indices {
        let cls = &program.classes[ci];
        let mut name_gen = NameGen::new();
        let (ref prog_ancs, ref ext_ancs) = ancestors_by_cls[ci];
        let mut static_scope: Option<FxHashSet<usize>> = None;
        for (mi, m) in cls.methods.iter().enumerate() {
            let nid = method_base[ci] + mi;
            if !obf_method_names[nid].is_empty() {
                continue;
            }
            let obf_desc = rewrite_method_desc(&m.descriptor, &class_rename_map);
            let is_static = (m.access_flags & ACC_STATIC) != 0;
            let scope_opt = if is_static {
                Some(static_scope.get_or_insert_with(|| {
                    let mut s: FxHashSet<usize> = prog_ancs.iter().copied().collect();
                    collect_descendants_into([ci], &subclasses, &mut s);
                    s
                }))
            } else {
                None
            };
            let chosen = loop {
                let cand = name_gen.next();
                if let Some(scope) = scope_opt.as_ref() {
                    if scope.iter().any(|&sc| {
                        used_method_sigs_per_cls[sc]
                            .get(obf_desc.as_str())
                            .is_some_and(|names| names.contains(cand.as_str()))
                    }) {
                        continue;
                    }
                    if ext_ancs.iter().any(|ea| {
                        ext_virt_by_ea
                            .get(ea.as_str())
                            .is_some_and(|m| m.contains(&(cand.as_str(), obf_desc.as_str())))
                    }) {
                        continue;
                    }
                } else if used_method_sigs_per_cls[ci]
                    .get(obf_desc.as_str())
                    .is_some_and(|names| names.contains(cand.as_str()))
                {
                    continue;
                }
                break cand;
            };
            if let Some(scope) = scope_opt {
                for &sc in scope.iter() {
                    used_method_sigs_per_cls[sc]
                        .entry(obf_desc.clone())
                        .or_default()
                        .insert(chosen.clone());
                }
            } else {
                used_method_sigs_per_cls[ci]
                    .entry(obf_desc)
                    .or_default()
                    .insert(chosen.clone());
            }
            obf_method_names[nid] = chosen;
        }
    }

    // 3. Field renaming.
    let mut field_base = Vec::with_capacity(n);
    let mut total_fields = 0usize;
    for cls in &program.classes {
        field_base.push(total_fields);
        total_fields += cls.fields.len();
    }
    let mut obf_field_names = vec![String::new(); total_fields];
    let mut used_fields_per_cls: Vec<FxHashMap<String, FxHashSet<String>>> =
        vec![FxHashMap::default(); n];
    for (ci, cls) in program.classes.iter().enumerate() {
        for (fi, f) in cls.fields.iter().enumerate() {
            let mapped_from_input = input_map.as_ref().and_then(|im| {
                im.fields
                    .get(&(cls.name.clone(), f.name.clone(), f.descriptor.clone()))
                    .cloned()
            });
            let forced_name = if f.keep_flags.contains(KeepFlags::PIN_NAME)
                || nesting.object_fields.contains(&(ci, fi))
            {
                Some(f.name.clone())
            } else {
                mapped_from_input
            };
            if let Some(chosen_name) = forced_name {
                let obf_desc = rewrite_type_desc(&f.descriptor, &class_rename_map);
                obf_field_names[field_base[ci] + fi] = chosen_name.clone();
                used_fields_per_cls[ci]
                    .entry(obf_desc.clone())
                    .or_default()
                    .insert(chosen_name.clone());
                if (f.access_flags & ACC_PRIVATE) == 0 {
                    let mut scope: FxHashSet<usize> = FxHashSet::default();
                    scope.extend(ancestors_by_cls[ci].0.iter().copied());
                    collect_descendants_into([ci], &subclasses, &mut scope);
                    for sc in scope {
                        used_fields_per_cls[sc]
                            .entry(obf_desc.clone())
                            .or_default()
                            .insert(chosen_name.clone());
                    }
                }
            }
        }
    }
    for &ci in &sorted_cls_indices {
        let cls = &program.classes[ci];
        let has_unpinned = cls
            .fields
            .iter()
            .enumerate()
            .any(|(fi, _)| obf_field_names[field_base[ci] + fi].is_empty());
        if !has_unpinned {
            continue;
        }
        let mut scope_classes: FxHashSet<usize> = FxHashSet::default();
        let (ref pancs, _) = ancestors_by_cls[ci];
        scope_classes.extend(pancs.iter().copied());
        collect_descendants_into([ci], &subclasses, &mut scope_classes);

        let mut name_gen = NameGen::new();
        for (fi, f) in cls.fields.iter().enumerate() {
            let fid = field_base[ci] + fi;
            if !obf_field_names[fid].is_empty() {
                continue;
            }
            let obf_desc = rewrite_type_desc(&f.descriptor, &class_rename_map);
            let chosen = loop {
                let cand = name_gen.next();
                let conflict = scope_classes.iter().any(|&sc| {
                    used_fields_per_cls[sc]
                        .get(obf_desc.as_str())
                        .is_some_and(|names| names.contains(cand.as_str()))
                });
                if !conflict {
                    break cand;
                }
            };
            for &sc in &scope_classes {
                used_fields_per_cls[sc]
                    .entry(obf_desc.clone())
                    .or_default()
                    .insert(chosen.clone());
            }
            obf_field_names[fid] = chosen;
        }
    }

    // Build `MappingReport` first so step-4 lookup tables can borrow `&str` without cloning keys.
    let is_ann_class: Vec<bool> = program
        .classes
        .iter()
        .map(|cls| (cls.access_flags & ACC_ANNOTATION) != 0)
        .collect();
    let field_is_static: Vec<Vec<bool>> = program
        .classes
        .iter()
        .map(|cls| {
            cls.fields
                .iter()
                .map(|f| (f.access_flags & ACC_STATIC) != 0)
                .collect()
        })
        .collect();
    let mut outline_names = FxHashMap::default();
    for (class_index, class) in program.classes.iter().enumerate() {
        for (method_index, method) in class.methods.iter().enumerate() {
            if method.keep_flags.contains(KeepFlags::OUTLINE) {
                let name = &obf_method_names[method_base[class_index] + method_index];
                let descriptor = rewrite_method_desc(&method.descriptor, &class_rename_map);
                outline_names.insert(
                    format!("L{};{}{}", class.name, method.name, method.descriptor),
                    format!("L{};{name}{descriptor}", obf_class_names[class_index]),
                );
            }
        }
    }
    let classes: Vec<ClassMapping> = program
        .classes
        .par_iter()
        .enumerate()
        .map(|(ci, cls)| {
            let field_maps = cls
                .fields
                .iter()
                .enumerate()
                .map(|(fi, f)| FieldMapping {
                    synthesized: f.keep_flags.contains(KeepFlags::SYNTHESIZED),
                    orig_name: f.name.clone(),
                    obf_name: obf_field_names[field_base[ci] + fi].clone(),
                    orig_descriptor: f.descriptor.clone(),
                })
                .collect();
            let method_maps = cls
                .methods
                .iter()
                .enumerate()
                .map(|(mi, m)| MethodMapping {
                    synthesized: m.keep_flags.contains(KeepFlags::SYNTHESIZED),
                    outline: m.keep_flags.contains(KeepFlags::OUTLINE),
                    orig_name: m.name.clone(),
                    obf_name: obf_method_names[method_base[ci] + mi].clone(),
                    orig_descriptor: m.descriptor.clone(),
                    non_inlined_line_ranges: collect_non_inlined_line_ranges(m),
                    mapped_lines: m.mapped_lines.iter().cloned().map(|mut range| {
                        if let Some(site) = &mut range.outline_callsite
                            && let Some(name) = outline_names.get(&site.outline)
                        {
                            site.outline.clone_from(name);
                        }
                        range
                    }).collect(),
                    pc_line_ranges: Vec::new(),
                })
                .collect();
            ClassMapping {
                synthesized: cls.keep_flags.contains(KeepFlags::SYNTHESIZED),
                orig_name: cls.name.clone(),
                obf_name: obf_class_names[ci].clone(),
                orig_source_file: orig_source_files[ci].clone(),
                fields: field_maps,
                methods: method_maps,
            }
        })
        .collect();
    let report = MappingReport { classes };

    // 4. Rewrite all classes, fields, methods, IR instructions, structural attributes, and @kotlin.Metadata in parallel.
    {
        let metadata = kotlin_metadata::Index::new(&report.classes, &class_rename_map, all_program_classes);
        let mut field_rename_map: FxHashMap<(&str, &str, &str), (&str, bool)> = FxHashMap::default();
        let mut method_rename_map: FxHashMap<(&str, &str, &str), &str> = FxHashMap::default();
        let mut ann_method_map: FxHashMap<(&str, &str), &str> = FxHashMap::default();

        for (ci, cm) in report.classes.iter().enumerate() {
            let cls_orig = cm.orig_name.as_str();
            for (fi, fm) in cm.fields.iter().enumerate() {
                field_rename_map.insert(
                    (cls_orig, fm.orig_name.as_str(), fm.orig_descriptor.as_str()),
                    (fm.obf_name.as_str(), field_is_static[ci][fi]),
                );
            }
            let is_ann = is_ann_class[ci];
            for mm in &cm.methods {
                method_rename_map.insert(
                    (cls_orig, mm.orig_name.as_str(), mm.orig_descriptor.as_str()),
                    mm.obf_name.as_str(),
                );
                if is_ann {
                    ann_method_map.insert((cls_orig, mm.orig_name.as_str()), mm.obf_name.as_str());
                }
            }
        }

        let ctx = RewriteContext {
            class_map: &class_rename_map,
            field_map: &field_rename_map,
            method_map: &method_rename_map,
            ann_method_map: &ann_method_map,
            pre_super: &pre_super,
            pre_ifaces: &pre_ifaces,
        };

        // Collect `-identifiernamestring` matched fields and methods (in original-name space).
        let mut id_name_fields: FxHashSet<(String, String, String)> = FxHashSet::default();
        let mut id_name_methods: FxHashSet<(String, String, String)> = FxHashSet::default();
        let program_orig_names: FxHashSet<String> = program
            .classes
            .iter()
            .map(|c| c.name.clone())
            .collect();
        if !rules.identifier_name_strings.is_empty() {
            for cls in &program.classes {
                let ann_dots: Vec<String> = cls
                    .annotations
                    .iter()
                    .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                    .collect();
                for spec in &rules.identifier_name_strings {
                    if r8x_proguard::matches_class_header(spec, cls.access_flags, &cls.name, &ann_dots)
                        .is_none()
                    {
                        continue;
                    }
                    for ms in &spec.members {
                        for f in &cls.fields {
                            let fanns: Vec<String> = f
                                .annotations
                                .iter()
                                .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                                .collect();
                            if r8x_proguard::matches_member_spec(
                                ms,
                                false,
                                f.access_flags,
                                &f.name,
                                &f.descriptor,
                                &fanns,
                            )
                            .is_some()
                            {
                                id_name_fields.insert((
                                    cls.name.clone(),
                                    f.name.clone(),
                                    f.descriptor.clone(),
                                ));
                            }
                        }
                        for m in &cls.methods {
                            let manns: Vec<String> = m
                                .annotations
                                .iter()
                                .map(|a| r8x_proguard::descriptor_to_dot(&a.descriptor))
                                .collect();
                            if r8x_proguard::matches_member_spec(
                                ms,
                                true,
                                m.access_flags,
                                &m.name,
                                &m.descriptor,
                                &manns,
                            )
                            .is_some()
                            {
                                id_name_methods.insert((
                                    cls.name.clone(),
                                    m.name.clone(),
                                    m.descriptor.clone(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        let matches_id_name = |is_method: bool, owner: &str, name: &str, descriptor: &str| -> bool {
            if rules.identifier_name_strings.is_empty() {
                return false;
            }
            if program_orig_names.contains(owner) {
                let key = (owner.to_owned(), name.to_owned(), descriptor.to_owned());
                return if is_method {
                    id_name_methods.contains(&key)
                } else {
                    id_name_fields.contains(&key)
                };
            }
            // Boot / library / external target not in `program.classes`.
            for spec in &rules.identifier_name_strings {
                if r8x_proguard::matches_class_header(spec, ACC_PUBLIC, owner, &[]).is_none() {
                    continue;
                }
                for ms in &spec.members {
                    if r8x_proguard::matches_member_spec(
                        ms,
                        is_method,
                        ACC_PUBLIC,
                        name,
                        descriptor,
                        &[],
                    )
                    .is_some()
                    {
                        return true;
                    }
                }
            }
            false
        };

        program.classes.par_iter_mut().enumerate().for_each(|(ci, cls)| {
            let orig_cls_name = cls.name.clone();
            let obf_cls_name = obf_class_names[ci].clone();
            let adapt_strings = rules.adapts_class_strings(&orig_cls_name.replace('/', "."));

            cls.name = obf_cls_name.clone();
            if let Some(sup) = &mut cls.super_name {
                *sup = ctx.remap_class(sup);
            }
            for iface in &mut cls.interfaces {
                *iface = ctx.remap_class(iface);
            }
            if let Some(sig) = &mut cls.signature {
                *sig = rewrite_generic_signature(sig, ctx.class_map);
            }
            if let Some(em) = &mut cls.enclosing_method {
                let orig_owner = em.class_name.clone();
                em.class_name = ctx.remap_class(&orig_owner);
                if let (Some(mn), Some(md)) = (&mut em.method_name, &mut em.method_descriptor) {
                    let new_n = ctx.resolve_method_name(&orig_owner, mn, md);
                    *md = rewrite_method_desc(md, ctx.class_map);
                    *mn = new_n;
                }
            }
            for ic in &mut cls.inner_classes {
                let ic_orig = ic.inner_class.clone();
                let ic_obf = ctx.remap_class(&ic_orig);
                let ic_renamed = ic_orig != ic_obf;
                ic.inner_class = ic_obf.clone();
                if let Some(oc) = &mut ic.outer_class {
                    *oc = ctx.remap_class(oc);
                }
                if ic_renamed && ic.inner_name.is_some() {
                    let simple = ic_obf
                        .rsplit_once('$')
                        .or_else(|| ic_obf.rsplit_once('/'))
                        .map_or(ic_obf.as_str(), |(_, s)| s);
                    ic.inner_name = Some(simple.to_owned());
                }
            }
            cls.annotations.retain_mut(|ann| {
                ann.descriptor != kotlin_metadata::ANNOTATION || metadata.rewrite(ann, &report.classes[ci]).is_some()
            });
            for ann in &mut cls.annotations {
                ctx.rewrite_annotation(ann);
            }

            let has_record_to_string = cls.methods.iter().any(|m| {
                (m.name == "toString" && m.descriptor == "()Ljava/lang/String;"
                    || m.name.starts_with("$r8x$record$toString$"))
                    && m.blocks.iter().any(|b| {
                        b.insns.iter().any(|s| {
                            matches!(
                                &s.insn,
                                IrInsn::Invoke {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } if owner == "java/lang/Class"
                                    && name == "getSimpleName"
                                    && descriptor == "()Ljava/lang/String;"
                            )
                        })
                    })
                    && m.blocks.iter().any(|b| {
                        b.insns.iter().any(|s| {
                            matches!(&s.insn, IrInsn::ConstString { value, .. } if value == "]")
                        })
                    })
            });
            let mut record_field_renames: FxHashMap<String, String> = FxHashMap::default();
            if has_record_to_string {
                for (fi, f) in cls.fields.iter().enumerate() {
                    if (f.access_flags & ACC_STATIC) == 0 {
                        let obf_n = &obf_field_names[field_base[ci] + fi];
                        if obf_n != &f.name {
                            record_field_renames.insert(f.name.clone(), obf_n.clone());
                        }
                    }
                }
            }

            for (fi, f) in cls.fields.iter_mut().enumerate() {
                let is_id_field = !id_name_fields.is_empty()
                    && id_name_fields.contains(&(
                        orig_cls_name.clone(),
                        f.name.clone(),
                        f.descriptor.clone(),
                    ));
                f.name = obf_field_names[field_base[ci] + fi].clone();
                f.descriptor = rewrite_type_desc(&f.descriptor, ctx.class_map);
                if (adapt_strings || is_id_field)
                    && (f.access_flags & ACC_STATIC) != 0
                    && let Some(crate::ir::ConstValue::String(s)) = &mut f.constant_value
                {
                    *s = adapt_class_string_literal(s, ctx.class_map);
                }
                if let Some(sig) = &mut f.signature {
                    *sig = rewrite_generic_signature(sig, ctx.class_map);
                }
                for ann in &mut f.annotations {
                    ctx.rewrite_annotation(ann);
                }
            }

            for (mi, m) in cls.methods.iter_mut().enumerate() {
                let is_record_to_string = has_record_to_string
                    && !record_field_renames.is_empty()
                    && (m.name == "toString" || m.name.starts_with("$r8x$record$toString$"));
                m.name = obf_method_names[method_base[ci] + mi].clone();
                m.descriptor = rewrite_method_desc(&m.descriptor, ctx.class_map);
                for ex in &mut m.exceptions {
                    *ex = ctx.remap_class(ex);
                }
                if let Some(sig) = &mut m.signature {
                    *sig = rewrite_generic_signature(sig, ctx.class_map);
                }
                for ann in &mut m.annotations {
                    ctx.rewrite_annotation(ann);
                }
                if let Some(def) = &mut m.annotation_default {
                    ctx.rewrite_ann_value(def);
                }
                for slot in &mut m.parameter_annotations {
                    for ann in slot {
                        ctx.rewrite_annotation(ann);
                    }
                }
                for ty in &mut m.value_types {
                    if let IrType::Ref(d) = ty {
                        *d = rewrite_type_desc(d, ctx.class_map);
                    }
                }
                // Method-wide collection of ConstString values fed into `-identifiernamestring` targets
                // (works across split basic blocks and through Copy definitions).
                let mut id_string_vals: FxHashSet<crate::ir::ValueId> = FxHashSet::default();
                if !rules.identifier_name_strings.is_empty() {
                    let mut def_sources: FxHashMap<crate::ir::ValueId, Vec<crate::ir::ValueId>> =
                        FxHashMap::default();
                    let mut queue: Vec<crate::ir::ValueId> = Vec::new();
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::Copy { dst, src, .. } => {
                                    def_sources.entry(*dst).or_default().push(*src);
                                }
                                IrInsn::PutStatic {
                                    src,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                }
                                | IrInsn::PutField {
                                    src,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } if matches_id_name(false, owner, name, descriptor) => {
                                    if id_string_vals.insert(*src) {
                                        queue.push(*src);
                                    }
                                }
                                IrInsn::Invoke {
                                    owner,
                                    name,
                                    descriptor,
                                    args,
                                    ..
                                } if matches_id_name(true, owner, name, descriptor) => {
                                    for &a in args {
                                        if id_string_vals.insert(a) {
                                            queue.push(a);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    while let Some(v) = queue.pop() {
                        if let Some(srcs) = def_sources.get(&v) {
                            for &s in srcs {
                                if id_string_vals.insert(s) {
                                    queue.push(s);
                                }
                            }
                        }
                    }
                }
                for blk in &mut m.blocks {
                    for ch in &mut blk.catch_handlers {
                        if let Some(ct) = &mut ch.catch_type {
                            *ct = ctx.remap_class(ct);
                        }
                    }
                    for stmt in &mut blk.insns {
                        ctx.rewrite_insn(&mut stmt.insn);
                        if let IrInsn::ConstString { dst, value } = &mut stmt.insn {
                            if adapt_strings || id_string_vals.contains(dst) {
                                *value = adapt_class_string_literal(value, ctx.class_map);
                            } else if is_record_to_string {
                                if let Some(inner) = value.strip_prefix('[').and_then(|s| s.strip_suffix('='))
                                    && let Some(obf_f) = record_field_renames.get(inner)
                                {
                                    *value = format!("[{obf_f}=");
                                } else if let Some(inner) = value.strip_prefix(", ").and_then(|s| s.strip_suffix('='))
                                    && let Some(obf_f) = record_field_renames.get(inner)
                                {
                                    *value = format!(", {obf_f}=");
                                } else if let Some(inner) = value.strip_suffix('=')
                                    && let Some(obf_f) = record_field_renames.get(inner)
                                {
                                    *value = format!("{obf_f}=");
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    (report, class_rename_map)
}

/// Adapt a string literal inside an `-adaptclassstrings` class if it names an obfuscated program class.
fn adapt_class_string_literal(literal: &str, class_map: &FxHashMap<String, String>) -> String {
    if literal.is_empty() || literal.contains('/') || literal.contains(char::is_whitespace) {
        return literal.to_owned();
    }
    let mut base = literal;
    let mut array_suffix = 0usize;
    while let Some(stripped) = base.strip_suffix("[]") {
        base = stripped;
        array_suffix += 1;
    }
    if base.is_empty() {
        return literal.to_owned();
    }
    let internal = base.replace('.', "/");
    if let Some(obf_internal) = class_map.get(&internal) {
        let mut out = obf_internal.replace('/', ".");
        for _ in 0..array_suffix {
            out.push_str("[]");
        }
        out
    } else {
        literal.to_owned()
    }
}

/// Update `report` entries for methods emitted with shared `pc2pc` debug tables so ProGuard/Retrace
/// maps DEX 1-based PC offsets (`pc + 1`) back to the method's original or inlined stack frames.
pub fn apply_pc2pc_mappings(
    report: &mut MappingReport,
    pc2pc_maps: &[(usize, usize, Vec<(u32, u32, u32)>)],
) {
    for (class_idx, method_idx, spans) in pc2pc_maps {
        let Some(cm) = report.classes.get_mut(*class_idx) else {
            continue;
        };
        let Some(mm) = cm.methods.get_mut(*method_idx) else {
            continue;
        };
        let mut old_inline = std::mem::take(&mut mm.mapped_lines);
        old_inline.sort_unstable_by_key(|range| range.mapped_start);
        let lookup = |line| {
            let index = old_inline.partition_point(|range| range.mapped_end < line);
            old_inline.get(index).filter(|range| range.mapped_start <= line)
        };
        let mut virtual_positions = FxHashSet::default();
        mm.non_inlined_line_ranges.clear();
        mm.pc_line_ranges.clear();

        for &(s, e, ir_line) in spans {
            if let Some(r) = lookup(ir_line) {
                if let Some(site) = &r.outline_callsite {
                    virtual_positions.extend(site.positions.iter().copied());
                }
                if let Some(last) = mm.mapped_lines.last_mut()
                    && last.mapped_end + 1 == s
                    && last.frames == r.frames
                    && last.outline_callsite == r.outline_callsite
                {
                    last.mapped_end = e;
                } else {
                    mm.mapped_lines.push(MappedLineRange {
                        mapped_start: s,
                        mapped_end: e,
                        frames: r.frames.clone(),
                        outline_callsite: r.outline_callsite.clone(),
                    });
                }
            } else if let Some(last) = mm.pc_line_ranges.last_mut()
                && last.1 + 1 == s
                && last.2 == ir_line
            {
                last.1 = e;
            } else {
                mm.pc_line_ranges.push((s, e, ir_line));
            }
        }
        mm.mapped_lines.extend(old_inline.into_iter().filter(|range| {
            virtual_positions.contains(&range.mapped_start)
        }));
    }
}

fn is_virtual_renamable_candidate(m: &IrMethod) -> bool {
    m.name != "<init>"
        && m.name != "<clinit>"
        && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
}

fn compute_package_coupled_classes(
    program: &IrProgram,
    rules: &RuleSet,
    cls_idx: &FxHashMap<String, usize>,
    ext: &ExternalHierarchy,
) -> FxHashSet<usize> {
    let mut coupled = FxHashSet::default();
    if !rules.allow_access_modification {
        let is_public_cls: Vec<bool> = program
            .classes
            .iter()
            .map(|c| (c.access_flags & ACC_PUBLIC) != 0)
            .collect();
        let mut pkg_priv_field: FxHashMap<(String, String, String), bool> = FxHashMap::default();
        let mut pkg_priv_method: FxHashMap<(String, String, String), bool> = FxHashMap::default();
        for cls in &program.classes {
            for f in &cls.fields {
                if (f.access_flags & (ACC_PUBLIC | ACC_PRIVATE)) == 0 {
                    pkg_priv_field
                        .insert((cls.name.clone(), f.name.clone(), f.descriptor.clone()), true);
                }
            }
            for m in &cls.methods {
                if (m.access_flags & (ACC_PUBLIC | ACC_PRIVATE)) == 0 {
                    pkg_priv_method
                        .insert((cls.name.clone(), m.name.clone(), m.descriptor.clone()), true);
                }
            }
        }
        let resolve_field_decl = |start_owner: &str, name: &str, desc: &str| -> Option<usize> {
            let mut cur = cls_idx.get(start_owner).copied();
            let mut seen = FxHashSet::default();
            while let Some(idx) = cur {
                if !seen.insert(idx) {
                    break;
                }
                let c = &program.classes[idx];
                if c.fields
                    .iter()
                    .any(|f| f.name == name && f.descriptor == desc)
                {
                    return Some(idx);
                }
                cur = c
                    .super_name
                    .as_deref()
                    .and_then(|s| cls_idx.get(s).copied());
            }
            None
        };
        let resolve_method_decl = |start_owner: &str, name: &str, desc: &str| -> Option<usize> {
            let mut cur = cls_idx.get(start_owner).copied();
            let mut seen = FxHashSet::default();
            while let Some(idx) = cur {
                if !seen.insert(idx) {
                    break;
                }
                let c = &program.classes[idx];
                if c.methods
                    .iter()
                    .any(|m| m.name == name && m.descriptor == desc)
                {
                    return Some(idx);
                }
                cur = c
                    .super_name
                    .as_deref()
                    .and_then(|s| cls_idx.get(s).copied());
            }
            None
        };
        let couple_desc_if_non_public =
            |ci: usize, desc: &str, coupled: &mut FxHashSet<usize>| {
                let trimmed = desc.trim_start_matches('[');
                if let Some(internal) = trimmed.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                    && let Some(&oi) = cls_idx.get(internal)
                    && !is_public_cls[oi]
                {
                    coupled.insert(ci);
                    coupled.insert(oi);
                }
            };
        fn pkg_of(name: &str) -> &str {
        name.rsplit_once('/').map_or("", |(p, _)| p)
    }

        for (ci, cls) in program.classes.iter().enumerate() {
            if !is_public_cls[ci] {
                coupled.insert(ci);
            }
            if let Some(sup) = &cls.super_name
                && let Some(&si) = cls_idx.get(sup)
                && !is_public_cls[si]
            {
                coupled.insert(ci);
                coupled.insert(si);
            }
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_idx.get(iface)
                    && !is_public_cls[ii]
                {
                    coupled.insert(ci);
                    coupled.insert(ii);
                }
            }
            for f in &cls.fields {
                couple_desc_if_non_public(ci, &f.descriptor, &mut coupled);
            }
            let ci_pkg = pkg_of(&cls.name);
            for m in &cls.methods {
                if let Some((params, ret)) = parse_method_descriptor(&m.descriptor) {
                    for p in params {
                        couple_desc_if_non_public(ci, p, &mut coupled);
                    }
                    couple_desc_if_non_public(ci, ret, &mut coupled);
                }
                // Couple a subclass that overrides a same-package package-private superclass method
                // so repackaging / package-flattening never splits them into different packages.
                if m.name != "<init>"
                    && m.name != "<clinit>"
                    && (m.access_flags & (ACC_STATIC | ACC_PRIVATE)) == 0
                {
                    let mut sup_opt = cls
                        .super_name
                        .as_deref()
                        .and_then(|s| cls_idx.get(s).copied());
                    let mut seen = FxHashSet::default();
                    while let Some(si) = sup_opt {
                        if !seen.insert(si) {
                            break;
                        }
                        let sc = &program.classes[si];
                        if pkg_of(&sc.name) == ci_pkg
                            && sc.methods.iter().any(|sm| {
                                sm.name == m.name
                                    && sm.descriptor == m.descriptor
                                    && (sm.access_flags
                                        & (ACC_PUBLIC | ACC_PROTECTED | ACC_PRIVATE | ACC_STATIC))
                                        == 0
                            })
                        {
                            coupled.insert(ci);
                            coupled.insert(si);
                            break;
                        }
                        sup_opt = sc
                            .super_name
                            .as_deref()
                            .and_then(|s| cls_idx.get(s).copied());
                    }
                }
                for blk in &m.blocks {
                    for h in &blk.catch_handlers {
                        if let Some(ct) = &h.catch_type
                            && let Some(&oi) = cls_idx.get(ct)
                            && !is_public_cls[oi]
                        {
                            coupled.insert(ci);
                            coupled.insert(oi);
                        }
                    }
                    for stmt in &blk.insns {
                        match &stmt.insn {
                            IrInsn::ConstClass { descriptor, .. }
                            | IrInsn::NewInstance {
                                class_desc: descriptor,
                                ..
                            }
                            | IrInsn::NewArray {
                                array_desc: descriptor,
                                ..
                            }
                            | IrInsn::CheckCast {
                                type_desc: descriptor,
                                ..
                            }
                            | IrInsn::InstanceOf {
                                type_desc: descriptor,
                                ..
                            } => {
                                couple_desc_if_non_public(ci, descriptor, &mut coupled);
                            }
                            IrInsn::GetStatic {
                                owner,
                                name,
                                descriptor,
                                ..
                            }
                            | IrInsn::PutStatic {
                                owner,
                                name,
                                descriptor,
                                ..
                            }
                            | IrInsn::GetField {
                                owner,
                                name,
                                descriptor,
                                ..
                            }
                            | IrInsn::PutField {
                                owner,
                                name,
                                descriptor,
                                ..
                            } => {
                                couple_desc_if_non_public(ci, descriptor, &mut coupled);
                                if owner != &cls.name {
                                    if let Some(&oi) = cls_idx.get(owner)
                                        && !is_public_cls[oi]
                                    {
                                        coupled.insert(ci);
                                        coupled.insert(oi);
                                    }
                                    if let Some(decl_i) = resolve_field_decl(owner, name, descriptor)
                                        && decl_i != ci
                                        && (!is_public_cls[decl_i]
                                            || pkg_priv_field.contains_key(&(
                                                program.classes[decl_i].name.clone(),
                                                name.clone(),
                                                descriptor.clone(),
                                            )))
                                    {
                                        coupled.insert(ci);
                                        coupled.insert(decl_i);
                                    }
                                }
                            }
                            IrInsn::Invoke {
                                owner,
                                name,
                                descriptor,
                                ..
                            } => {
                                if let Some((params, ret)) = parse_method_descriptor(descriptor) {
                                    for p in params {
                                        couple_desc_if_non_public(ci, p, &mut coupled);
                                    }
                                    couple_desc_if_non_public(ci, ret, &mut coupled);
                                }
                                if owner != &cls.name {
                                    if let Some(&oi) = cls_idx.get(owner)
                                        && !is_public_cls[oi]
                                    {
                                        coupled.insert(ci);
                                        coupled.insert(oi);
                                    }
                                    if let Some(decl_i) =
                                        resolve_method_decl(owner, name, descriptor)
                                        && decl_i != ci
                                        && (!is_public_cls[decl_i]
                                            || pkg_priv_method.contains_key(&(
                                                program.classes[decl_i].name.clone(),
                                                name.clone(),
                                                descriptor.clone(),
                                            )))
                                    {
                                        coupled.insert(ci);
                                        coupled.insert(decl_i);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    // External (boot/classpath) classes cannot be access-widened, so keep any program class that
    // references an external class in the same package inside that original package.
    for (ci, cls) in program.classes.iter().enumerate() {
        if coupled.contains(&ci) {
            continue;
        }
        let Some((orig_pkg, _)) = cls.name.rsplit_once('/') else {
            continue;
        };
        let refs_same_pkg_ext = |target: &str| -> bool {
            !cls_idx.contains_key(target)
                && ext.contains_class(target)
                && target.rsplit_once('/').is_some_and(|(tp, _)| tp == orig_pkg)
        };
        let desc_same_pkg_ext = |desc: &str| -> bool {
            let trimmed = desc.trim_start_matches('[');
            trimmed
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix(';'))
                .is_some_and(refs_same_pkg_ext)
        };
        let owner_same_pkg_ext = |owner: &str| -> bool {
            if owner.starts_with('[') {
                desc_same_pkg_ext(owner)
            } else {
                refs_same_pkg_ext(owner)
            }
        };

        if cls.super_name.as_deref().is_some_and(refs_same_pkg_ext)
            || cls.interfaces.iter().any(|i| refs_same_pkg_ext(i))
        {
            coupled.insert(ci);
            continue;
        }

        'method_scan: for m in &cls.methods {
            for blk in &m.blocks {
                if blk
                    .catch_handlers
                    .iter()
                    .any(|ch| ch.catch_type.as_deref().is_some_and(refs_same_pkg_ext))
                {
                    coupled.insert(ci);
                    break 'method_scan;
                }
                for stmt in &blk.insns {
                    let hit = match &stmt.insn {
                        IrInsn::ConstClass { descriptor, .. }
                        | IrInsn::NewInstance {
                            class_desc: descriptor,
                            ..
                        }
                        | IrInsn::NewArray {
                            array_desc: descriptor,
                            ..
                        }
                        | IrInsn::CheckCast {
                            type_desc: descriptor,
                            ..
                        }
                        | IrInsn::InstanceOf {
                            type_desc: descriptor,
                            ..
                        } => desc_same_pkg_ext(descriptor),
                        IrInsn::GetStatic { owner, .. }
                        | IrInsn::PutStatic { owner, .. }
                        | IrInsn::GetField { owner, .. }
                        | IrInsn::PutField { owner, .. }
                        | IrInsn::Invoke { owner, .. } => owner_same_pkg_ext(owner),
                        _ => false,
                    };
                    if hit {
                        coupled.insert(ci);
                        break 'method_scan;
                    }
                }
            }
        }
    }

    coupled
}

fn collect_ancestors(
    start: usize,
    classes: &[IrClass],
    cls_idx: &FxHashMap<String, usize>,
) -> (Vec<usize>, Vec<String>) {
    let mut prog_ancs = Vec::new();
    let mut ext_ancs = Vec::new();
    let mut seen_prog = FxHashSet::default();
    let mut seen_ext = FxHashSet::default();
    let mut q = VecDeque::from([start]);

    while let Some(ci) = q.pop_front() {
        if !seen_prog.insert(ci) {
            continue;
        }
        prog_ancs.push(ci);
        let c = &classes[ci];
        if let Some(sup) = &c.super_name {
            if let Some(&si) = cls_idx.get(sup) {
                q.push_back(si);
            } else if seen_ext.insert(sup.clone()) {
                ext_ancs.push(sup.clone());
            }
        }
        for iface in &c.interfaces {
            if let Some(&ii) = cls_idx.get(iface) {
                q.push_back(ii);
            } else if seen_ext.insert(iface.clone()) {
                ext_ancs.push(iface.clone());
            }
        }
    }
    (prog_ancs, ext_ancs)
}

fn collect_descendants_into(
    starts: impl IntoIterator<Item = usize>,
    subclasses: &[Vec<usize>],
    out: &mut FxHashSet<usize>,
) {
    let mut visited: FxHashSet<usize> = FxHashSet::default();
    let mut q = VecDeque::new();
    for start in starts {
        out.insert(start);
        if !subclasses[start].is_empty() && visited.insert(start) {
            q.push_back(start);
        }
    }
    while let Some(ci) = q.pop_front() {
        for &sub in &subclasses[ci] {
            if visited.insert(sub) {
                out.insert(sub);
                if !subclasses[sub].is_empty() {
                    q.push_back(sub);
                }
            }
        }
    }
}

fn collect_non_inlined_line_ranges(m: &IrMethod) -> Vec<(u32, u32)> {
    let mut inlined_lines: FxHashSet<u32> = FxHashSet::default();
    for r in &m.mapped_lines {
        for ln in r.mapped_start..=r.mapped_end {
            inlined_lines.insert(ln);
        }
    }

    let mut lines = Vec::new();
    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let Some(l) = stmt.line
                && l > 0
                && !inlined_lines.contains(&l)
            {
                lines.push(l);
            }
        }
        match blk.terminator {
            crate::ir::Terminator::Return(_, Some(l))
            | crate::ir::Terminator::Throw(_, Some(l))
            | crate::ir::Terminator::IfZero { line: Some(l), .. }
            | crate::ir::Terminator::IfCmp { line: Some(l), .. }
            | crate::ir::Terminator::Switch { line: Some(l), .. }
                if l > 0 && !inlined_lines.contains(&l) =>
            {
                lines.push(l);
            }
            _ => {}
        }
    }
    lines.sort_unstable();
    lines.dedup();

    let mut ranges = Vec::new();
    let mut cur: Option<(u32, u32)> = None;
    for l in lines {
        match cur {
            None => cur = Some((l, l)),
            Some((s, e)) if e + 1 == l => cur = Some((s, l)),
            Some(pair) => {
                ranges.push(pair);
                cur = Some((l, l));
            }
        }
    }
    if let Some(pair) = cur {
        ranges.push(pair);
    }
    ranges
}

struct RewriteContext<'a> {
    class_map: &'a FxHashMap<String, String>,
    field_map: &'a FxHashMap<(&'a str, &'a str, &'a str), (&'a str, bool)>,
    method_map: &'a FxHashMap<(&'a str, &'a str, &'a str), &'a str>,
    ann_method_map: &'a FxHashMap<(&'a str, &'a str), &'a str>,
    pre_super: &'a FxHashMap<String, Option<String>>,
    pre_ifaces: &'a FxHashMap<String, Vec<String>>,
}

impl<'a> RewriteContext<'a> {
    fn remap_class(&self, internal: &str) -> String {
        if internal.starts_with('[') {
            return rewrite_type_desc(internal, self.class_map);
        }
        self.class_map
            .get(internal)
            .cloned()
            .unwrap_or_else(|| internal.to_owned())
    }

    fn resolve_field_name(
        &self,
        owner: &str,
        name: &str,
        desc: &str,
        want_static: Option<bool>,
    ) -> String {
        let mut seen = FxHashSet::default();
        if let Some(obf) = self.resolve_field_name_rec(owner, name, desc, want_static, &mut seen) {
            return obf.to_owned();
        }
        if want_static.is_some() {
            let mut seen_any = FxHashSet::default();
            if let Some(obf) = self.resolve_field_name_rec(owner, name, desc, None, &mut seen_any)
            {
                return obf.to_owned();
            }
        }
        name.to_owned()
    }

    fn resolve_field_name_rec(
        &self,
        cur: &str,
        name: &str,
        desc: &str,
        want_static: Option<bool>,
        seen: &mut FxHashSet<&'a str>,
    ) -> Option<&'a str> {
        let (stored_k, sup_opt) = self.pre_super.get_key_value(cur)?;
        if !seen.insert(stored_k.as_str()) {
            return None;
        }
        if let Some(&(obf, is_static)) = self.field_map.get(&(stored_k.as_str(), name, desc))
            && want_static.is_none_or(|ws| ws == is_static)
        {
            return Some(obf);
        }
        if let Some(ifaces) = self.pre_ifaces.get(stored_k.as_str()) {
            for iface in ifaces {
                if let Some(obf) =
                    self.resolve_field_name_rec(iface.as_str(), name, desc, want_static, seen)
                {
                    return Some(obf);
                }
            }
        }
        if let Some(sup) = sup_opt {
            return self.resolve_field_name_rec(sup.as_str(), name, desc, want_static, seen);
        }
        None
    }

    fn resolve_method_name(&self, owner: &str, name: &str, desc: &str) -> String {
        if name == "<init>" || name == "<clinit>" {
            return name.to_owned();
        }
        let mut q = VecDeque::from([owner]);
        let mut seen = FxHashSet::default();
        while let Some(c) = q.pop_front() {
            if !seen.insert(c) {
                continue;
            }
            if let Some(&obf) = self.method_map.get(&(c, name, desc)) {
                return obf.to_owned();
            }
            if let Some(Some(sup)) = self.pre_super.get(c) {
                q.push_back(sup.as_str());
            }
            if let Some(ifaces) = self.pre_ifaces.get(c) {
                for i in ifaces {
                    q.push_back(i.as_str());
                }
            }
        }
        name.to_owned()
    }

    fn rewrite_insn(&self, insn: &mut IrInsn) {
        match insn {
            IrInsn::ConstClass { descriptor, .. }
            | IrInsn::NewInstance {
                class_desc: descriptor,
                ..
            }
            | IrInsn::NewArray {
                array_desc: descriptor,
                ..
            }
            | IrInsn::CheckCast {
                type_desc: descriptor,
                ..
            }
            | IrInsn::InstanceOf {
                type_desc: descriptor,
                ..
            } => {
                *descriptor = rewrite_type_desc(descriptor, self.class_map);
            }
            IrInsn::ConstMethodType { descriptor, .. } => {
                *descriptor = rewrite_method_desc(descriptor, self.class_map);
            }
            IrInsn::ConstMethodHandle { handle, .. } => {
                use r8x_classfile::MethodHandleKind;
                let (new_name, new_desc) = match handle.kind {
                    MethodHandleKind::GetStatic | MethodHandleKind::PutStatic => (
                        self.resolve_field_name(
                            &handle.owner,
                            &handle.name,
                            &handle.descriptor,
                            Some(true),
                        ),
                        rewrite_type_desc(&handle.descriptor, self.class_map),
                    ),
                    MethodHandleKind::GetField | MethodHandleKind::PutField => (
                        self.resolve_field_name(
                            &handle.owner,
                            &handle.name,
                            &handle.descriptor,
                            Some(false),
                        ),
                        rewrite_type_desc(&handle.descriptor, self.class_map),
                    ),
                    _ => (
                        self.resolve_method_name(&handle.owner, &handle.name, &handle.descriptor),
                        rewrite_method_desc(&handle.descriptor, self.class_map),
                    ),
                };
                handle.owner = self.remap_class(&handle.owner);
                handle.name = new_name;
                handle.descriptor = new_desc;
            }
            IrInsn::GetStatic {
                owner,
                name,
                descriptor,
                ..
            }
            | IrInsn::PutStatic {
                owner,
                name,
                descriptor,
                ..
            } => {
                let new_name = self.resolve_field_name(owner, name, descriptor, Some(true));
                *owner = self.remap_class(owner);
                *name = new_name;
                *descriptor = rewrite_type_desc(descriptor, self.class_map);
            }
            IrInsn::GetField {
                owner,
                name,
                descriptor,
                ..
            }
            | IrInsn::PutField {
                owner,
                name,
                descriptor,
                ..
            } => {
                let new_name = self.resolve_field_name(owner, name, descriptor, Some(false));
                *owner = self.remap_class(owner);
                *name = new_name;
                *descriptor = rewrite_type_desc(descriptor, self.class_map);
            }
            IrInsn::Invoke {
                owner,
                name,
                descriptor,
                ..
            } => {
                let new_name = self.resolve_method_name(owner, name, descriptor);
                *owner = self.remap_class(owner);
                *name = new_name;
                *descriptor = rewrite_method_desc(descriptor, self.class_map);
            }
            IrInsn::Param { ty, .. } | IrInsn::MoveException { ty, .. } => {
                if let IrType::Ref(d) = ty {
                    *d = rewrite_type_desc(d, self.class_map);
                }
            }
            _ => {}
        }
    }

    fn rewrite_annotation(&self, ann: &mut RawAnnotation) {
        let orig_ann_desc = ann.descriptor.clone();
        let orig_ann_internal = descriptor_to_internal(&orig_ann_desc);
        ann.descriptor = rewrite_type_desc(&ann.descriptor, self.class_map);
        for elem in &mut ann.elements {
            if let Some(&new_mname) = self
                .ann_method_map
                .get(&(orig_ann_internal, elem.name.as_str()))
            {
                elem.name = new_mname.to_owned();
            }
            self.rewrite_ann_value(&mut elem.value);
        }
    }

    fn rewrite_ann_value(&self, val: &mut AnnotationValue) {
        match val {
            AnnotationValue::Class(d) => {
                *d = rewrite_type_desc(d, self.class_map);
            }
            AnnotationValue::Enum {
                type_desc,
                const_name,
            } => {
                let owner = descriptor_to_internal(type_desc);
                let new_name = self.resolve_field_name(owner, const_name, type_desc, None);
                *type_desc = rewrite_type_desc(type_desc, self.class_map);
                *const_name = new_name;
            }
            AnnotationValue::Method {
                owner,
                name,
                descriptor,
            } => {
                let new_name = self.resolve_method_name(owner, name, descriptor);
                *owner = self.remap_class(owner);
                *name = new_name;
                *descriptor = rewrite_method_desc(descriptor, self.class_map);
            }
            AnnotationValue::Annotation(nested) => self.rewrite_annotation(nested),
            AnnotationValue::Array(items) => {
                for item in items {
                    self.rewrite_ann_value(item);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_type_desc_cow<'a>(
    desc: &'a str,
    class_map: &FxHashMap<String, String>,
) -> std::borrow::Cow<'a, str> {
    let dims = desc.bytes().take_while(|&b| b == b'[').count();
    let rest = &desc[dims..];
    if let Some(internal) = rest.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
        && let Some(mapped) = class_map.get(internal)
        && mapped != internal
    {
        let mut out = String::with_capacity(dims + mapped.len() + 2);
        for _ in 0..dims {
            out.push('[');
        }
        out.push('L');
        out.push_str(mapped);
        out.push(';');
        return std::borrow::Cow::Owned(out);
    }
    std::borrow::Cow::Borrowed(desc)
}

pub fn rewrite_type_desc(desc: &str, class_map: &FxHashMap<String, String>) -> String {
    rewrite_type_desc_cow(desc, class_map).into_owned()
}

pub fn rewrite_method_desc(desc: &str, class_map: &FxHashMap<String, String>) -> String {
    let Some((params, ret)) = parse_method_descriptor(desc) else {
        return desc.to_owned();
    };
    let ret_rewritten = rewrite_type_desc_cow(ret, class_map);
    let mut changed = matches!(ret_rewritten, std::borrow::Cow::Owned(_));
    let mut parts: Vec<std::borrow::Cow<'_, str>> = Vec::with_capacity(params.len());
    for p in params {
        let rp = rewrite_type_desc_cow(p, class_map);
        if matches!(rp, std::borrow::Cow::Owned(_)) {
            changed = true;
        }
        parts.push(rp);
    }
    if !changed {
        return desc.to_owned();
    }
    let mut out = String::with_capacity(desc.len());
    out.push('(');
    for p in &parts {
        out.push_str(p);
    }
    out.push(')');
    out.push_str(&ret_rewritten);
    out
}

/// Rewrite JVM generic `Signature` strings (`<T:Lp/Bound;>Lpkg/Outer<Lpkg/Arg;>.Inner;`).
pub fn rewrite_generic_signature(sig: &str, class_map: &FxHashMap<String, String>) -> String {
    let bytes = sig.as_bytes();
    let mut out = String::with_capacity(sig.len());
    let mut i = 0usize;

    // Parse optional leading formal type parameters `<Identifier:ClassBound?(:InterfaceBound)*>+>`
    // so type parameter names starting with or containing `T`/`L` (e.g. `<T:...>`, `<L:...>`,
    // `<KT:...>`) never swallow the bound signatures that follow `:`.
    if bytes.first() == Some(&b'<') {
        out.push('<');
        i += 1;
        while i < bytes.len() && bytes[i] != b'>' {
            let id_start = i;
            while i < bytes.len() && bytes[i] != b':' && bytes[i] != b'>' {
                i += 1;
            }
            out.push_str(&sig[id_start..i]);
            while i < bytes.len() && bytes[i] == b':' {
                out.push(':');
                i += 1;
                if i < bytes.len() && !matches!(bytes[i], b':' | b'>') {
                    rewrite_one_sig_type(sig, &mut i, class_map, &mut out);
                }
            }
        }
        if i < bytes.len() && bytes[i] == b'>' {
            out.push('>');
            i += 1;
        }
    }

    while i < bytes.len() {
        rewrite_one_sig_type(sig, &mut i, class_map, &mut out);
    }
    out
}

fn rewrite_one_sig_type(
    sig: &str,
    i: &mut usize,
    class_map: &FxHashMap<String, String>,
    out: &mut String,
) {
    let bytes = sig.as_bytes();
    if *i >= bytes.len() {
        return;
    }
    match bytes[*i] {
        b'[' => {
            out.push('[');
            *i += 1;
            rewrite_one_sig_type(sig, i, class_map, out);
        }
        b'T' => {
            let start = *i;
            while *i < bytes.len() && bytes[*i] != b';' {
                *i += 1;
            }
            if *i < bytes.len() {
                *i += 1;
            }
            out.push_str(&sig[start..*i]);
        }
        b'L' => {
            *i += 1;
            let mut cur_orig = String::new();
            while *i < bytes.len() && !matches!(bytes[*i], b';' | b'<' | b'.') {
                cur_orig.push(bytes[*i] as char);
                *i += 1;
            }
            let mut cur_obf = class_map
                .get(&cur_orig)
                .cloned()
                .unwrap_or_else(|| cur_orig.clone());
            let mut seg_buf = String::new();
            seg_buf.push('L');
            seg_buf.push_str(&cur_obf);

            // Parse optional `<type_args>` then `.Inner<type_args>` chain up to closing `;`.
            loop {
                if *i < bytes.len() && bytes[*i] == b'<' {
                    seg_buf.push('<');
                    *i += 1;
                    let nested_args = parse_type_args_segment(sig, i, class_map);
                    seg_buf.push_str(&nested_args);
                    if *i < bytes.len() && bytes[*i] == b'>' {
                        seg_buf.push('>');
                        *i += 1;
                    }
                }
                if *i < bytes.len() && bytes[*i] == b'.' {
                    *i += 1;
                    let mut inner_seg = String::new();
                    while *i < bytes.len() && !matches!(bytes[*i], b';' | b'<' | b'.') {
                        inner_seg.push(bytes[*i] as char);
                        *i += 1;
                    }
                    cur_orig = format!("{cur_orig}${inner_seg}");
                    let inner_obf = class_map
                        .get(&cur_orig)
                        .cloned()
                        .unwrap_or_else(|| format!("{cur_obf}${inner_seg}"));
                    let nested_prefix = format!("{cur_obf}$");
                    if let Some(rel) = inner_obf.strip_prefix(&nested_prefix) {
                        seg_buf.push('.');
                        seg_buf.push_str(rel);
                    } else {
                        // Inner class was flattened/repackaged separately: replace outer prefix cleanly.
                        seg_buf = format!("L{inner_obf}");
                    }
                    cur_obf = inner_obf;
                } else {
                    break;
                }
            }
            if *i < bytes.len() && bytes[*i] == b';' {
                seg_buf.push(';');
                *i += 1;
            }
            out.push_str(&seg_buf);
        }
        ch => {
            out.push(ch as char);
            *i += 1;
        }
    }
}

fn parse_type_args_segment(
    sig: &str,
    i: &mut usize,
    class_map: &FxHashMap<String, String>,
) -> String {
    let bytes = sig.as_bytes();
    let start = *i;
    let mut depth = 1usize;
    while *i < bytes.len() {
        match bytes[*i] {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    let inner = &sig[start..*i];
                    return rewrite_generic_signature(inner, class_map);
                }
            }
            _ => {}
        }
        *i += 1;
    }
    rewrite_generic_signature(&sig[start..], class_map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AnnotationElement, AnnotationVisibility, BasicBlock, BlockId, IrField, Stmt, Terminator, ValueId};
    use r8x_proguard::parse_rules_str;

    fn simple_method(flags: u16, name: &str, desc: &str, keep_flags: KeepFlags) -> IrMethod {
        IrMethod {
            access_flags: flags,
            name: name.to_owned(),
            descriptor: desc.to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: Vec::new(),
            ins_size: 1,
        }
    }

    #[test]
    fn enforces_virtual_override_congruence_external_pinning_repackaging_and_kotlin_metadata() {
        let mut ext_classes = FxHashMap::default();
        ext_classes.insert(
            "java/lang/Runnable".to_owned(),
            crate::ir::ExternalClassInfo {
                virtual_methods: [("run".to_owned(), "()V".to_owned())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
        );
        let ext = ExternalHierarchy {
            classes: ext_classes,
        };

        let base = IrClass {
            access_flags: ACC_PUBLIC,
            name: "pkg/Base".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("Base.java".to_owned()),
            signature: Some("Lpkg/Base<Ljava/lang/String;>;".to_owned()),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: vec![RawAnnotation {
                descriptor: "Lkotlin/Metadata;".to_owned(),
                visibility: AnnotationVisibility::Runtime,
                elements: Vec::new(),
            }],
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: ACC_PUBLIC,
                name: "count".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(ACC_PUBLIC, "work", "()V", KeepFlags::REACHABLE),
            ],
        };

        let mut sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "pkg/Sub".to_owned(),
            super_name: Some("pkg/Base".to_owned()),
            interfaces: vec!["java/lang/Runnable".to_owned()],
            source_file: Some("Sub.java".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(ACC_PUBLIC, "work", "()V", KeepFlags::REACHABLE),
                simple_method(ACC_PUBLIC, "run", "()V", KeepFlags::REACHABLE),
            ],
        };
        sub.methods[2].blocks[0].insns.push(Stmt {
            line: Some(15),
            insn: IrInsn::GetField {
                dst: ValueId(0),
                object: ValueId(0),
                owner: "pkg/Sub".to_owned(),
                name: "count".to_owned(),
                descriptor: "I".to_owned(),
                kind: crate::ir::RegKind::Prim32,
            },
        });
        sub.methods[2].value_types.push(IrType::Int);

        let unrenamed_kt = IrClass {
            access_flags: ACC_PUBLIC,
            name: "api/PinnedApi".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: vec![RawAnnotation {
                descriptor: "Lkotlin/Metadata;".to_owned(),
                visibility: AnnotationVisibility::Runtime,
                elements: vec![AnnotationElement {
                    name: "k".to_owned(),
                    value: AnnotationValue::Int(3),
                }],
            }],
            keep_flags: KeepFlags::REACHABLE | KeepFlags::PIN_NAME,
            fields: Vec::new(),
            methods: vec![simple_method(
                ACC_PUBLIC | ACC_STATIC,
                "entry",
                "()V",
                KeepFlags::REACHABLE | KeepFlags::PIN_NAME,
            )],
        };

        let mut prog = IrProgram {
            classes: vec![base, sub, unrenamed_kt],
        };
        let rules = parse_rules_str(
            "-allowaccessmodification\n-repackageclasses 'o'\n-renamesourcefileattribute SourceFile\n-keep class api.PinnedApi { *; }",
        )
        .unwrap();

        let (report, class_rename) = obfuscate_program(&mut prog, &rules, &ext);
        assert!(class_rename["pkg/Base"].starts_with("o/"));
        assert!(class_rename["pkg/Sub"].starts_with("o/"));
        assert_eq!(class_rename["api/PinnedApi"], "api/PinnedApi");

        // Virtual override congruence: Base.work == Sub.work obfuscated name; Runnable.run pinned!
        let base_work = &prog.classes[0].methods[1].name;
        let sub_work = &prog.classes[1].methods[1].name;
        assert_ne!(base_work, "work");
        assert_eq!(base_work, sub_work);
        assert_eq!(prog.classes[1].methods[2].name, "run");

        // Inherited field access `GetField { owner: "pkg/Sub", name: "count" }` rewritten!
        let obf_count = &prog.classes[0].fields[0].name;
        assert_ne!(obf_count, "count");
        match &prog.classes[1].methods[2].blocks[0].insns[0].insn {
            IrInsn::GetField { owner, name, .. } => {
                assert_eq!(owner, &class_rename["pkg/Sub"]);
                assert_eq!(name, obf_count);
            }
            other => panic!("unexpected insn {other:?}"),
        }

        // @kotlin.Metadata stripped on renamed Base, preserved on unrenamed api.PinnedApi!
        assert!(
            !prog.classes[0]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/Metadata;")
        );
        assert!(
            prog.classes[2]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/Metadata;")
        );
        assert_eq!(prog.classes[0].source_file.as_deref(), Some("SourceFile"));

        // Report keeps original descriptors & names cleanly.
        assert_eq!(report.classes[0].orig_name, "pkg/Base");
        assert_eq!(report.classes[0].obf_name, class_rename["pkg/Base"]);
    }

    #[test]
    fn resolves_superinterface_static_fields_and_prevents_subclass_field_shadowing() {
        use crate::ir::IrField;

        let iface = IrClass {
            access_flags: 0x0601,
            name: "pkg/ConstIface".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: 0x0019,
                name: "FILE_NAME".to_owned(),
                descriptor: "Ljava/lang/String;".to_owned(),
                constant_value: Some(crate::ir::ConstValue::String("AndroidManifest.xml".to_owned())),
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: Vec::new(),
        };

        let super_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "pkg/Parent".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: ACC_PUBLIC,
                name: "instVal".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: Vec::new(),
        };

        let child_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "pkg/Child".to_owned(),
            super_name: Some("pkg/Parent".to_owned()),
            interfaces: vec!["pkg/ConstIface".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "statVal".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "readBoth".to_owned(),
                descriptor: "(Lpkg/Child;)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::PIN_NAME,
                mapped_lines: Vec::new(),
                blocks: vec![crate::ir::BasicBlock {
                    id: crate::ir::BlockId(0),
                    insns: vec![
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::GetStatic {
                                dst: crate::ir::ValueId(1),
                                owner: "pkg/Child".to_owned(),
                                name: "FILE_NAME".to_owned(),
                                descriptor: "Ljava/lang/String;".to_owned(),
                                kind: crate::ir::RegKind::Ref,
                            },
                        },
                        crate::ir::Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: crate::ir::ValueId(2),
                                object: crate::ir::ValueId(0),
                                owner: "pkg/Child".to_owned(),
                                name: "instVal".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: crate::ir::RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: crate::ir::Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lpkg/Child;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![iface, super_cls, child_cls],
        };
        let rules = parse_rules_str("-keep class pkg.Child { public static void readBoth(pkg.Child); }").unwrap();
        obfuscate_program(&mut prog, &rules, &ExternalHierarchy::default());

        let obf_iface_field = &prog.classes[0].fields[0].name;
        let obf_parent_inst = &prog.classes[1].fields[0].name;
        let obf_child_stat = &prog.classes[2].fields[0].name;
        assert_ne!(
            obf_parent_inst, obf_child_stat,
            "subclass static field must not shadow superclass instance field of same type"
        );
        match &prog.classes[2].methods[0].blocks[0].insns[0].insn {
            IrInsn::GetStatic { name, .. } => assert_eq!(name, obf_iface_field),
            other => panic!("expected GetStatic, got {other:?}"),
        }
        match &prog.classes[2].methods[0].blocks[0].insns[1].insn {
            IrInsn::GetField { name, .. } => assert_eq!(name, obf_parent_inst),
            other => panic!("expected GetField, got {other:?}"),
        }
    }

    #[test]
    fn full_mode_defaults_repackageclasses_folds_sourcefile_and_guards_external_package() {
        let mut ext_classes = FxHashMap::default();
        ext_classes.insert(
            "ext/pkg/ExternalHelper".to_owned(),
            crate::ir::ExternalClassInfo::default(),
        );
        let ext = ExternalHierarchy {
            classes: ext_classes,
        };

        let free_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "app/feature/FreeClass".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("FreeClass.kt".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![simple_method(ACC_PUBLIC, "work", "()V", KeepFlags::REACHABLE)],
        };

        let ext_coupled_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "ext/pkg/Bridge".to_owned(),
            super_name: Some("ext/pkg/ExternalHelper".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("Bridge.java".to_owned()),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![simple_method(ACC_PUBLIC, "go", "()V", KeepFlags::REACHABLE)],
        };

        let mut prog = IrProgram {
            classes: vec![free_cls, ext_coupled_cls],
        };
        let rules = parse_rules_str(
            "-allowaccessmodification\n-keepattributes SourceFile,LineNumberTable\n-keep class entry.Main",
        )
        .unwrap();

        let (mut report, class_rename) =
            obfuscate_program_with_options(&mut prog, &rules, &ext, true);

        // Full Mode + -allowaccessmodification defaults to `-repackageclasses ""` for non-coupled classes.
        let free_obf = &class_rename["app/feature/FreeClass"];
        assert!(
            !free_obf.contains('/'),
            "expected FreeClass repackaged to root package, got {free_obf}"
        );
        assert!(!is_jvm_primitive_name(free_obf));
        assert_eq!(prog.classes[0].source_file.as_deref(), Some("SourceFile"));

        // Program class referencing external class in same package stays in `ext/pkg/`.
        let bridge_obf = &class_rename["ext/pkg/Bridge"];
        assert!(
            bridge_obf.starts_with("ext/pkg/") && bridge_obf != "ext/pkg/Bridge",
            "expected Bridge to stay in ext/pkg/, got {bridge_obf}"
        );

        assert_eq!(
            report.classes[0].orig_source_file.as_deref(),
            Some("FreeClass.kt")
        );
        assert_eq!(
            report.classes[1].orig_source_file.as_deref(),
            Some("Bridge.java")
        );

        // Verify `apply_pc2pc_mappings` rewrites both non-inlined and inline line ranges to PC spans.
        report.classes[0].methods[0].mapped_lines.push(MappedLineRange {
            outline_callsite: None,
            mapped_start: 1000,
            mapped_end: 1000,
            frames: vec![crate::ir::InlineFrame {
                synthesized: false,
                orig_class: "app/feature/Helper".to_owned(),
                orig_method: "inlineMe".to_owned(),
                orig_descriptor: "()V".to_owned(),
                orig_line: 77,
            }],
        });
        apply_pc2pc_mappings(&mut report, &[(0, 0, vec![(1, 4, 21), (5, 8, 1000)])]);
        assert!(report.classes[0].methods[0].non_inlined_line_ranges.is_empty());
        assert_eq!(
            report.classes[0].methods[0].pc_line_ranges,
            vec![(1, 4, 21)]
        );
        assert_eq!(report.classes[0].methods[0].mapped_lines[0].mapped_start, 5);
        assert_eq!(report.classes[0].methods[0].mapped_lines[0].mapped_end, 8);
        assert_eq!(
            report.classes[0].methods[0].mapped_lines[0].frames[0].orig_line,
            77
        );
    }

    #[test]
    fn prevents_diamond_class_and_interface_default_method_collision_and_static_override() {
        const ACC_INTERFACE: u16 = 0x0200;
        const ACC_ABSTRACT: u16 = 0x0400;

        let block_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Block".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE)],
        };

        let creator_iface = IrClass {
            access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            name: "p/Creator".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(
                    ACC_PUBLIC | ACC_ABSTRACT,
                    "newInstance",
                    "()Lp/Block;",
                    KeepFlags::REACHABLE,
                ),
                simple_method(
                    ACC_PUBLIC,
                    "newInstanceAt",
                    "(I)Lp/Block;",
                    KeepFlags::REACHABLE,
                ),
                simple_method(
                    ACC_PUBLIC,
                    "a",
                    "(Ljava/lang/String;)V",
                    KeepFlags::REACHABLE | KeepFlags::PIN_NAME,
                ),
            ],
        };

        let block_list = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/BlockList".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(
                    ACC_PUBLIC,
                    "createAt",
                    "(I)Lp/Block;",
                    KeepFlags::REACHABLE,
                ),
                simple_method(
                    ACC_PUBLIC,
                    "other",
                    "(Ljava/lang/String;)V",
                    KeepFlags::REACHABLE,
                ),
            ],
        };

        let block_array = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/BlockArray".to_owned(),
            super_name: Some("p/BlockList".to_owned()),
            interfaces: vec!["p/Creator".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(ACC_PUBLIC, "newInstance", "()Lp/Block;", KeepFlags::REACHABLE),
            ],
        };

        let base_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Base".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(ACC_PUBLIC, "getOffset", "(Lp/Block;)I", KeepFlags::REACHABLE),
            ],
        };

        let sub_cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Sub".to_owned(),
            super_name: Some("p/Base".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE),
                simple_method(
                    ACC_PUBLIC | ACC_STATIC,
                    "resolveMin",
                    "(Lp/Block;)I",
                    KeepFlags::REACHABLE,
                ),
            ],
        };

        let mut prog = IrProgram {
            classes: vec![
                block_cls,
                creator_iface,
                block_list,
                block_array,
                base_cls,
                sub_cls,
            ],
        };
        let rules = parse_rules_str("").unwrap();
        let (_report, _class_rename) =
            obfuscate_program(&mut prog, &rules, &ExternalHierarchy::default());

        let creator_new_at = &prog.classes[1].methods[1].name;
        let list_create_at = &prog.classes[2].methods[1].name;
        assert_ne!(
            creator_new_at, list_create_at,
            "Creator.newInstanceAt and BlockList.createAt must not collide across diamond descendant BlockArray"
        );

        let list_other = &prog.classes[2].methods[2].name;
        assert_ne!(
            list_other, "a",
            "BlockList.other(String) must not collide with pinned Creator.a(String) across BlockArray"
        );

        let base_get_offset = &prog.classes[4].methods[1].name;
        let sub_resolve_min = &prog.classes[5].methods[1].name;
        assert_ne!(
            base_get_offset, sub_resolve_min,
            "Sub.static must not collide with Base.virtual of the same signature"
        );
    }

    #[test]
    fn adaptclassstrings_rewrites_matching_class_literals_and_keeppackagenames_preserves_pkg() {
        let target = IrClass {
            access_flags: ACC_PUBLIC,
            name: "com/keptpkg/Target".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![simple_method(ACC_PUBLIC, "<init>", "()V", KeepFlags::REACHABLE)],
        };
        let mut caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Main".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
            fields: vec![IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC | 0x0010,
                name: "CLS_NAME".to_owned(),
                descriptor: "Ljava/lang/String;".to_owned(),
                constant_value: Some(crate::ConstValue::String("com.keptpkg.Target".to_owned())),
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "main".to_owned(),
                descriptor: "()Ljava/lang/String;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(1),
                        insn: IrInsn::ConstString {
                            dst: ValueId(0),
                            value: "com.keptpkg.Target".to_owned(),
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), Some(1)),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Ljava/lang/String;".to_owned())],
                ins_size: 0,
            }],
        };
        let _ = &mut caller;

        let mut prog = IrProgram {
            classes: vec![target, caller],
        };
        let rules = parse_rules_str(
            "-keep class p.Main { *; }\n\
             -keeppackagenames com.keptpkg\n\
             -repackageclasses ''\n\
             -adaptclassstrings p.Main\n",
        )
        .unwrap();
        let (_report, rename_map) = obfuscate_program(&mut prog, &rules, &ExternalHierarchy::default());
        let obf_target = rename_map.get("com/keptpkg/Target").unwrap();
        assert!(
            obf_target.starts_with("com/keptpkg/"),
            "-keeppackagenames must keep package prefix, got {obf_target}"
        );
        let expected_dot = obf_target.replace('/', ".");
        let main_cls = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        assert_eq!(
            main_cls.fields[0].constant_value,
            Some(crate::ConstValue::String(expected_dot.clone()))
        );
        match &main_cls.methods[0].blocks[0].insns[0].insn {
            IrInsn::ConstString { value, .. } => assert_eq!(value, &expected_dot),
            other => panic!("expected ConstString, got {other:?}"),
        }
    }

    #[test]
    fn rewrites_formal_type_param_bounds_starting_with_t_or_l_and_nested_outer_args() {
        let mut map = FxHashMap::default();
        map.insert("p/Bound".to_owned(), "p/a".to_owned());
        map.insert("p/Iface".to_owned(), "p/b".to_owned());
        map.insert("p/Outer".to_owned(), "p/f".to_owned());
        map.insert("p/Outer$Inner".to_owned(), "p/f$a".to_owned());

        assert_eq!(
            rewrite_generic_signature("<T:Lp/Bound;:Lp/Iface;>Ljava/lang/Object;", &map),
            "<T:Lp/a;:Lp/b;>Ljava/lang/Object;"
        );
        assert_eq!(
            rewrite_generic_signature("<L:Lp/Bound;>Ljava/lang/Object;", &map),
            "<L:Lp/a;>Ljava/lang/Object;"
        );
        assert_eq!(
            rewrite_generic_signature("<KT:Lp/Bound;>Ljava/lang/Object;", &map),
            "<KT:Lp/a;>Ljava/lang/Object;"
        );
        assert_eq!(
            rewrite_generic_signature("Lp/Outer<Lp/Bound;>.Inner<Ljava/lang/String;>;", &map),
            "Lp/f<Lp/a;>.a<Ljava/lang/String;>;"
        );
    }

    #[test]
    fn pins_and_unifies_inherited_methods_satisfying_subclass_interfaces() {
        let mk_cls = |name: &str,
                      acc: u16,
                      sup: Option<&str>,
                      ifaces: Vec<&str>,
                      methods: Vec<(&str, &str, u16)>| {
            IrClass {
                access_flags: acc,
                name: name.to_owned(),
                super_name: sup.map(str::to_owned),
                interfaces: ifaces.into_iter().map(str::to_owned).collect(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::ALLOW_OBFUSCATION,
                fields: Vec::new(),
                methods: methods
                    .into_iter()
                    .map(|(mname, desc, macc)| IrMethod {
                        access_flags: macc,
                        name: mname.to_owned(),
                        descriptor: desc.to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE | KeepFlags::ALLOW_OBFUSCATION,
                        mapped_lines: Vec::new(),
                        blocks: Vec::new(),
                        value_types: Vec::new(),
                        ins_size: 1,
                    })
                    .collect(),
            }
        };

        // Case A: Base (does NOT implement Iterator) defines hasNext/remove; Sub extends Base implements Iterator.
        let base_iter = mk_cls(
            "p/BaseIter",
            ACC_PUBLIC | 0x0400,
            Some("java/lang/Object"),
            vec![],
            vec![
                ("hasNext", "()Z", ACC_PUBLIC | 0x0010),
                ("remove", "()V", ACC_PUBLIC | 0x0010),
                ("helper", "()V", ACC_PUBLIC),
            ],
        );
        let sub_iter = mk_cls(
            "p/SubIter",
            ACC_PUBLIC,
            Some("p/BaseIter"),
            vec!["java/util/Iterator"],
            vec![("next", "()Ljava/lang/Object;", ACC_PUBLIC)],
        );

        // Case B: BaseB (does NOT implement ProgIface) defines ping(); SubB extends BaseB implements ProgIface.
        let prog_iface = mk_cls(
            "p/ProgIface",
            ACC_PUBLIC | 0x0600,
            Some("java/lang/Object"),
            vec![],
            vec![("ping", "()I", ACC_PUBLIC | 0x0400)],
        );
        let base_b = mk_cls(
            "p/BaseB",
            ACC_PUBLIC,
            Some("java/lang/Object"),
            vec![],
            vec![("ping", "()I", ACC_PUBLIC)],
        );
        let sub_b = mk_cls(
            "p/SubB",
            ACC_PUBLIC,
            Some("p/BaseB"),
            vec!["p/ProgIface"],
            vec![],
        );

        // Case C: ExtView (external superclass) defines getId(); ViewIface declares getId(); MyView extends ExtView implements ViewIface.
        let view_iface = mk_cls(
            "p/ViewIface",
            ACC_PUBLIC | 0x0600,
            Some("java/lang/Object"),
            vec![],
            vec![("getId", "()I", ACC_PUBLIC | 0x0400)],
        );
        let my_view = mk_cls(
            "p/MyView",
            ACC_PUBLIC,
            Some("ext/View"),
            vec!["p/ViewIface"],
            vec![],
        );

        let mut ext = ExternalHierarchy::default();
        ext.classes.insert(
            "java/util/Iterator".to_owned(),
            crate::ExternalClassInfo {
                access_flags: ACC_PUBLIC | 0x0600,
                virtual_methods: [
                    ("hasNext".to_owned(), "()Z".to_owned()),
                    ("next".to_owned(), "()Ljava/lang/Object;".to_owned()),
                    ("remove".to_owned(), "()V".to_owned()),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            },
        );
        ext.classes.insert(
            "ext/View".to_owned(),
            crate::ExternalClassInfo {
                access_flags: ACC_PUBLIC,
                virtual_methods: [("getId".to_owned(), "()I".to_owned())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
        );

        let mut prog = IrProgram {
            classes: vec![base_iter, sub_iter, prog_iface, base_b, sub_b, view_iface, my_view],
        };
        let rules = RuleSet::default();
        let (report, _) = obfuscate_program(&mut prog, &rules, &ext);

        let find_obf = |cls: &str, mname: &str| -> String {
            report
                .classes
                .iter()
                .find(|c| c.orig_name == cls)
                .unwrap()
                .methods
                .iter()
                .find(|m| m.orig_name == mname)
                .unwrap()
                .obf_name
                .clone()
        };
        assert_eq!(find_obf("p/BaseIter", "hasNext"), "hasNext");
        assert_eq!(find_obf("p/BaseIter", "remove"), "remove");
        assert_ne!(find_obf("p/BaseIter", "helper"), "helper");
        assert_eq!(find_obf("p/BaseB", "ping"), find_obf("p/ProgIface", "ping"));
        assert_eq!(find_obf("p/ViewIface", "getId"), "getId");
    }
}
