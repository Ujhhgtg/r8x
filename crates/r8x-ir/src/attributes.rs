//! `-keepattributes` filtering and DEX system annotation (`dalvik/annotation/*`) emission.

use crate::ir::{
    AnnotationElement, AnnotationValue, AnnotationVisibility, IrProgram, RawAnnotation, Terminator,
    class_internal_to_descriptor,
};
use r8x_proguard::RuleSet;
use r8x_symbols::KeepFlags;
use rustc_hash::{FxHashMap, FxHashSet};

const ACC_ANNOTATION: u16 = 0x2000;

struct AttrContext<'a> {
    all_program_classes: &'a FxHashSet<String>,
    surviving_classes: FxHashSet<String>,
    surviving_fields: FxHashMap<String, FxHashSet<(String, String)>>,
    surviving_methods: FxHashMap<String, FxHashSet<(String, String)>>,
}

impl<'a> AttrContext<'a> {
    fn new(program: &IrProgram, all_program_classes: &'a FxHashSet<String>) -> Self {
        let mut surviving_classes =
            FxHashSet::with_capacity_and_hasher(program.classes.len(), Default::default());
        let mut surviving_fields: FxHashMap<String, FxHashSet<(String, String)>> =
            FxHashMap::default();
        let mut surviving_methods: FxHashMap<String, FxHashSet<(String, String)>> =
            FxHashMap::default();

        for cls in &program.classes {
            surviving_classes.insert(cls.name.clone());
            if !cls.fields.is_empty() {
                let fset = cls
                    .fields
                    .iter()
                    .map(|f| (f.name.clone(), f.descriptor.clone()))
                    .collect();
                surviving_fields.insert(cls.name.clone(), fset);
            }
            if !cls.methods.is_empty() {
                let mset = cls
                    .methods
                    .iter()
                    .map(|m| (m.name.clone(), m.descriptor.clone()))
                    .collect();
                surviving_methods.insert(cls.name.clone(), mset);
            }
        }

        Self {
            all_program_classes,
            surviving_classes,
            surviving_fields,
            surviving_methods,
        }
    }

    fn is_internal_present(&self, internal: &str) -> bool {
        !self.all_program_classes.contains(internal) || self.surviving_classes.contains(internal)
    }

    fn is_type_present(&self, desc: &str) -> bool {
        let trimmed = desc.trim_start_matches('[');
        if trimmed.len() == 1
            && matches!(
                trimmed.as_bytes()[0],
                b'V' | b'Z' | b'B' | b'C' | b'S' | b'I' | b'J' | b'F' | b'D'
            )
        {
            return true;
        }
        let internal = trimmed
            .strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(trimmed);
        self.is_internal_present(internal)
    }

    fn is_field_present(&self, owner_desc: &str, name: &str, desc: &str) -> bool {
        if !self.is_type_present(owner_desc) {
            return false;
        }
        let internal = owner_desc
            .strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(owner_desc);
        if !self.all_program_classes.contains(internal) {
            return true;
        }
        self.surviving_fields
            .get(internal)
            .is_some_and(|fs| fs.contains(&(name.to_owned(), desc.to_owned())))
    }

    fn is_method_present(&self, owner_internal: &str, name: &str, desc: &str) -> bool {
        if !self.is_internal_present(owner_internal) {
            return false;
        }
        if !self.all_program_classes.contains(owner_internal) {
            return true;
        }
        self.surviving_methods
            .get(owner_internal)
            .is_some_and(|ms| ms.contains(&(name.to_owned(), desc.to_owned())))
    }

    fn prune_and_validate_annotation(&self, ann: &mut RawAnnotation) -> bool {
        if !self.is_type_present(&ann.descriptor) {
            return false;
        }
        let ann_internal = ann
            .descriptor
            .strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'));
        let is_prog_ann = ann_internal.is_some_and(|i| self.all_program_classes.contains(i));
        let mut kept_elements = Vec::with_capacity(ann.elements.len());
        for mut elem in std::mem::take(&mut ann.elements) {
            if is_prog_ann {
                let internal = ann_internal.unwrap();
                let has_accessor = self
                    .surviving_methods
                    .get(internal)
                    .is_some_and(|ms| ms.iter().any(|(mname, _)| mname == &elem.name));
                if !has_accessor {
                    // Accessor method was tree-shaken away: drop this element so ART's
                    // AnnotationFactory doesn't fail lookup and return `null`.
                    continue;
                }
            }
            if !self.prune_and_validate_value(&mut elem.value) {
                return false;
            }
            kept_elements.push(elem);
        }
        ann.elements = kept_elements;
        true
    }

    fn prune_and_validate_value(&self, val: &mut AnnotationValue) -> bool {
        match val {
            AnnotationValue::Class(desc) => self.is_type_present(desc),
            AnnotationValue::Enum {
                type_desc,
                const_name,
            } => self.is_field_present(type_desc, const_name, type_desc),
            AnnotationValue::Method {
                owner,
                name,
                descriptor,
            } => self.is_method_present(owner, name, descriptor),
            AnnotationValue::Annotation(nested) => self.prune_and_validate_annotation(nested),
            AnnotationValue::Array(items) => items
                .iter_mut()
                .all(|v| self.prune_and_validate_value(v)),
            _ => true,
        }
    }
}

/// Filter debug attributes and user annotations per `-keepattributes`, and synthesize DEX
/// `dalvik/annotation/*` system annotations for `EnclosingMethod`, `InnerClasses`, `Signature`,
/// `Throws`, and `AnnotationDefault`.
pub fn apply_keep_attributes(
    program: &mut IrProgram,
    rules: &RuleSet,
    all_program_classes: &FxHashSet<String>,
) {
    apply_keep_attributes_with_mode(program, rules, all_program_classes, false);
}

/// Filter debug attributes and user annotations per `-keepattributes` and R8 mode, stripping
/// `BUILD`-visibility (`CLASS`-retention) annotations unconditionally for DEX and restricting
/// unkept `DebugMetadata` / `Signature` / `InnerClasses` / `EnclosingMethod` / `Throws` in Full Mode.
pub fn apply_keep_attributes_with_mode(
    program: &mut IrProgram,
    rules: &RuleSet,
    all_program_classes: &FxHashSet<String>,
    full_mode: bool,
) {
    apply_keep_attributes_with_options(program, rules, all_program_classes, full_mode, false);
}

/// Filter debug attributes and user annotations per `-keepattributes`, R8 mode, and whether
/// `pc2pc` line tables must remain intact for obfuscated stack retracing.
pub fn apply_keep_attributes_with_options(
    program: &mut IrProgram,
    rules: &RuleSet,
    all_program_classes: &FxHashSet<String>,
    full_mode: bool,
    keep_pc2pc_lines: bool,
) {
    let ctx = AttrContext::new(program, all_program_classes);
    let strict_full = full_mode && !rules.dont_obfuscate;
    // In ProGuard-compat mode with `-dontshrink`, R8 enables `keepAllAttributesExceptRuntimeInvisibleAnnotations`.
    let compat_dont_shrink = !full_mode && rules.dont_shrink;

    let keep_source_file = compat_dont_shrink || rules.keeps_attribute("SourceFile");
    let keep_line_numbers =
        compat_dont_shrink || rules.keeps_attribute("LineNumberTable") || keep_pc2pc_lines;
    let keep_rt_anns = compat_dont_shrink || rules.keeps_attribute("RuntimeVisibleAnnotations");
    let keep_build_anns = rules.keeps_attribute_explicit("RuntimeInvisibleAnnotations");
    let keep_rt_param_anns =
        compat_dont_shrink || rules.keeps_attribute("RuntimeVisibleParameterAnnotations");
    let keep_build_param_anns =
        rules.keeps_attribute_explicit("RuntimeInvisibleParameterAnnotations");
    let keep_enclosing = compat_dont_shrink || rules.keeps_attribute("EnclosingMethod");
    let keep_inner = compat_dont_shrink || rules.keeps_attribute("InnerClasses");
    let keep_signature = compat_dont_shrink || rules.keeps_attribute("Signature");
    let keep_exceptions = compat_dont_shrink || rules.keeps_attribute("Exceptions");
    let keep_ann_default = compat_dont_shrink || rules.keeps_attribute("AnnotationDefault");
    let keep_method_params =
        compat_dont_shrink || rules.keep_parameter_names || rules.keeps_attribute("MethodParameters");
    let keep_permitted_subclasses =
        compat_dont_shrink || rules.keeps_attribute("PermittedSubclasses");

    for cls in &mut program.classes {
        let cls_kept = !strict_full
            || cls
                .keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME);
        let is_ann_cls = (cls.access_flags & 0x2000) != 0;

        if !keep_source_file {
            cls.source_file = None;
        }

        // Filter `Ldalvik/annotation/PermittedSubclasses;` before `filter_annotations` so individual
        // pruned subclasses are dropped from the array instead of invalidating the whole attribute.
        cls.annotations.retain_mut(|ann| {
            if ann.descriptor != "Ldalvik/annotation/PermittedSubclasses;" {
                return true;
            }
            if !(keep_permitted_subclasses && cls_kept) {
                return false;
            }
            for elem in &mut ann.elements {
                if let AnnotationValue::Array(items) = &mut elem.value {
                    items.retain_mut(|v| ctx.prune_and_validate_value(v));
                    return !items.is_empty();
                }
            }
            false
        });

        filter_annotations(
            &mut cls.annotations,
            keep_rt_anns,
            keep_build_anns,
            is_ann_cls,
            &ctx,
        );
        if !cls_kept {
            cls.annotations
                .retain(|a| a.descriptor != "Lkotlin/coroutines/jvm/internal/DebugMetadata;");
        }

        for f in &mut cls.fields {
            filter_annotations(&mut f.annotations, keep_rt_anns, keep_build_anns, false, &ctx);
            let f_kept = !strict_full
                || f.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME);
            if keep_signature && f_kept {
                if let Some(sig) = &f.signature {
                    let sanitized = sanitize_generic_signature(sig, &ctx);
                    if sanitized != f.descriptor {
                        f.annotations.push(signature_annotation(&sanitized));
                    }
                }
            } else {
                f.signature = None;
            }
        }

        for m in &mut cls.methods {
            if !keep_line_numbers {
                strip_method_line_numbers(m);
            }
            filter_annotations(&mut m.annotations, keep_rt_anns, keep_build_anns, false, &ctx);

            for param_slot in &mut m.parameter_annotations {
                filter_annotations(
                    param_slot,
                    keep_rt_param_anns,
                    keep_build_param_anns,
                    false,
                    &ctx,
                );
            }
            if m.parameter_annotations.iter().all(|v| v.is_empty()) {
                m.parameter_annotations.clear();
            }

            let m_kept = !strict_full
                || m.keep_flags
                    .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME);
            if !(keep_method_params && m_kept) {
                m.annotations
                    .retain(|a| a.descriptor != "Ldalvik/annotation/MethodParameters;");
            }
            if keep_signature && m_kept {
                if let Some(sig) = &m.signature {
                    let sanitized = sanitize_generic_signature(sig, &ctx);
                    if sanitized != m.descriptor {
                        m.annotations.push(signature_annotation(&sanitized));
                    }
                }
            } else {
                m.signature = None;
            }

            if keep_exceptions && m_kept {
                let kept_exceptions: Vec<AnnotationValue> = m
                    .exceptions
                    .iter()
                    .filter(|ex| ctx.is_internal_present(ex))
                    .map(|ex| AnnotationValue::Class(class_internal_to_descriptor(ex)))
                    .collect();
                if !kept_exceptions.is_empty() {
                    m.annotations.push(system_annotation(
                        "Ldalvik/annotation/Throws;",
                        vec![AnnotationElement {
                            name: "value".to_owned(),
                            value: AnnotationValue::Array(kept_exceptions),
                        }],
                    ));
                }
            } else {
                m.exceptions.clear();
            }

            if !keep_ann_default {
                m.annotation_default = None;
            }
        }

        if keep_ann_default && (cls.access_flags & ACC_ANNOTATION) != 0 {
            let mut default_elems = Vec::new();
            for m in &cls.methods {
                if let Some(val) = &m.annotation_default {
                    let mut cloned = val.clone();
                    if ctx.prune_and_validate_value(&mut cloned) {
                        default_elems.push(AnnotationElement {
                            name: m.name.clone(),
                            value: cloned,
                        });
                    }
                }
            }
            if !default_elems.is_empty() {
                cls.annotations.push(system_annotation(
                    "Ldalvik/annotation/AnnotationDefault;",
                    vec![AnnotationElement {
                        name: "value".to_owned(),
                        value: AnnotationValue::Annotation(RawAnnotation {
                            descriptor: class_internal_to_descriptor(&cls.name),
                            visibility: AnnotationVisibility::System,
                            elements: default_elems,
                        }),
                    }],
                ));
            }
        }

        let mut has_enclosing_annotation = false;
        if cls_kept
            && keep_enclosing
            && let Some(em) = &cls.enclosing_method
            && ctx.is_internal_present(&em.class_name)
        {
            let use_method = match (&em.method_name, &em.method_descriptor) {
                (Some(mn), Some(md)) => ctx.is_method_present(&em.class_name, mn, md),
                _ => false,
            };
            if use_method {
                cls.annotations.push(system_annotation(
                    "Ldalvik/annotation/EnclosingMethod;",
                    vec![AnnotationElement {
                        name: "value".to_owned(),
                        value: AnnotationValue::Method {
                            owner: em.class_name.clone(),
                            name: em.method_name.clone().unwrap_or_default(),
                            descriptor: em.method_descriptor.clone().unwrap_or_default(),
                        },
                    }],
                ));
            } else {
                cls.annotations.push(system_annotation(
                    "Ldalvik/annotation/EnclosingClass;",
                    vec![AnnotationElement {
                        name: "value".to_owned(),
                        value: AnnotationValue::Class(class_internal_to_descriptor(&em.class_name)),
                    }],
                ));
            }
            has_enclosing_annotation = true;
        } else if !cls_kept || !keep_enclosing {
            cls.enclosing_method = None;
        }

        if cls_kept && keep_inner {
            if let Some(self_entry) = cls
                .inner_classes
                .iter()
                .find(|entry| entry.inner_class == cls.name)
            {
                let emit_enclosing_cls = !has_enclosing_annotation
                    && self_entry
                        .outer_class
                        .as_deref()
                        .is_some_and(|outer| ctx.is_internal_present(outer));
                if has_enclosing_annotation || emit_enclosing_cls {
                    cls.annotations.push(system_annotation(
                        "Ldalvik/annotation/InnerClass;",
                        vec![
                            AnnotationElement {
                                name: "accessFlags".to_owned(),
                                value: AnnotationValue::Int(
                                    (self_entry.access_flags & 0xFFFF) as i32,
                                ),
                            },
                            AnnotationElement {
                                name: "name".to_owned(),
                                value: self_entry
                                    .inner_name
                                    .as_deref()
                                    .map(|s| AnnotationValue::String(s.to_owned()))
                                    .unwrap_or(AnnotationValue::Null),
                            },
                        ],
                    ));
                    if emit_enclosing_cls
                        && let Some(outer) = &self_entry.outer_class
                    {
                        cls.annotations.push(system_annotation(
                            "Ldalvik/annotation/EnclosingClass;",
                            vec![AnnotationElement {
                                name: "value".to_owned(),
                                value: AnnotationValue::Class(class_internal_to_descriptor(outer)),
                            }],
                        ));
                    }
                }
            }

            let mut member_classes: Vec<String> = cls
                .inner_classes
                .iter()
                .filter(|entry| {
                    entry.outer_class.as_deref() == Some(cls.name.as_str())
                        && entry.inner_class != cls.name
                        && ctx.surviving_classes.contains(&entry.inner_class)
                })
                .map(|entry| entry.inner_class.clone())
                .collect();
            member_classes.sort();
            member_classes.dedup();
            if !member_classes.is_empty() {
                let values = member_classes
                    .into_iter()
                    .map(|ic| AnnotationValue::Class(class_internal_to_descriptor(&ic)))
                    .collect();
                cls.annotations.push(system_annotation(
                    "Ldalvik/annotation/MemberClasses;",
                    vec![AnnotationElement {
                        name: "value".to_owned(),
                        value: AnnotationValue::Array(values),
                    }],
                ));
            }
        } else {
            cls.inner_classes.clear();
        }

        if cls_kept && keep_signature {
            if let Some(sig) = &cls.signature {
                let sanitized = sanitize_generic_signature(sig, &ctx);
                cls.annotations.push(signature_annotation(&sanitized));
            }
        } else {
            cls.signature = None;
        }
    }
}

fn filter_annotations(
    anns: &mut Vec<RawAnnotation>,
    keep_runtime: bool,
    keep_build: bool,
    is_annotation_class: bool,
    ctx: &AttrContext<'_>,
) {
    anns.retain_mut(|ann| {
        let vis_kept = match ann.visibility {
            AnnotationVisibility::Runtime => {
                keep_runtime
                    || (is_annotation_class
                        && ann.descriptor == "Ljava/lang/annotation/Retention;")
            }
            AnnotationVisibility::Build => {
                keep_build && ann.descriptor != "Lkotlin/jvm/internal/SourceDebugExtension;"
            }
            AnnotationVisibility::System => true,
        };
        vis_kept && ctx.prune_and_validate_annotation(ann)
    });
}

fn strip_method_line_numbers(m: &mut crate::ir::IrMethod) {
    for blk in &mut m.blocks {
        for stmt in &mut blk.insns {
            stmt.line = None;
        }
        match &mut blk.terminator {
            Terminator::Return(_, line)
            | Terminator::Throw(_, line)
            | Terminator::IfZero { line, .. }
            | Terminator::IfCmp { line, .. }
            | Terminator::Switch { line, .. } => {
                *line = None;
            }
            Terminator::Goto(_) => {}
        }
    }
}

fn system_annotation(descriptor: &str, elements: Vec<AnnotationElement>) -> RawAnnotation {
    RawAnnotation {
        descriptor: descriptor.to_owned(),
        visibility: AnnotationVisibility::System,
        elements,
    }
}

/// Sanitize pruned program class references out of a JVM generic `Signature` (mirroring R8's
/// `GenericSignatureTypeRewriter`):
/// - Drops pruned interface bounds (`:LPruned;`) on formal type parameters.
/// - Replaces pruned class bounds or type references with `Ljava/lang/Object;`.
fn sanitize_generic_signature(sig: &str, ctx: &AttrContext<'_>) -> String {
    fn parse_one_type(sig: &str, i: &mut usize, ctx: &AttrContext<'_>) -> (String, bool) {
        let bytes = sig.as_bytes();
        if *i >= bytes.len() {
            return (String::new(), true);
        }
        match bytes[*i] {
            b'[' => {
                *i += 1;
                let (inner, ok) = parse_one_type(sig, i, ctx);
                (format!("[{inner}"), ok)
            }
            b'T' => {
                let start = *i;
                while *i < bytes.len() && bytes[*i] != b';' {
                    *i += 1;
                }
                if *i < bytes.len() {
                    *i += 1;
                }
                (sig[start..*i].to_owned(), true)
            }
            b'L' => {
                *i += 1;
                let mut cur = String::new();
                while *i < bytes.len() && !matches!(bytes[*i], b';' | b'<' | b'.') {
                    cur.push(bytes[*i] as char);
                    *i += 1;
                }
                let mut buf = format!("L{cur}");
                let mut valid = ctx.is_internal_present(&cur);
                loop {
                    if *i < bytes.len() && bytes[*i] == b'<' {
                        buf.push('<');
                        *i += 1;
                        while *i < bytes.len() && bytes[*i] != b'>' {
                            match bytes[*i] {
                                b'*' => {
                                    buf.push('*');
                                    *i += 1;
                                }
                                b'+' | b'-' => {
                                    buf.push(bytes[*i] as char);
                                    *i += 1;
                                    let (arg, arg_ok) = parse_one_type(sig, i, ctx);
                                    if arg_ok {
                                        buf.push_str(&arg);
                                    } else {
                                        buf.push_str("Ljava/lang/Object;");
                                    }
                                }
                                _ => {
                                    let (arg, arg_ok) = parse_one_type(sig, i, ctx);
                                    if arg_ok {
                                        buf.push_str(&arg);
                                    } else {
                                        buf.push_str("Ljava/lang/Object;");
                                    }
                                }
                            }
                        }
                        if *i < bytes.len() && bytes[*i] == b'>' {
                            buf.push('>');
                            *i += 1;
                        }
                    }
                    if *i < bytes.len() && bytes[*i] == b'.' {
                        *i += 1;
                        let mut seg = String::new();
                        while *i < bytes.len() && !matches!(bytes[*i], b';' | b'<' | b'.') {
                            seg.push(bytes[*i] as char);
                            *i += 1;
                        }
                        cur = format!("{cur}${seg}");
                        valid = ctx.is_internal_present(&cur);
                        buf.push('.');
                        buf.push_str(&seg);
                    } else {
                        break;
                    }
                }
                if *i < bytes.len() && bytes[*i] == b';' {
                    buf.push(';');
                    *i += 1;
                }
                if valid {
                    (buf, true)
                } else {
                    ("Ljava/lang/Object;".to_owned(), false)
                }
            }
            ch => {
                *i += 1;
                ((ch as char).to_string(), true)
            }
        }
    }

    let bytes = sig.as_bytes();
    let mut out = String::with_capacity(sig.len());
    let mut i = 0usize;

    if bytes.first() == Some(&b'<') {
        out.push('<');
        i += 1;
        while i < bytes.len() && bytes[i] != b'>' {
            let id_start = i;
            while i < bytes.len() && bytes[i] != b':' && bytes[i] != b'>' {
                i += 1;
            }
            out.push_str(&sig[id_start..i]);
            let mut class_bound: Option<String> = None;
            let mut iface_bounds: Vec<String> = Vec::new();
            let mut bound_idx = 0usize;
            while i < bytes.len() && bytes[i] == b':' {
                i += 1;
                if i < bytes.len() && !matches!(bytes[i], b':' | b'>') {
                    let (ty, ok) = parse_one_type(sig, &mut i, ctx);
                    if bound_idx == 0 {
                        if ok {
                            class_bound = Some(ty);
                        }
                    } else if ok {
                        iface_bounds.push(ty);
                    }
                }
                bound_idx += 1;
            }
            out.push(':');
            if let Some(cb) = class_bound {
                out.push_str(&cb);
            } else if iface_bounds.is_empty() {
                out.push_str("Ljava/lang/Object;");
            }
            for ib in iface_bounds {
                out.push(':');
                out.push_str(&ib);
            }
        }
        if i < bytes.len() && bytes[i] == b'>' {
            out.push('>');
            i += 1;
        }
    }

    while i < bytes.len() {
        let (ty, _) = parse_one_type(sig, &mut i, ctx);
        out.push_str(&ty);
    }
    out
}

fn signature_annotation(sig: &str) -> RawAnnotation {
    let pieces = split_dalvik_signature(sig)
        .into_iter()
        .map(AnnotationValue::String)
        .collect();
    system_annotation(
        "Ldalvik/annotation/Signature;",
        vec![AnnotationElement {
            name: "value".to_owned(),
            value: AnnotationValue::Array(pieces),
        }],
    )
}

/// Split a generic JVM signature into Dalvik signature pieces whose concatenation equals `sig`.
pub fn split_dalvik_signature(sig: &str) -> Vec<String> {
    if sig.is_empty() {
        return Vec::new();
    }
    let mut pieces = Vec::new();
    let mut cur = String::new();
    for ch in sig.chars() {
        cur.push(ch);
        if matches!(ch, ';' | '<' | '(' | ')') {
            pieces.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        pieces.push(cur);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, EnclosingMethod, InnerClassInfo, IrClass, IrMethod, Stmt,
        Terminator,
    };
    use r8x_proguard::parse_rules_str;

    fn make_class(name: &str) -> IrClass {
        IrClass {
            access_flags: 0x0001,
            name: name.to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some("Foo.java".to_owned()),
            signature: Some("Ljava/util/List<Ljava/lang/String;>;".to_owned()),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: vec![RawAnnotation {
                descriptor: "Ltest/RtAnn;".to_owned(),
                visibility: AnnotationVisibility::Runtime,
                elements: Vec::new(),
            }],
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: 0x0001,
                name: "run".to_owned(),
                descriptor: "()V".to_owned(),
                exceptions: vec!["java/io/IOException".to_owned()],
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(42),
                        insn: crate::ir::IrInsn::ConstInt {
                            dst: crate::ir::ValueId(0),
                            value: 0,
                        },
                    }],
                    terminator: Terminator::Return(None, Some(42)),
                    catch_handlers: Vec::new(),
                }],
                value_types: Vec::new(),
                ins_size: 1,
            }],
        }
    }

    #[test]
    fn empty_keep_attributes_strips_source_lines_user_anns_and_system_attrs() {
        let mut cls = make_class("test/Foo");
        cls.inner_classes.push(InnerClassInfo {
            inner_class: "test/Foo".to_owned(),
            outer_class: Some("test/Outer".to_owned()),
            inner_name: Some("Foo".to_owned()),
            access_flags: 0x0009,
        });
        let mut prog = IrProgram { classes: vec![cls] };
        let all_prog: FxHashSet<String> = ["test/Foo", "test/RtAnn"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rules = parse_rules_str("-keep class test.Foo").unwrap();

        apply_keep_attributes(&mut prog, &rules, &all_prog);
        let out = &prog.classes[0];
        assert!(out.source_file.is_none());
        assert!(out.annotations.is_empty());
        assert!(out.methods[0].blocks[0].insns[0].line.is_none());
        assert!(matches!(
            out.methods[0].blocks[0].terminator,
            Terminator::Return(None, None)
        ));
    }

    #[test]
    fn emits_inner_classes_enclosing_fallback_signature_throws_and_ann_default() {
        let mut outer = make_class("test/Outer");
        outer.inner_classes = vec![
            InnerClassInfo {
                inner_class: "test/Outer$Live".to_owned(),
                outer_class: Some("test/Outer".to_owned()),
                inner_name: Some("Live".to_owned()),
                access_flags: 0x0009,
            },
            InnerClassInfo {
                inner_class: "test/Outer$Dead".to_owned(),
                outer_class: Some("test/Outer".to_owned()),
                inner_name: Some("Dead".to_owned()),
                access_flags: 0x0009,
            },
        ];

        let mut inner = make_class("test/Outer$Live");
        inner.enclosing_method = Some(EnclosingMethod {
            class_name: "test/Outer".to_owned(),
            method_name: Some("shrunkMethod".to_owned()),
            method_descriptor: Some("()V".to_owned()),
        });
        inner.inner_classes = vec![InnerClassInfo {
            inner_class: "test/Outer$Live".to_owned(),
            outer_class: Some("test/Outer".to_owned()),
            inner_name: Some("Live".to_owned()),
            access_flags: 0x0009,
        }];

        let mut rt_ann = make_class("test/RtAnn");
        rt_ann.access_flags = ACC_ANNOTATION | 0x0001;
        rt_ann.signature = None;
        rt_ann.methods[0].name = "tag".to_owned();
        rt_ann.methods[0].annotation_default = Some(AnnotationValue::String("ok".to_owned()));

        let mut prog = IrProgram {
            classes: vec![outer, inner, rt_ann],
        };
        let all_prog: FxHashSet<String> = [
            "test/Outer",
            "test/Outer$Live",
            "test/Outer$Dead",
            "test/RtAnn",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let rules = parse_rules_str(
            "-keepattributes InnerClasses,EnclosingMethod,Signature,Exceptions,*Annotation*",
        )
        .unwrap();

        apply_keep_attributes(&mut prog, &rules, &all_prog);

        // Outer has MemberClasses only for Live (Dead is pruned).
        let member_ann = prog.classes[0]
            .annotations
            .iter()
            .find(|a| a.descriptor == "Ldalvik/annotation/MemberClasses;")
            .unwrap();
        assert_eq!(
            member_ann.elements[0].value,
            AnnotationValue::Array(vec![AnnotationValue::Class(
                "Ltest/Outer$Live;".to_owned()
            )])
        );

        // Inner shrunk enclosing method falls back cleanly to ONE EnclosingClass + InnerClass + Signature.
        let inner_out = &prog.classes[1];
        assert_eq!(
            inner_out
                .annotations
                .iter()
                .filter(|a| a.descriptor == "Ldalvik/annotation/EnclosingClass;")
                .count(),
            1
        );
        assert!(
            inner_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/InnerClass;")
        );
        let sig_ann = inner_out
            .annotations
            .iter()
            .find(|a| a.descriptor == "Ldalvik/annotation/Signature;")
            .unwrap();
        if let AnnotationValue::Array(items) = &sig_ann.elements[0].value {
            let joined: String = items
                .iter()
                .filter_map(|v| match v {
                    AnnotationValue::String(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(joined, "Ljava/util/List<Ljava/lang/String;>;");
        } else {
            panic!("expected Signature array");
        }
        assert!(
            inner_out.methods[0]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/Throws;")
        );

        // AnnotationDefault emitted on @interface RtAnn.
        assert!(
            prog.classes[2]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/AnnotationDefault;")
        );
    }

    #[test]
    fn full_mode_strips_build_debug_and_unkept_system_attrs() {
        let mut unkept = make_class("test/Unkept");
        unkept.keep_flags = KeepFlags::REACHABLE;
        unkept.enclosing_method = Some(EnclosingMethod {
            class_name: "test/Kept".to_owned(),
            method_name: None,
            method_descriptor: None,
        });
        unkept.inner_classes.push(InnerClassInfo {
            inner_class: "test/Unkept".to_owned(),
            outer_class: Some("test/Kept".to_owned()),
            inner_name: Some("Unkept".to_owned()),
            access_flags: 0x0009,
        });
        unkept.annotations.push(RawAnnotation {
            descriptor: "Lkotlin/jvm/internal/SourceDebugExtension;".to_owned(),
            visibility: AnnotationVisibility::Build,
            elements: vec![AnnotationElement {
                name: "value".to_owned(),
                value: AnnotationValue::Array(vec![AnnotationValue::String("SMAP\n".to_owned())]),
            }],
        });
        unkept.annotations.push(RawAnnotation {
            descriptor: "Lkotlin/coroutines/jvm/internal/DebugMetadata;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        unkept.methods[0].signature = Some("()Ljava/util/List<Ljava/lang/String;>;".to_owned());
        unkept.methods[0].annotations.push(RawAnnotation {
            descriptor: "Lorg/jetbrains/annotations/NotNull;".to_owned(),
            visibility: AnnotationVisibility::Build,
            elements: Vec::new(),
        });

        let mut kept = make_class("test/Kept");
        kept.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;
        kept.inner_classes.push(InnerClassInfo {
            inner_class: "test/Kept".to_owned(),
            outer_class: Some("test/Outer".to_owned()),
            inner_name: Some("Kept".to_owned()),
            access_flags: 0x0009,
        });
        kept.annotations.push(RawAnnotation {
            descriptor: "Lkotlin/jvm/internal/SourceDebugExtension;".to_owned(),
            visibility: AnnotationVisibility::Build,
            elements: Vec::new(),
        });
        kept.annotations.push(RawAnnotation {
            descriptor: "Lkotlin/coroutines/jvm/internal/DebugMetadata;".to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        });
        let unkept_on_kept = {
            let mut m = kept.methods[0].clone();
            m.name = "helper".to_owned();
            m.signature = Some("()Ljava/util/List<Ljava/lang/String;>;".to_owned());
            m.keep_flags = KeepFlags::REACHABLE;
            m
        };
        kept.methods[0].keep_flags |= KeepFlags::KEPT_ROOT;
        kept.methods[0].signature = Some("()Ljava/util/List<Ljava/lang/String;>;".to_owned());
        kept.methods.push(unkept_on_kept);

        let mut rt_ann = make_class("test/RtAnn");
        rt_ann.access_flags = ACC_ANNOTATION | 0x0001;
        rt_ann.keep_flags = KeepFlags::REACHABLE;
        rt_ann.signature = None;

        let mut outer = make_class("test/Outer");
        outer.keep_flags = KeepFlags::REACHABLE;
        let mut prog = IrProgram {
            classes: vec![unkept, kept, rt_ann, outer],
        };
        let all_prog: FxHashSet<String> = ["test/Unkept", "test/Kept", "test/RtAnn", "test/Outer"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rules = parse_rules_str(
            "-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod,Exceptions",
        )
        .unwrap();

        apply_keep_attributes_with_mode(&mut prog, &rules, &all_prog, true);

        let u_out = &prog.classes[0];
        assert!(
            u_out
                .annotations
                .iter()
                .all(|a| a.visibility != AnnotationVisibility::Build)
        );
        assert!(
            !u_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/coroutines/jvm/internal/DebugMetadata;")
        );
        assert!(
            !u_out
                .annotations
                .iter()
                .any(|a| matches!(
                    a.descriptor.as_str(),
                    "Ldalvik/annotation/Signature;"
                        | "Ldalvik/annotation/InnerClass;"
                        | "Ldalvik/annotation/EnclosingClass;"
                        | "Ldalvik/annotation/EnclosingMethod;"
                ))
        );
        assert!(
            u_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ltest/RtAnn;"),
            "live runtime annotation must remain on unkept class"
        );
        assert!(u_out.methods[0].annotations.is_empty());
        assert!(u_out.methods[0].exceptions.is_empty());

        let k_out = &prog.classes[1];
        assert!(
            !k_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/jvm/internal/SourceDebugExtension;"),
            "BUILD annotation must be stripped even on kept root"
        );
        assert!(
            k_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/coroutines/jvm/internal/DebugMetadata;")
        );
        assert!(
            k_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/Signature;")
        );
        assert!(
            k_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/InnerClass;")
        );
        assert!(
            k_out.methods[0]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/Signature;")
        );
        assert!(
            k_out.methods[0]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/Throws;")
        );
        assert!(
            !k_out.methods[1]
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/Signature;"
                    || a.descriptor == "Ldalvik/annotation/Throws;"),
            "unkept member on KEPT_ROOT class must drop Signature and Throws in strict Full Mode"
        );
    }

    #[test]
    fn member_classes_excludes_deleted_nested_classes() {
        let mut outer = make_class("test/Outer");
        outer.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;
        outer.inner_classes.push(InnerClassInfo {
            inner_class: "test/Outer$LiveInner".to_owned(),
            outer_class: Some("test/Outer".to_owned()),
            inner_name: Some("LiveInner".to_owned()),
            access_flags: 0x0009,
        });
        outer.inner_classes.push(InnerClassInfo {
            inner_class: "test/Outer$DeletedInner".to_owned(),
            outer_class: Some("test/Outer".to_owned()),
            inner_name: Some("DeletedInner".to_owned()),
            access_flags: 0x0009,
        });
        let live_inner = make_class("test/Outer$LiveInner");
        let mut prog = IrProgram {
            classes: vec![outer, live_inner],
        };
        let all_prog: FxHashSet<String> = [
            "test/Outer",
            "test/Outer$LiveInner",
            "test/Outer$DeletedInner",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let rules = parse_rules_str("-keepattributes InnerClasses,EnclosingMethod").unwrap();
        apply_keep_attributes_with_mode(&mut prog, &rules, &all_prog, true);

        let mc = prog.classes[0]
            .annotations
            .iter()
            .find(|a| a.descriptor == "Ldalvik/annotation/MemberClasses;")
            .expect("MemberClasses should be emitted for LiveInner");
        let AnnotationValue::Array(items) = &mc.elements[0].value else {
            panic!("expected Array");
        };
        assert_eq!(
            items,
            &vec![AnnotationValue::Class("Ltest/Outer$LiveInner;".to_owned())]
        );
    }

    #[test]
    fn omits_orphan_inner_class_when_outer_pruned_and_sanitizes_pruned_sig_bounds() {
        let mut inner = make_class("p/Outer$Inner");
        inner.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;
        inner.signature = Some("<T:Lp/Bound;:Lp/PrunedIface;>Ljava/lang/Object;".to_owned());
        inner.inner_classes.push(InnerClassInfo {
            inner_class: "p/Outer$Inner".to_owned(),
            outer_class: Some("p/Outer".to_owned()),
            inner_name: Some("Inner".to_owned()),
            access_flags: 0x0009,
        });
        let bound = make_class("p/Bound");
        let mut prog = IrProgram {
            classes: vec![inner, bound],
        };
        let all_prog: FxHashSet<String> = ["p/Outer", "p/Outer$Inner", "p/Bound", "p/PrunedIface"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let rules = parse_rules_str("-keepattributes Signature,InnerClasses,EnclosingMethod").unwrap();
        apply_keep_attributes_with_mode(&mut prog, &rules, &all_prog, true);

        let ic_cls = &prog.classes[0];
        assert!(
            !ic_cls
                .annotations
                .iter()
                .any(|a| a.descriptor == "Ldalvik/annotation/InnerClass;"),
            "InnerClass must not be emitted without EnclosingClass/EnclosingMethod"
        );
        let sig_ann = ic_cls
            .annotations
            .iter()
            .find(|a| a.descriptor == "Ldalvik/annotation/Signature;")
            .expect("Signature should be kept");
        let AnnotationValue::Array(pieces) = &sig_ann.elements[0].value else {
            panic!("expected Array");
        };
        let joined: String = pieces
            .iter()
            .map(|v| match v {
                AnnotationValue::String(s) => s.as_str(),
                _ => "",
            })
            .collect();
        assert_eq!(joined, "<T:Lp/Bound;>Ljava/lang/Object;");
    }
}
