//! Exact stateless lambda deduplication and same-SAM switch-group merging (`$r8x$LambdaGroup$`).

use super::{
    ACC_ABSTRACT, ACC_ANNOTATION, ACC_FINAL, ACC_INTERFACE, ACC_PRIVATE, ACC_PUBLIC, ACC_STATIC,
    ACC_SYNTHETIC, alloc_ir_val, descriptor_to_internal_opt, insn_def_mut_helper, package_of,
    visit_insn_uses_mut, visit_term_uses_mut,
};
use crate::ir::{
    BasicBlock, BlockId, DexInvokeKind, IrClass, IrField, IrInsn, IrMethod, IrProgram, IrType,
    PrimKind, RegKind, Stmt, Terminator, ValueId, parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;

const MAX_GROUP_SIZE: usize = 64;
const MAX_GROUP_SAM_INSNS: usize = 600;
const MAX_GROUP_SAM_CATCHES: usize = 6;

#[derive(Clone, Hash, PartialEq, Eq)]
struct DedupKey {
    pkg: String,
    interfaces: Vec<String>,
    sam_name: String,
    sam_desc: String,
    sam_canon: Vec<String>,
    bridges_canon: Vec<Vec<String>>,
}

fn canonicalize_desc_self(desc: &str, self_name: &str, self_desc: &str) -> String {
    if desc == self_desc {
        "L$SELF;".to_owned()
    } else if let Some(rest) = desc.strip_prefix('[') {
        if rest.trim_start_matches('[') == self_desc {
            let dims = desc.len() - rest.trim_start_matches('[').len();
            format!("{}L$SELF;", "[".repeat(dims))
        } else {
            desc.to_owned()
        }
    } else {
        let _ = self_name;
        desc.to_owned()
    }
}

fn canonicalize_type_self(ty: &IrType, self_name: &str, self_desc: &str) -> String {
    match ty {
        IrType::Ref(d) => format!("Ref({})", canonicalize_desc_self(d, self_name, self_desc)),
        other => format!("{other:?}"),
    }
}

fn canonicalize_insn_self(
    insn: &IrInsn,
    self_name: &str,
    self_desc: &str,
    field_remap: Option<&FxHashMap<(&str, &str), (String, String, String)>>,
) -> String {
    match insn {
        IrInsn::Param {
            dst,
            slot_offset,
            ty,
        } => {
            let t = canonicalize_type_self(ty, self_name, self_desc);
            format!("PARAM({dst:?},{slot_offset},{t})")
        }
        IrInsn::MoveException { dst, ty } => {
            let t = canonicalize_type_self(ty, self_name, self_desc);
            format!("MVEX({dst:?},{t})")
        }
        IrInsn::GetField {
            dst,
            object,
            owner,
            name,
            descriptor,
            kind,
        } => {
            if owner == self_name
                && let Some(fm) = field_remap
                && let Some((cname, cdesc, odesc)) = fm.get(&(name.as_str(), descriptor.as_str()))
            {
                return format!("GF({dst:?},{object:?},{cname},{cdesc},{odesc},{kind:?})");
            }
            let o = if owner == self_name { "$SELF" } else { owner.as_str() };
            let d = canonicalize_desc_self(descriptor, self_name, self_desc);
            format!("GF({dst:?},{object:?},{o},{name},{d},{kind:?})")
        }
        IrInsn::PutField {
            src,
            object,
            owner,
            name,
            descriptor,
            kind,
        } => {
            if owner == self_name
                && let Some(fm) = field_remap
                && let Some((cname, cdesc, odesc)) = fm.get(&(name.as_str(), descriptor.as_str()))
            {
                return format!("PF({src:?},{object:?},{cname},{cdesc},{odesc},{kind:?})");
            }
            let o = if owner == self_name { "$SELF" } else { owner.as_str() };
            let d = canonicalize_desc_self(descriptor, self_name, self_desc);
            format!("PF({src:?},{object:?},{o},{name},{d},{kind:?})")
        }
        IrInsn::GetStatic {
            dst,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let o = if owner == self_name { "$SELF" } else { owner.as_str() };
            let d = canonicalize_desc_self(descriptor, self_name, self_desc);
            format!("GS({dst:?},{o},{name},{d},{kind:?})")
        }
        IrInsn::PutStatic {
            src,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let o = if owner == self_name { "$SELF" } else { owner.as_str() };
            let d = canonicalize_desc_self(descriptor, self_name, self_desc);
            format!("PS({src:?},{o},{name},{d},{kind:?})")
        }
        IrInsn::Invoke {
            dst,
            kind,
            owner,
            name,
            descriptor,
            args,
        } => {
            let o = if owner == self_name { "$SELF" } else { owner.as_str() };
            let d = descriptor.replace(self_desc, "L$SELF;");
            format!("INV({dst:?},{kind:?},{o},{name},{d},{args:?})")
        }
        IrInsn::NewInstance { dst, class_desc } => {
            let d = canonicalize_desc_self(class_desc, self_name, self_desc);
            format!("NEW({dst:?},{d})")
        }
        IrInsn::NewArray {
            dst,
            len,
            array_desc,
        } => {
            let d = canonicalize_desc_self(array_desc, self_name, self_desc);
            format!("NEWA({dst:?},{len:?},{d})")
        }
        IrInsn::CheckCast {
            dst,
            value,
            type_desc,
        } => {
            let d = canonicalize_desc_self(type_desc, self_name, self_desc);
            format!("CAST({dst:?},{value:?},{d})")
        }
        IrInsn::InstanceOf {
            dst,
            value,
            type_desc,
        } => {
            let d = canonicalize_desc_self(type_desc, self_name, self_desc);
            format!("IOF({dst:?},{value:?},{d})")
        }
        IrInsn::ConstClass { dst, descriptor } => {
            let d = canonicalize_desc_self(descriptor, self_name, self_desc);
            format!("CC({dst:?},{d})")
        }
        // For ConstString / primitives / Copy / Unary / Binary / etc., never mangle string literals.
        other => format!("{other:?}"),
    }
}

fn canonicalize_method_body(
    m: &IrMethod,
    self_name: &str,
    field_remap: Option<&FxHashMap<(&str, &str), (String, String, String)>>,
) -> Vec<String> {
    let self_desc = format!("L{self_name};");
    let mut out = Vec::new();
    out.push(format!("M:{}:{}:{:x}", m.name, m.descriptor, m.access_flags));
    out.push(format!("ANN:{:?}:{:?}", m.annotations, m.parameter_annotations));
    for ty in &m.value_types {
        match ty {
            IrType::Ref(d) => out.push(format!("T:{}", canonicalize_desc_self(d, self_name, &self_desc))),
            other => out.push(format!("T:{other:?}")),
        }
    }
    for blk in &m.blocks {
        out.push(format!("B:{}:CH:{:?}", blk.id.0, blk.catch_handlers));
        for stmt in &blk.insns {
            out.push(canonicalize_insn_self(&stmt.insn, self_name, &self_desc, field_remap));
        }
        out.push(format!("TERM:{:?}", blk.terminator));
    }
    out
}

/// Deduplicate identical stateless synthetic lambdas and merge both stateless and stateful lambdas
/// sharing an interface method signature into switch-dispatched groups.
pub fn dedup_and_merge_stateless_lambdas(program: &mut IrProgram) {
    dedup_identical_stateless_lambdas(program);
    merge_same_sam_stateless_lambdas(program);
    merge_stateful_lambdas(program);
}

fn is_d8_or_r8x_stateless_lambda(cls: &IrClass) -> bool {
    (cls.name.contains("$$ExternalSyntheticLambda") || cls.name.contains("$$r8x$Lambda$"))
        && (cls.access_flags & ACC_SYNTHETIC) != 0
        && !cls.keep_flags.contains(KeepFlags::PIN_NAME)
        && !cls.keep_flags.contains(KeepFlags::KEPT_ROOT)
        && cls.fields.len() == 1
        && cls.fields[0].name == "INSTANCE"
        && (cls.fields[0].access_flags & ACC_STATIC) != 0
        && cls.interfaces.iter().any(|_| true)
        && find_sam_method(cls).is_some()
}

fn is_general_kotlin_stateless_singleton_shape(cls: &IrClass) -> bool {
    let self_desc = format!("L{};", cls.name);
    if (cls.access_flags & (ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION | 0x4000)) != 0
        || cls
            .keep_flags
            .intersects(KeepFlags::PIN_NAME | KeepFlags::KEPT_ROOT)
        || cls.super_name.as_deref() != Some("java/lang/Object")
        || cls.interfaces.len() != 1
        || cls.interfaces[0] == "java/io/Serializable"
        || !cls.annotations.is_empty()
        || cls.fields.len() != 1
    {
        return false;
    }
    let f = &cls.fields[0];
    if (f.access_flags & ACC_STATIC) == 0
        || f.name != "INSTANCE"
        || f.descriptor != self_desc
        || !f.annotations.is_empty()
        || f.keep_flags
            .intersects(KeepFlags::PIN_NAME | KeepFlags::KEPT_ROOT)
    {
        return false;
    }
    let non_special: Vec<&IrMethod> = cls
        .methods
        .iter()
        .filter(|m| m.name != "<init>" && m.name != "<clinit>")
        .collect();
    if non_special.len() != 1 {
        return false;
    }
    let sam = non_special[0];
    if (sam.access_flags & (ACC_STATIC | ACC_ABSTRACT | 0x0020 | 0x0100)) != 0
        || sam
            .keep_flags
            .intersects(KeepFlags::PIN_NAME | KeepFlags::KEPT_ROOT)
        || sam.blocks.is_empty()
        || !sam.annotations.is_empty()
        || sam.parameter_annotations.iter().any(|p| !p.is_empty())
    {
        return false;
    }

    let inits: Vec<&IrMethod> = cls.methods.iter().filter(|m| m.name == "<init>").collect();
    let clinits: Vec<&IrMethod> = cls.methods.iter().filter(|m| m.name == "<clinit>").collect();
    if inits.len() != 1 || clinits.len() != 1 {
        return false;
    }
    let init = inits[0];
    if init.descriptor != "()V"
        || init.blocks.len() != 1
        || !init.blocks[0].catch_handlers.is_empty()
        || !matches!(init.blocks[0].terminator, Terminator::Return(None, _))
    {
        return false;
    }
    let mut this_v = None;
    let mut seen_super_init = false;
    for s in &init.blocks[0].insns {
        match &s.insn {
            IrInsn::Param {
                dst,
                slot_offset: 0,
                ..
            } => this_v = Some(*dst),
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
            } if !seen_super_init
                && owner == "java/lang/Object"
                && name == "<init>"
                && descriptor == "()V"
                && args.len() == 1
                && args.first().copied() == this_v =>
            {
                seen_super_init = true;
            }
            _ => return false,
        }
    }
    if !seen_super_init {
        return false;
    }

    let clinit = clinits[0];
    if clinit.blocks.len() != 1
        || !clinit.blocks[0].catch_handlers.is_empty()
        || !matches!(clinit.blocks[0].terminator, Terminator::Return(None, _))
    {
        return false;
    }
    let mut new_val = None;
    let mut seen_init = false;
    let mut seen_put = false;
    for s in &clinit.blocks[0].insns {
        match &s.insn {
            IrInsn::NewInstance { dst, class_desc }
                if !seen_init && class_desc == &self_desc =>
            {
                new_val = Some(*dst);
            }
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
            } if !seen_init
                && owner == &cls.name
                && name == "<init>"
                && descriptor == "()V"
                && args.len() == 1
                && args.first().copied() == new_val =>
            {
                seen_init = true;
            }
            IrInsn::PutStatic {
                src,
                owner,
                name,
                descriptor,
                ..
            } if seen_init
                && !seen_put
                && owner == &cls.name
                && name == "INSTANCE"
                && descriptor == &self_desc
                && Some(*src) == new_val =>
            {
                seen_put = true;
            }
            _ => return false,
        }
    }
    seen_put
}

fn find_unsafe_general_stateless_singletons(
    program: &IrProgram,
    general_cands: &FxHashMap<&str, &str>,
) -> FxHashSet<String> {
    if general_cands.is_empty() {
        return FxHashSet::default();
    }
    program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                let self_name = cls.name.as_str();
                if let Some(sup) = &cls.super_name {
                    if general_cands.contains_key(sup.as_str()) {
                        bad.insert(sup.clone());
                    }
                }
                for iface in &cls.interfaces {
                    if general_cands.contains_key(iface.as_str()) {
                        bad.insert(iface.clone());
                    }
                }
                for (fi, f) in cls.fields.iter().enumerate() {
                    let is_own_instance =
                        general_cands.contains_key(self_name) && fi == 0 && f.name == "INSTANCE";
                    if !is_own_instance
                        && let Some(internal) =
                            descriptor_to_internal_opt(f.descriptor.trim_start_matches('['))
                        && general_cands.contains_key(internal)
                    {
                        bad.insert(internal.to_owned());
                    }
                }
                for m in &cls.methods {
                    if let Some((ps, ret)) = parse_method_descriptor(&m.descriptor) {
                        for d in ps.into_iter().chain(std::iter::once(ret)) {
                            if let Some(internal) =
                                descriptor_to_internal_opt(d.trim_start_matches('['))
                                && general_cands.contains_key(internal)
                            {
                                bad.insert(internal.to_owned());
                            }
                        }
                    }
                    for blk in &m.blocks {
                        for ch in &blk.catch_handlers {
                            if let Some(ct) = &ch.catch_type
                                && general_cands.contains_key(ct.as_str())
                            {
                                bad.insert(ct.clone());
                            }
                        }
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::ConstClass { descriptor, .. }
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
                                    if let Some(internal) =
                                        descriptor_to_internal_opt(descriptor.trim_start_matches('['))
                                        && general_cands.contains_key(internal)
                                    {
                                        bad.insert(internal.to_owned());
                                    }
                                }
                                IrInsn::NewInstance { class_desc, .. } => {
                                    if let Some(internal) = descriptor_to_internal_opt(class_desc)
                                        && general_cands.contains_key(internal)
                                        && !(internal == self_name && m.name == "<clinit>")
                                    {
                                        bad.insert(internal.to_owned());
                                    }
                                }
                                IrInsn::GetStatic { owner, name, .. } => {
                                    if general_cands.contains_key(owner.as_str())
                                        && name != "INSTANCE"
                                    {
                                        bad.insert(owner.clone());
                                    }
                                }
                                IrInsn::PutStatic { owner, .. } => {
                                    if general_cands.contains_key(owner.as_str())
                                        && !(owner == self_name && m.name == "<clinit>")
                                    {
                                        bad.insert(owner.clone());
                                    }
                                }
                                IrInsn::GetField { owner, .. }
                                | IrInsn::PutField { owner, .. } => {
                                    if general_cands.contains_key(owner.as_str()) {
                                        bad.insert(owner.clone());
                                    }
                                }
                                IrInsn::Invoke {
                                    kind, owner, name, ..
                                } if owner != self_name => {
                                    if let Some(&sam_name) = general_cands.get(owner.as_str())
                                        && !(matches!(
                                            kind,
                                            DexInvokeKind::Virtual | DexInvokeKind::Interface
                                        ) && name == sam_name)
                                    {
                                        bad.insert(owner.clone());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        )
}

fn eligible_stateless_singletons(program: &IrProgram) -> FxHashSet<String> {
    let mut general_cands: FxHashMap<&str, &str> = FxHashMap::default();
    let mut synthetic_set: FxHashSet<String> = FxHashSet::default();
    for cls in &program.classes {
        if is_d8_or_r8x_stateless_lambda(cls) {
            synthetic_set.insert(cls.name.clone());
        } else if is_general_kotlin_stateless_singleton_shape(cls)
            && let Some((_, sam)) = find_sam_method(cls)
        {
            general_cands.insert(cls.name.as_str(), sam.name.as_str());
        }
    }
    let bad = find_unsafe_general_stateless_singletons(program, &general_cands);
    for (cname, _) in general_cands {
        if !bad.contains(cname) {
            synthetic_set.insert(cname.to_owned());
        }
    }
    synthetic_set
}

fn find_sam_method(cls: &IrClass) -> Option<(usize, &IrMethod)> {
    cls.methods
        .iter()
        .enumerate()
        .find(|(_, m)| m.name != "<init>" && m.name != "<clinit>" && (m.access_flags & ACC_SYNTHETIC) == 0)
        .or_else(|| {
            cls.methods
                .iter()
                .enumerate()
                .find(|(_, m)| m.name != "<init>" && m.name != "<clinit>")
        })
}

fn dedup_identical_stateless_lambdas(program: &mut IrProgram) {
    let eligible = eligible_stateless_singletons(program);
    let access = AccessLookup::build(program);
    let mut seen: FxHashMap<DedupKey, String> = FxHashMap::default();
    let mut redirect: FxHashMap<String, String> = FxHashMap::default();

    for cls in &program.classes {
        if !eligible.contains(&cls.name) {
            continue;
        }
        let Some((sam_idx, sam)) = find_sam_method(cls) else {
            continue;
        };
        if sam.blocks.is_empty() || !cls.annotations.is_empty() {
            continue;
        }
        let pkg = if (cls.access_flags & ACC_PUBLIC) == 0
            || lambda_requires_pkg(cls, sam, &access)
        {
            package_of(&cls.name).to_owned()
        } else {
            String::new()
        };
        let mut ifaces = cls.interfaces.clone();
        ifaces.sort();
        let mut bridges_canon: Vec<Vec<String>> = cls
            .methods
            .iter()
            .enumerate()
            .filter(|&(mi, m)| mi != sam_idx && m.name != "<init>" && m.name != "<clinit>")
            .map(|(_, m)| canonicalize_method_body(m, &cls.name, None))
            .collect();
        bridges_canon.sort();

        let sam_canon = canonicalize_method_body(sam, &cls.name, None);
        let key = DedupKey {
            pkg,
            interfaces: ifaces,
            sam_name: sam.name.clone(),
            sam_desc: sam.descriptor.clone(),
            sam_canon,
            bridges_canon,
        };
        if let Some(canon) = seen.get(&key) {
            redirect.insert(cls.name.clone(), canon.clone());
        } else {
            seen.insert(key, cls.name.clone());
        }
    }

    if redirect.is_empty() {
        return;
    }

    for cls in &mut program.classes {
        cls.inner_classes.retain(|ic| {
            !redirect.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !redirect.contains_key(oc))
        });
        for m in &mut cls.methods {
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty
                    && let Some(internal) = d.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                    && let Some(canon) = redirect.get(internal)
                {
                    *d = format!("L{canon};");
                }
            }
            for blk in &mut m.blocks {
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::GetStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        } if name == "INSTANCE" => {
                            if let Some(canon) = redirect.get(owner.as_str()) {
                                *owner = canon.clone();
                                *descriptor = format!("L{canon};");
                            }
                        }
                        IrInsn::Invoke {
                            kind: DexInvokeKind::Virtual | DexInvokeKind::Interface,
                            owner,
                            ..
                        } => {
                            if let Some(canon) = redirect.get(owner.as_str()) {
                                *owner = canon.clone();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let (removed, mut kept): (Vec<_>, Vec<_>) = std::mem::take(&mut program.classes)
        .into_iter().partition(|class| redirect.contains_key(&class.name));
    let targets: FxHashMap<_, _> = kept.iter().enumerate()
        .map(|(index, class)| (class.name.clone(), index)).collect();
    for class in removed {
        let target = targets[&redirect[&class.name]];
        crate::art_profile::merge_class_profile(&class, &mut kept[target], Some("()V"));
    }
    program.classes = kept;
}

struct AccessLookup<'a> {
    program: &'a IrProgram,
    cls_idx: FxHashMap<&'a str, usize>,
}

impl<'a> AccessLookup<'a> {
    fn build(program: &'a IrProgram) -> Self {
        let cls_idx: FxHashMap<&'a str, usize> = program
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.as_str(), i))
            .collect();
        Self { program, cls_idx }
    }

    #[inline]
    fn cls_flags(&self, name: &str) -> Option<u16> {
        self.cls_idx
            .get(name)
            .map(|&i| self.program.classes[i].access_flags)
    }

    fn member_flags(&self, owner: &str, name: &str, descriptor: &str) -> Option<u16> {
        let mut cur = Some(owner);
        for _ in 0..64 {
            let Some(c) = cur else { break };
            let Some(&ci) = self.cls_idx.get(c) else { break };
            let cls = &self.program.classes[ci];
            if let Some(f) = cls
                .fields
                .iter()
                .find(|f| f.name == name && f.descriptor == descriptor)
            {
                return Some(f.access_flags);
            }
            if let Some(m) = cls
                .methods
                .iter()
                .find(|m| m.name == name && m.descriptor == descriptor)
            {
                return Some(m.access_flags);
            }
            cur = cls.super_name.as_deref();
        }
        None
    }
}

fn merge_same_sam_stateless_lambdas(program: &mut IrProgram) {
    let eligible = eligible_stateless_singletons(program);
    let access = AccessLookup::build(program);

    #[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
    struct GroupKey {
        pkg: String,
        iface: String,
        sam_name: String,
        sam_desc: String,
    }

    let mut buckets: FxHashMap<GroupKey, Vec<usize>> = FxHashMap::default();
    for (ci, cls) in program.classes.iter().enumerate() {
        if !eligible.contains(&cls.name)
            || cls.interfaces.len() != 1
            || cls.interfaces.iter().any(|i| i == "java/io/Serializable")
        {
            continue;
        }
        let non_init_methods = cls
            .methods
            .iter()
            .filter(|m| m.name != "<init>" && m.name != "<clinit>")
            .count();
        if non_init_methods != 1 {
            continue;
        }
        let Some((_, sam)) = find_sam_method(cls) else {
            continue;
        };
        if sam.blocks.is_empty() {
            continue;
        }
        let pkg = if lambda_requires_pkg(cls, sam, &access) {
            package_of(&cls.name).to_owned()
        } else {
            String::new()
        };
        buckets
            .entry(GroupKey {
                pkg,
                iface: cls.interfaces[0].clone(),
                sam_name: sam.name.clone(),
                sam_desc: sam.descriptor.clone(),
            })
            .or_default()
            .push(ci);
    }

    let mut ordered_keys: Vec<GroupKey> = buckets.keys().cloned().collect();
    ordered_keys.sort();

    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let mut next_group_idx = 0usize;
    let mut to_remove: FxHashSet<usize> = FxHashSet::default();
    let mut instance_redirects: FxHashMap<String, (String, String)> = FxHashMap::default();
    let mut new_groups: Vec<IrClass> = Vec::new();

    for key in ordered_keys {
        let indices = &buckets[&key];
        if indices.len() < 2 {
            continue;
        }
        let mut chunks: Vec<Vec<usize>> = Vec::new();
        let mut cur_chunk = Vec::new();
        let mut cur_insns = 0usize;
        let mut cur_catches = 0usize;
        for &ci in indices {
            let (cost, catch_cost) = find_sam_method(&program.classes[ci]).map_or((0, 0), |(_, sam)| {
                (
                    sam.blocks.iter().map(|b| b.insns.len()).sum(),
                    sam.blocks.iter().map(|b| b.catch_handlers.len()).sum(),
                )
            });
            if cost > MAX_GROUP_SAM_INSNS || catch_cost > MAX_GROUP_SAM_CATCHES {
                continue;
            }
            if !cur_chunk.is_empty()
                && (cur_chunk.len() >= MAX_GROUP_SIZE
                    || cur_insns + cost > MAX_GROUP_SAM_INSNS
                    || cur_catches + catch_cost > MAX_GROUP_SAM_CATCHES)
            {
                chunks.push(std::mem::take(&mut cur_chunk));
                cur_insns = 0;
                cur_catches = 0;
            }
            cur_chunk.push(ci);
            cur_insns += cost;
            cur_catches += catch_cost;
        }
        if !cur_chunk.is_empty() {
            chunks.push(cur_chunk);
        }

        for chunk in chunks {
            if chunk.len() < 2 {
                continue;
            }
            let prefix = if key.pkg.is_empty() {
                String::new()
            } else {
                format!("{}/", key.pkg)
            };
            let group_name = loop {
                let cand = format!("{prefix}$r8x$LambdaGroup${next_group_idx}");
                next_group_idx += 1;
                if existing_names.insert(cand.clone()) {
                    break cand;
                }
            };

            let members: Vec<&IrClass> = chunk.iter().map(|&ci| &program.classes[ci]).collect();
            let mut group_cls = build_lambda_group_class(&group_name, &key.iface, &key.sam_name, &key.sam_desc, &members);
            for (slot, &ci) in chunk.iter().enumerate() {
                crate::art_profile::merge_class_profile(&program.classes[ci], &mut group_cls, Some("(I)V"));
                to_remove.insert(ci);
                instance_redirects.insert(
                    program.classes[ci].name.clone(),
                    (group_name.clone(), format!("INSTANCE${slot}")),
                );
            }
            new_groups.push(group_cls);
        }
    }

    if new_groups.is_empty() {
        return;
    }

    // Drop merged individual lambda classes and rewrite INSTANCE reads + value types (including inside `new_groups`).
    let mut kept_classes = Vec::with_capacity(program.classes.len() - to_remove.len() + new_groups.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !to_remove.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;
    program.classes.extend(new_groups);

    for cls in &mut program.classes {
        cls.inner_classes.retain(|ic| {
            !instance_redirects.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !instance_redirects.contains_key(oc))
        });
        for m in &mut cls.methods {
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty
                    && let Some(internal) = d.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                    && let Some((gname, _)) = instance_redirects.get(internal)
                {
                    *d = format!("L{gname};");
                }
            }
            for blk in &mut m.blocks {
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::GetStatic {
                            owner,
                            name,
                            descriptor,
                            ..
                        } if name == "INSTANCE" => {
                            if let Some((gname, fname)) = instance_redirects.get(owner.as_str()) {
                                *owner = gname.clone();
                                *name = fname.clone();
                                *descriptor = format!("L{gname};");
                            }
                        }
                        IrInsn::Invoke {
                            kind: kind @ (DexInvokeKind::Virtual | DexInvokeKind::Interface),
                            owner,
                            ..
                        } => {
                            if let Some((gname, _)) = instance_redirects.get(owner.as_str()) {
                                *owner = gname.clone();
                                *kind = DexInvokeKind::Virtual;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

fn lambda_requires_pkg(cls: &IrClass, sam: &IrMethod, access: &AccessLookup<'_>) -> bool {
    let is_cls_non_pub = |c: &str| -> bool {
        c != cls.name && access.cls_flags(c).is_some_and(|cf| (cf & ACC_PUBLIC) == 0)
    };
    let check_desc = |desc: &str| -> bool {
        descriptor_to_internal_opt(desc.trim_start_matches('['))
            .is_some_and(is_cls_non_pub)
    };
    if let Some(sup) = &cls.super_name
        && is_cls_non_pub(sup)
    {
        return true;
    }
    if cls.interfaces.iter().any(|iface| is_cls_non_pub(iface)) {
        return true;
    }
    if cls.fields.iter().any(|f| check_desc(&f.descriptor)) {
        return true;
    }
    if let Some((params, ret)) = parse_method_descriptor(&sam.descriptor)
        && (params.into_iter().any(check_desc) || check_desc(ret))
    {
        return true;
    }
    sam_references_non_public(&cls.name, sam, access)
}

fn sam_references_non_public(self_name: &str, sam: &IrMethod, access: &AccessLookup<'_>) -> bool {
    let check_desc = |desc: &str| -> bool {
        descriptor_to_internal_opt(desc.trim_start_matches('['))
            .is_some_and(|c| c != self_name && access.cls_flags(c).is_some_and(|cf| (cf & ACC_PUBLIC) == 0))
    };
    for blk in &sam.blocks {
        for ch in &blk.catch_handlers {
            if let Some(ct) = &ch.catch_type
                && ct != self_name
                && access.cls_flags(ct).is_some_and(|cf| (cf & ACC_PUBLIC) == 0)
            {
                return true;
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
                    if check_desc(descriptor) {
                        return true;
                    }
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
                }
                | IrInsn::Invoke {
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    if owner != self_name {
                        if let Some(cf) = access.cls_flags(owner)
                            && (cf & ACC_PUBLIC) == 0
                        {
                            return true;
                        }
                        if let Some(mf) = access.member_flags(owner, name, descriptor)
                            && (mf & ACC_PUBLIC) == 0
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn build_lambda_group_class(
    group_name: &str,
    iface: &str,
    sam_name: &str,
    sam_desc: &str,
    members: &[&IrClass],
) -> IrClass {
    let group_desc = format!("L{group_name};");
    let group_ty = IrType::Ref(group_desc.clone());

    let mut fields = Vec::with_capacity(1 + members.len());
    fields.push(IrField {
        access_flags: ACC_PRIVATE | ACC_FINAL | ACC_SYNTHETIC,
        name: "$id".to_owned(),
        descriptor: "I".to_owned(),
        constant_value: None,
        signature: None,
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
    });
    for i in 0..members.len() {
        fields.push(IrField {
            access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
            name: format!("INSTANCE${i}"),
            descriptor: group_desc.clone(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
    }

    // <init>(int $id)
    let init_method = IrMethod {
        access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
        name: "<init>".to_owned(),
        descriptor: "(I)V".to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns: vec![
                Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: ValueId(0),
                        slot_offset: 0,
                        ty: group_ty.clone(),
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: ValueId(1),
                        slot_offset: 1,
                        ty: IrType::Int,
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Direct,
                        owner: "java/lang/Object".to_owned(),
                        name: "<init>".to_owned(),
                        descriptor: "()V".to_owned(),
                        args: vec![ValueId(0)],
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::PutField {
                        src: ValueId(1),
                        object: ValueId(0),
                        owner: group_name.to_owned(),
                        name: "$id".to_owned(),
                        descriptor: "I".to_owned(),
                        kind: RegKind::Prim32,
                    },
                },
            ],
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types: vec![group_ty.clone(), IrType::Int],
        ins_size: 2,
    };

    // <clinit>()
    let mut clinit_types = Vec::new();
    let mut clinit_insns = Vec::new();
    for i in 0..members.len() {
        let obj = alloc_ir_val(group_ty.clone(), &mut clinit_types);
        let id_v = alloc_ir_val(IrType::Int, &mut clinit_types);
        clinit_insns.push(Stmt {
            line: None,
            insn: IrInsn::NewInstance {
                dst: obj,
                class_desc: group_desc.clone(),
            },
        });
        clinit_insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: id_v,
                value: i as i32,
            },
        });
        clinit_insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: group_name.to_owned(),
                name: "<init>".to_owned(),
                descriptor: "(I)V".to_owned(),
                args: vec![obj, id_v],
            },
        });
        clinit_insns.push(Stmt {
            line: None,
            insn: IrInsn::PutStatic {
                src: obj,
                owner: group_name.to_owned(),
                name: format!("INSTANCE${i}"),
                descriptor: group_desc.clone(),
                kind: RegKind::Ref,
            },
        });
    }
    let clinit_method = IrMethod {
        access_flags: ACC_STATIC | ACC_SYNTHETIC,
        name: "<clinit>".to_owned(),
        descriptor: "()V".to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns: clinit_insns,
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types: clinit_types,
        ins_size: 0,
    };

    // Shared SAM dispatcher method with packed switch over `$id`.
    let mut sam_types = vec![group_ty.clone()];
    let mut entry_insns = vec![Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: ValueId(0),
            slot_offset: 0,
            ty: group_ty.clone(),
        },
    }];
    let mut shared_param_by_slot: FxHashMap<u16, ValueId> = FxHashMap::default();
    shared_param_by_slot.insert(0, ValueId(0));

    let mut cur_slot = 1u16;
    if let Some((params, _)) = parse_method_descriptor(sam_desc) {
        for p in params {
            let ty = IrType::from_descriptor(p).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()));
            let wide = ty.is_wide();
            let pv = alloc_ir_val(ty.clone(), &mut sam_types);
            entry_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: pv,
                    slot_offset: cur_slot,
                    ty,
                },
            });
            shared_param_by_slot.insert(cur_slot, pv);
            cur_slot += if wide { 2 } else { 1 };
        }
    }
    let ins_size = cur_slot;

    let id_val = alloc_ir_val(IrType::Int, &mut sam_types);
    entry_insns.push(Stmt {
        line: None,
        insn: IrInsn::GetField {
            dst: id_val,
            object: ValueId(0),
            owner: group_name.to_owned(),
            name: "$id".to_owned(),
            descriptor: "I".to_owned(),
            kind: RegKind::Prim32,
        },
    });

    let mut blocks = vec![BasicBlock {
        id: BlockId(0),
        insns: entry_insns,
        terminator: Terminator::Goto(BlockId(1)),
        catch_handlers: Vec::new(),
    }];
    let mut switch_cases = Vec::with_capacity(members.len());
    let mut next_synth_line: u32 = 1;
    let mut sam_mapped_lines: Vec<crate::ir::MappedLineRange> = Vec::new();

    for (idx, member) in members.iter().enumerate() {
        let (_, mem_sam) = find_sam_method(member).unwrap();
        let branch_start = blocks.len();
        let mem_desc = format!("L{};", member.name);
        let val_base = sam_types.len() as u32;
        sam_types.extend(mem_sam.value_types.iter().map(|t| match t {
            IrType::Ref(d) if d == &mem_desc => group_ty.clone(),
            other => other.clone(),
        }));
        let remap_v = |v: ValueId| ValueId(v.0 + val_base);
        let bb_base = blocks.len() as u32;
        let mut bb_map = FxHashMap::default();
        for (bi, b) in mem_sam.blocks.iter().enumerate() {
            bb_map.insert(b.id, BlockId(bb_base + bi as u32));
        }
        switch_cases.push((idx as i32, bb_map[&mem_sam.blocks[0].id]));

        for cblk in &mem_sam.blocks {
            let mut insns = Vec::with_capacity(cblk.insns.len());
            for stmt in &cblk.insns {
                match &stmt.insn {
                    IrInsn::Param {
                        dst,
                        slot_offset,
                        ty,
                    } => {
                        if let Some(&shared_v) = shared_param_by_slot.get(slot_offset) {
                            insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::Copy {
                                    dst: remap_v(*dst),
                                    src: shared_v,
                                    kind: ty.reg_kind(),
                                },
                            });
                        }
                    }
                    other => {
                        let mut cloned = other.clone();
                        if let Some(d) = insn_def_mut_helper(&mut cloned) {
                            *d = remap_v(*d);
                        }
                        visit_insn_uses_mut(&mut cloned, |v| *v = remap_v(*v));
                        insns.push(Stmt {
                            line: stmt.line,
                            insn: cloned,
                        });
                    }
                }
            }
            let mut term = cblk.terminator.clone();
            visit_term_uses_mut(&mut term, |v| *v = remap_v(*v));
            super::rewrite_block_targets(&mut term, &bb_map);
            let catch_handlers = cblk
                .catch_handlers
                .iter()
                .map(|ch| {
                    let mut ch2 = ch.clone();
                    if let Some(&nb) = bb_map.get(&ch2.target_bb) {
                        ch2.target_bb = nb;
                    }
                    ch2
                })
                .collect();
            blocks.push(BasicBlock {
                id: bb_map[&cblk.id],
                insns,
                terminator: term,
                catch_handlers,
            });
        }
        remap_lambda_branch_lines(
            &mut blocks[branch_start..],
            &member.name,
            mem_sam,
            &mut next_synth_line,
            &mut sam_mapped_lines,
        );
    }

    let first_target = switch_cases[0].1;
    blocks[0].terminator = Terminator::Switch {
        value: id_val,
        cases: switch_cases,
        default_bb: first_target,
        line: None,
    };

    let sam_has_mapped = !sam_mapped_lines.is_empty();
    let sam_method = IrMethod {
        access_flags: ACC_PUBLIC | ACC_FINAL,
        name: sam_name.to_owned(),
        descriptor: sam_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: sam_mapped_lines,
        blocks,
        value_types: sam_types,
        ins_size,
    };

    let _ = PrimKind::Int;
    let mut cls = IrClass {
        access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        name: group_name.to_owned(),
        super_name: Some("java/lang/Object".to_owned()),
        interfaces: vec![iface.to_owned()],
        source_file: None,
        signature: None,
        nest_host: None,
        nest_members: Vec::new(),
        enclosing_method: None,
        inner_classes: Vec::new(),
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        fields,
        methods: vec![init_method, clinit_method, sam_method],
    }
    .with_synthesized_members();
    if sam_has_mapped && let Some(sam) = cls.methods.last_mut() {
        sam.keep_flags.remove(KeepFlags::SYNTHESIZED);
    }
    cls
}

#[inline]
fn erased_field_desc(desc: &str) -> &str {
    if desc.starts_with('L') || desc.starts_with('[') {
        "Ljava/lang/Object;"
    } else {
        desc
    }
}

fn record_desc_class(desc: &str, out: &mut FxHashSet<String>) {
    if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('[')) {
        out.insert(internal.to_owned());
    }
}

fn record_method_sig_classes(desc: &str, out: &mut FxHashSet<String>) {
    if let Some((params, ret)) = parse_method_descriptor(desc) {
        for p in params {
            record_desc_class(p, out);
        }
        record_desc_class(ret, out);
    }
}

fn is_stateful_synthetic_lambda_shape(cls: &IrClass) -> bool {
    (cls.name.contains("$$ExternalSyntheticLambda") || cls.name.contains("$$r8x$Lambda$"))
        && (cls.access_flags & ACC_SYNTHETIC) != 0
        && (cls.access_flags & (ACC_INTERFACE | ACC_ABSTRACT | ACC_ANNOTATION | 0x4000)) == 0
        && !cls.keep_flags.contains(KeepFlags::PIN_NAME)
        && !cls.keep_flags.contains(KeepFlags::KEPT_ROOT)
        && cls.super_name.as_deref() == Some("java/lang/Object")
        && cls.interfaces.len() == 1
        && cls.interfaces[0] != "java/io/Serializable"
        && cls.annotations.is_empty()
        && !cls.fields.is_empty()
        && cls.fields.iter().all(|f| {
            (f.access_flags & ACC_STATIC) == 0
                && f.annotations.is_empty()
                && !f.keep_flags.contains(KeepFlags::PIN_NAME)
                && !f.keep_flags.contains(KeepFlags::KEPT_ROOT)
        })
}

/// Validates a stateful lambda's methods and returns `(init_idx, sam_idx, cap_param_to_field)`.
fn analyze_stateful_lambda(cls: &IrClass) -> Option<(usize, usize, Vec<usize>)> {
    if cls.methods.len() != 2 {
        return None;
    }
    let init_idx = cls.methods.iter().position(|m| m.name == "<init>")?;
    let sam_idx = 1 - init_idx;
    let init = &cls.methods[init_idx];
    let sam = &cls.methods[sam_idx];

    if sam.name == "<init>"
        || sam.name == "<clinit>"
        || (sam.access_flags & (ACC_STATIC | ACC_ABSTRACT | 0x0020)) != 0
        || sam.blocks.is_empty()
        || !sam.annotations.is_empty()
        || sam.parameter_annotations.iter().any(|p| !p.is_empty())
        || sam
            .keep_flags
            .intersects(KeepFlags::PIN_NAME | KeepFlags::KEPT_ROOT)
    {
        return None;
    }

    if init.blocks.len() != 1 || !init.blocks[0].catch_handlers.is_empty() {
        return None;
    }
    if !matches!(init.blocks[0].terminator, Terminator::Return(None, _)) {
        return None;
    }
    let (ctor_params, ctor_ret) = parse_method_descriptor(&init.descriptor)?;
    if ctor_ret != "V" || ctor_params.len() != cls.fields.len() {
        return None;
    }

    let mut val_param: Vec<Option<usize>> = vec![None; init.value_types.len()];
    let mut param_ord = 0usize;
    let mut seen_super_init = false;
    let mut field_assigned: Vec<Option<usize>> = vec![None; cls.fields.len()];

    for stmt in &init.blocks[0].insns {
        match &stmt.insn {
            IrInsn::Param { dst, .. } => {
                if let Some(slot) = val_param.get_mut(dst.0 as usize) {
                    *slot = Some(param_ord);
                }
                param_ord += 1;
            }
            IrInsn::Copy { dst, src, .. } => {
                let origin = val_param.get(src.0 as usize).copied().flatten();
                if let Some(slot) = val_param.get_mut(dst.0 as usize) {
                    *slot = origin;
                }
            }
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                args,
            } if owner == "java/lang/Object"
                && name == "<init>"
                && descriptor == "()V"
                && args.len() == 1
                && val_param.get(args[0].0 as usize).copied().flatten() == Some(0)
                && !seen_super_init =>
            {
                seen_super_init = true;
            }
            IrInsn::PutField {
                src,
                object,
                owner,
                name,
                descriptor,
                ..
            } if owner == &cls.name
                && val_param.get(object.0 as usize).copied().flatten() == Some(0) =>
            {
                let p_ord = val_param
                    .get(src.0 as usize)
                    .copied()
                    .flatten()
                    .filter(|&p| p >= 1)?;
                let cap_idx = p_ord - 1;
                let fi = cls
                    .fields
                    .iter()
                    .position(|f| f.name == *name && f.descriptor == *descriptor)?;
                if field_assigned[fi].is_some() {
                    return None;
                }
                field_assigned[fi] = Some(cap_idx);
            }
            _ => return None,
        }
    }

    if !seen_super_init || param_ord != 1 + cls.fields.len() {
        return None;
    }

    let mut cap_to_field = vec![usize::MAX; cls.fields.len()];
    for (fi, assigned_opt) in field_assigned.into_iter().enumerate() {
        let cap_idx = assigned_opt?;
        if cap_idx >= cap_to_field.len() || cap_to_field[cap_idx] != usize::MAX {
            return None;
        }
        cap_to_field[cap_idx] = fi;
    }
    if cap_to_field.contains(&usize::MAX) {
        return None;
    }

    Some((init_idx, sam_idx, cap_to_field))
}

struct StatefulLambdaCandidate {
    cls_idx: usize,
    pkg: String,
    iface: String,
    sam_name: String,
    sam_desc: String,
    sam_idx: usize,
    sam_insn_count: usize,
    sam_catch_count: usize,
    /// `(type_occ_idx, orig_field_name, orig_field_desc, orig_cap_param_idx, orig_desc, erased_desc)` sorted deterministically.
    field_plan: Vec<(usize, String, String, usize, String, String)>,
    field_counts: BTreeMap<String, usize>,
    ctor_perm: Vec<usize>,
    group_ctor_desc: String,
    erased_fields: Vec<String>,
}

struct StatefulLambdaRedirect {
    group_name: String,
    group_desc: String,
    group_ctor_desc: String,
    slot_id: usize,
    sam_name: String,
    ctor_perm: Vec<usize>,
}

fn merge_stateful_lambdas(program: &mut IrProgram) {
    let candidate_names: FxHashSet<&str> = program
        .classes
        .iter()
        .filter(|c| is_stateful_synthetic_lambda_shape(c))
        .map(|c| c.name.as_str())
        .collect();
    if candidate_names.len() < 2 {
        return;
    }

    // Map candidate name -> its single non-init method name so external invoke check allows SAM + <init>.
    let sam_name_of: FxHashMap<&str, &str> = program
        .classes
        .iter()
        .filter_map(|c| {
            if !candidate_names.contains(c.name.as_str()) {
                return None;
            }
            let (_, sam) = find_sam_method(c)?;
            Some((c.name.as_str(), sam.name.as_str()))
        })
        .collect();

    let unsafe_classes: FxHashSet<String> = program
        .classes
        .par_iter()
        .fold(
            || FxHashSet::<String>::default(),
            |mut bad, cls| {
                let self_name = cls.name.as_str();
                if let Some(sup) = &cls.super_name {
                    bad.insert(sup.clone());
                }
                for iface in &cls.interfaces {
                    bad.insert(iface.clone());
                }
                for f in &cls.fields {
                    record_desc_class(&f.descriptor, &mut bad);
                }
                for m in &cls.methods {
                    record_method_sig_classes(&m.descriptor, &mut bad);
                    for blk in &m.blocks {
                        for ch in &blk.catch_handlers {
                            if let Some(ct) = &ch.catch_type {
                                bad.insert(ct.clone());
                            }
                        }
                        for stmt in &blk.insns {
                            match &stmt.insn {
                                IrInsn::ConstClass { descriptor, .. }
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
                                } => record_desc_class(descriptor, &mut bad),
                                IrInsn::GetField { owner, .. }
                                | IrInsn::PutField { owner, .. }
                                | IrInsn::GetStatic { owner, .. }
                                | IrInsn::PutStatic { owner, .. }
                                    if owner.as_str() != self_name =>
                                {
                                    bad.insert(owner.clone());
                                }
                                IrInsn::Invoke { owner, name, .. }
                                    if owner.as_str() != self_name =>
                                {
                                    if candidate_names.contains(owner.as_str())
                                        && name != "<init>"
                                        && sam_name_of.get(owner.as_str()).copied()
                                            != Some(name.as_str())
                                    {
                                        bad.insert(owner.clone());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                bad
            },
        )
        .reduce(
            || FxHashSet::default(),
            |mut a, b| {
                a.extend(b);
                a
            },
        );

    let access = AccessLookup::build(program);
    let mut candidates: Vec<StatefulLambdaCandidate> = Vec::new();

    for (ci, cls) in program.classes.iter().enumerate() {
        if !candidate_names.contains(cls.name.as_str()) || unsafe_classes.contains(&cls.name) {
            continue;
        }
        let Some((_init_idx, sam_idx, cap_to_field)) = analyze_stateful_lambda(cls) else {
            continue;
        };
        let sam = &cls.methods[sam_idx];
        let pkg = if lambda_requires_pkg(cls, sam, &access) {
            package_of(&cls.name).to_owned()
        } else {
            String::new()
        };

        let mut field_to_cap = vec![0usize; cls.fields.len()];
        for (cap_idx, &fi) in cap_to_field.iter().enumerate() {
            field_to_cap[fi] = cap_idx;
        }

        let mut field_entries: Vec<(String, String, String, usize)> = cls
            .fields
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                (
                    erased_field_desc(&f.descriptor).to_owned(),
                    f.name.clone(),
                    f.descriptor.clone(),
                    field_to_cap[fi],
                )
            })
            .collect();
        field_entries.sort();

        let erased_fields: Vec<String> = field_entries.iter().map(|e| e.0.clone()).collect();
        let group_ctor_desc = format!("(I{})V", erased_fields.concat());
        let mut field_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut ctor_perm = Vec::with_capacity(field_entries.len());
        let mut field_plan = Vec::with_capacity(field_entries.len());
        for (erased_d, orig_name, orig_desc, orig_cap) in field_entries {
            let occ = field_counts.entry(erased_d.clone()).or_insert(0);
            let occ_idx = *occ;
            *occ += 1;
            ctor_perm.push(orig_cap);
            field_plan.push((occ_idx, orig_name, orig_desc, orig_cap, erased_d.clone(), erased_d));
        }

        let sam_insn_count: usize = sam.blocks.iter().map(|b| b.insns.len()).sum();
        let sam_catch_count: usize = sam.blocks.iter().map(|b| b.catch_handlers.len()).sum();
        candidates.push(StatefulLambdaCandidate {
            cls_idx: ci,
            pkg,
            iface: cls.interfaces[0].clone(),
            sam_name: sam.name.clone(),
            sam_desc: sam.descriptor.clone(),
            sam_idx,
            sam_insn_count,
            sam_catch_count,
            field_plan,
            field_counts,
            ctor_perm,
            group_ctor_desc,
            erased_fields,
        });
    }

    if candidates.len() < 2 {
        return;
    }

    #[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
    struct StatefulKey {
        pkg: String,
        iface: String,
        sam_name: String,
        sam_desc: String,
    }

    let mut buckets: FxHashMap<StatefulKey, Vec<usize>> = FxHashMap::default();
    for (i, c) in candidates.iter().enumerate() {
        buckets
            .entry(StatefulKey {
                pkg: c.pkg.clone(),
                iface: c.iface.clone(),
                sam_name: c.sam_name.clone(),
                sam_desc: c.sam_desc.clone(),
            })
            .or_default()
            .push(i);
    }

    let mut ordered_keys: Vec<StatefulKey> = buckets.keys().cloned().collect();
    ordered_keys.sort();

    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let mut next_group_idx = 0usize;
    let mut to_remove: FxHashSet<usize> = FxHashSet::default();
    let mut redirects: FxHashMap<String, StatefulLambdaRedirect> = FxHashMap::default();
    let mut new_groups: Vec<IrClass> = Vec::new();

    struct OpenStatefulChunk<'a> {
        items: Vec<usize>,
        insns: usize,
        catches: usize,
        min_fields: usize,
        pool: BTreeMap<&'a str, usize>,
        pool_total: usize,
    }

    for key in ordered_keys {
        let mut indices = buckets[&key].clone();
        if indices.len() < 2 {
            continue;
        }
        indices.sort_by(|&a, &b| {
            let ca = &candidates[a];
            let cb = &candidates[b];
            ca.erased_fields
                .len()
                .cmp(&cb.erased_fields.len())
                .then_with(|| ca.erased_fields.cmp(&cb.erased_fields))
                .then_with(|| {
                    program.classes[ca.cls_idx]
                        .name
                        .cmp(&program.classes[cb.cls_idx].name)
                })
        });

        let mut open_chunks: Vec<OpenStatefulChunk<'_>> = Vec::new();
        for cand_idx in indices {
            let cand = &candidates[cand_idx];
            let cost = cand.sam_insn_count;
            let catch_cost = cand.sam_catch_count;
            if cost > MAX_GROUP_SAM_INSNS || catch_cost > MAX_GROUP_SAM_CATCHES {
                continue;
            }
            let c_len = cand.erased_fields.len();
            let mut placed = false;
            for ch in &mut open_chunks {
                if ch.items.len() >= MAX_GROUP_SIZE
                    || ch.insns + cost > MAX_GROUP_SAM_INSNS
                    || ch.catches + catch_cost > MAX_GROUP_SAM_CATCHES
                {
                    continue;
                }
                let mut next_total = ch.pool_total;
                for (desc, &cnt) in &cand.field_counts {
                    let prev = ch.pool.get(desc.as_str()).copied().unwrap_or(0);
                    if cnt > prev {
                        next_total += cnt - prev;
                    }
                }
                let next_min = ch.min_fields.min(c_len);
                if next_total.saturating_sub(next_min) > 2 {
                    continue;
                }
                ch.items.push(cand_idx);
                ch.insns += cost;
                ch.catches += catch_cost;
                ch.min_fields = next_min;
                ch.pool_total = next_total;
                for (desc, &cnt) in &cand.field_counts {
                    let e = ch.pool.entry(desc.as_str()).or_insert(0);
                    if cnt > *e {
                        *e = cnt;
                    }
                }
                placed = true;
                break;
            }
            if !placed {
                let mut pool = BTreeMap::new();
                for (desc, &cnt) in &cand.field_counts {
                    pool.insert(desc.as_str(), cnt);
                }
                open_chunks.push(OpenStatefulChunk {
                    items: vec![cand_idx],
                    insns: cost,
                    catches: catch_cost,
                    min_fields: c_len,
                    pool,
                    pool_total: c_len,
                });
            }
        }

        for chunk_st in open_chunks {
            let chunk = chunk_st.items;
            if chunk.len() < 2 {
                continue;
            }
            let prefix = if key.pkg.is_empty() {
                String::new()
            } else {
                format!("{}/", key.pkg)
            };
            let group_name = loop {
                let cand = format!("{prefix}$r8x$StatefulLambdaGroup${next_group_idx}");
                next_group_idx += 1;
                if existing_names.insert(cand.clone()) {
                    break cand;
                }
            };
            let group_desc = format!("L{group_name};");
            let members: Vec<&StatefulLambdaCandidate> =
                chunk.iter().map(|&idx| &candidates[idx]).collect();
            let (mut group_cls, member_slots) = build_stateful_lambda_group_class(
                &group_name,
                &group_desc,
                &key.iface,
                &key.sam_name,
                &key.sam_desc,
                &members,
                &program.classes,
            );
            for (idx, &cand_idx) in chunk.iter().enumerate() {
                let cand = &candidates[cand_idx];
                crate::art_profile::merge_class_profile(&program.classes[cand.cls_idx], &mut group_cls, Some(&cand.group_ctor_desc));
                to_remove.insert(cand.cls_idx);
                redirects.insert(
                    program.classes[cand.cls_idx].name.clone(),
                    StatefulLambdaRedirect {
                        group_name: group_name.clone(),
                        group_desc: group_desc.clone(),
                        group_ctor_desc: cand.group_ctor_desc.clone(),
                        slot_id: member_slots[idx],
                        sam_name: cand.sam_name.clone(),
                        ctor_perm: cand.ctor_perm.clone(),
                    },
                );
            }
            new_groups.push(group_cls);
        }
    }

    if new_groups.is_empty() {
        return;
    }

    let mut kept_classes = Vec::with_capacity(program.classes.len() - to_remove.len() + new_groups.len());
    for (ci, cls) in program.classes.drain(..).enumerate() {
        if !to_remove.contains(&ci) {
            kept_classes.push(cls);
        }
    }
    program.classes = kept_classes;
    program.classes.extend(new_groups);

    program.classes.par_iter_mut().for_each(|cls| {
        cls.inner_classes.retain(|ic| {
            !redirects.contains_key(&ic.inner_class)
                && ic
                    .outer_class
                    .as_ref()
                    .is_none_or(|oc| !redirects.contains_key(oc))
        });
        for m in &mut cls.methods {
            for ty in &mut m.value_types {
                if let IrType::Ref(d) = ty
                    && let Some(internal) = d.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                    && let Some(redir) = redirects.get(internal)
                {
                    *d = redir.group_desc.clone();
                }
            }
            let mut value_types = std::mem::take(&mut m.value_types);
            for blk in &mut m.blocks {
                let mut needs_insert = false;
                for stmt in &mut blk.insns {
                    match &mut stmt.insn {
                        IrInsn::NewInstance { class_desc, .. } => {
                            if let Some(internal) =
                                class_desc.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
                                && let Some(redir) = redirects.get(internal)
                            {
                                *class_desc = redir.group_desc.clone();
                            }
                        }
                        IrInsn::Invoke {
                            kind, owner, name, ..
                        } => {
                            if let Some(redir) = redirects.get(owner.as_str()) {
                                if *kind == DexInvokeKind::Direct && name == "<init>" {
                                    needs_insert = true;
                                } else if name == &redir.sam_name {
                                    *owner = redir.group_name.clone();
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if needs_insert {
                    let old_insns = std::mem::take(&mut blk.insns);
                    let mut new_insns = Vec::with_capacity(old_insns.len() + 2);
                    for stmt in old_insns {
                        if let IrInsn::Invoke {
                            dst,
                            kind: DexInvokeKind::Direct,
                            owner,
                            name,
                            args,
                            ..
                        } = &stmt.insn
                            && name == "<init>"
                            && let Some(redir) = redirects.get(owner.as_str())
                        {
                            let id_v = alloc_ir_val(IrType::Int, &mut value_types);
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::ConstInt {
                                    dst: id_v,
                                    value: redir.slot_id as i32,
                                },
                            });
                            let mut new_args = Vec::with_capacity(1 + args.len());
                            new_args.push(args[0]);
                            new_args.push(id_v);
                            for &orig_cap in &redir.ctor_perm {
                                new_args.push(args[1 + orig_cap]);
                            }
                            new_insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::Invoke {
                                    dst: *dst,
                                    kind: DexInvokeKind::Direct,
                                    owner: redir.group_name.clone(),
                                    name: "<init>".to_owned(),
                                    descriptor: redir.group_ctor_desc.clone(),
                                    args: new_args,
                                },
                            });
                        } else {
                            new_insns.push(stmt);
                        }
                    }
                    blk.insns = new_insns;
                }
            }
            m.value_types = value_types;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn build_stateful_lambda_group_class(
    group_name: &str,
    group_desc: &str,
    iface: &str,
    sam_name: &str,
    sam_desc: &str,
    members: &[&StatefulLambdaCandidate],
    classes: &[IrClass],
) -> (IrClass, Vec<usize>) {
    let group_ty = IrType::Ref(group_desc.to_owned());

    let mut pool_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for cand in members {
        for (ed, &cnt) in &cand.field_counts {
            let e = pool_counts.entry(ed.as_str()).or_insert(0);
            if cnt > *e {
                *e = cnt;
            }
        }
    }
    let mut pool_fields: Vec<String> = Vec::new();
    let mut type_start_slot: FxHashMap<&str, usize> = FxHashMap::default();
    for (ed, cnt) in &pool_counts {
        type_start_slot.insert(*ed, pool_fields.len());
        for _ in 0..*cnt {
            pool_fields.push((*ed).to_owned());
        }
    }

    let mut fields = Vec::with_capacity(1 + pool_fields.len());
    fields.push(IrField {
        access_flags: ACC_PRIVATE | ACC_FINAL | ACC_SYNTHETIC,
        name: "$id".to_owned(),
        descriptor: "I".to_owned(),
        constant_value: None,
        signature: None,
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
    });
    for (i, desc) in pool_fields.iter().enumerate() {
        fields.push(IrField {
            access_flags: ACC_PRIVATE | ACC_SYNTHETIC,
            name: format!("f${i}"),
            descriptor: desc.clone(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
    }

    // Build one overloaded `<init>(int $id, p0, ...)` per distinct `erased_fields` shape.
    let mut ctor_shapes: BTreeMap<&[String], &str> = BTreeMap::new();
    for cand in members {
        ctor_shapes
            .entry(cand.erased_fields.as_slice())
            .or_insert(cand.group_ctor_desc.as_str());
    }
    let mut methods = Vec::with_capacity(ctor_shapes.len() + 1);
    for (shape, ctor_desc) in ctor_shapes {
        let mut init_types = vec![group_ty.clone(), IrType::Int];
        let mut init_insns = vec![
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(0),
                    slot_offset: 0,
                    ty: group_ty.clone(),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(1),
                    slot_offset: 1,
                    ty: IrType::Int,
                },
            },
        ];
        let mut cur_slot = 2u16;
        let mut occ_per_type: FxHashMap<&str, usize> = FxHashMap::default();
        let mut field_param_vals: Vec<(ValueId, RegKind, usize, &str)> =
            Vec::with_capacity(shape.len());
        for desc in shape {
            let ty =
                IrType::from_descriptor(desc).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()));
            let wide = ty.is_wide();
            let pv = alloc_ir_val(ty.clone(), &mut init_types);
            init_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: pv,
                    slot_offset: cur_slot,
                    ty: ty.clone(),
                },
            });
            let occ = occ_per_type.entry(desc.as_str()).or_insert(0);
            let pool_slot = type_start_slot[desc.as_str()] + *occ;
            *occ += 1;
            field_param_vals.push((pv, ty.reg_kind(), pool_slot, desc.as_str()));
            cur_slot += if wide { 2 } else { 1 };
        }
        init_insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: "java/lang/Object".to_owned(),
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                args: vec![ValueId(0)],
            },
        });
        init_insns.push(Stmt {
            line: None,
            insn: IrInsn::PutField {
                src: ValueId(1),
                object: ValueId(0),
                owner: group_name.to_owned(),
                name: "$id".to_owned(),
                descriptor: "I".to_owned(),
                kind: RegKind::Prim32,
            },
        });
        for (pv, kind, pool_slot, desc) in field_param_vals {
            init_insns.push(Stmt {
                line: None,
                insn: IrInsn::PutField {
                    src: pv,
                    object: ValueId(0),
                    owner: group_name.to_owned(),
                    name: format!("f${pool_slot}"),
                    descriptor: desc.to_owned(),
                    kind,
                },
            });
        }
        methods.push(IrMethod {
            access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
            name: "<init>".to_owned(),
            descriptor: ctor_desc.to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: init_insns,
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: init_types,
            ins_size: cur_slot,
        });
    }

    // Deduplicate chunk members that produce identical canonical SAM bodies after field remapping.
    type FieldRemap<'a> = FxHashMap<(&'a str, &'a str), (String, String, String)>;
    let mut member_remaps: Vec<FieldRemap<'_>> = Vec::with_capacity(members.len());
    let mut member_slots: Vec<usize> = Vec::with_capacity(members.len());
    let mut unique_bodies: Vec<(usize, &StatefulLambdaCandidate, usize)> =
        Vec::with_capacity(members.len());
    let mut seen_sam_bodies: FxHashMap<Vec<String>, usize> = FxHashMap::default();
    for (idx, cand) in members.iter().enumerate() {
        let member = &classes[cand.cls_idx];
        let mem_sam = &member.methods[cand.sam_idx];
        let mut field_remap: FieldRemap<'_> = FxHashMap::default();
        for (occ_idx, orig_name, orig_desc, _, erased_d, _) in &cand.field_plan {
            let pool_slot = type_start_slot[erased_d.as_str()] + *occ_idx;
            field_remap.insert(
                (orig_name.as_str(), orig_desc.as_str()),
                (
                    format!("f${pool_slot}"),
                    erased_d.clone(),
                    orig_desc.clone(),
                ),
            );
        }
        let body_key = canonicalize_method_body(mem_sam, &member.name, Some(&field_remap));
        let slot_id = if let Some(&existing_slot) = seen_sam_bodies.get(&body_key) {
            existing_slot
        } else {
            let next_slot = unique_bodies.len();
            seen_sam_bodies.insert(body_key, next_slot);
            unique_bodies.push((next_slot, *cand, idx));
            next_slot
        };
        member_slots.push(slot_id);
        member_remaps.push(field_remap);
    }

    // Build shared SAM dispatcher (switch when >= 2 unique bodies, direct goto when all match).
    let mut sam_types = vec![group_ty.clone()];
    let mut entry_insns = vec![Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: ValueId(0),
            slot_offset: 0,
            ty: group_ty.clone(),
        },
    }];
    let mut shared_param_by_slot: FxHashMap<u16, ValueId> = FxHashMap::default();
    shared_param_by_slot.insert(0, ValueId(0));

    let mut sam_slot = 1u16;
    if let Some((params, _)) = parse_method_descriptor(sam_desc) {
        for p in params {
            let ty = IrType::from_descriptor(p).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()));
            let wide = ty.is_wide();
            let pv = alloc_ir_val(ty.clone(), &mut sam_types);
            entry_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: pv,
                    slot_offset: sam_slot,
                    ty,
                },
            });
            shared_param_by_slot.insert(sam_slot, pv);
            sam_slot += if wide { 2 } else { 1 };
        }
    }
    let sam_ins_size = sam_slot;

    let id_val = (unique_bodies.len() > 1).then(|| {
        let v = alloc_ir_val(IrType::Int, &mut sam_types);
        entry_insns.push(Stmt {
            line: None,
            insn: IrInsn::GetField {
                dst: v,
                object: ValueId(0),
                owner: group_name.to_owned(),
                name: "$id".to_owned(),
                descriptor: "I".to_owned(),
                kind: RegKind::Prim32,
            },
        });
        v
    });

    let mut blocks = vec![BasicBlock {
        id: BlockId(0),
        insns: entry_insns,
        terminator: Terminator::Goto(BlockId(1)),
        catch_handlers: Vec::new(),
    }];
    let mut switch_cases = Vec::with_capacity(unique_bodies.len());
    let mut next_synth_line: u32 = 1;
    let mut sam_mapped_lines: Vec<crate::ir::MappedLineRange> = Vec::new();

    for (slot_id, cand, orig_idx) in unique_bodies {
        let member = &classes[cand.cls_idx];
        let mem_sam = &member.methods[cand.sam_idx];
        let branch_start = blocks.len();
        let mem_desc = format!("L{};", member.name);
        let field_remap = &member_remaps[orig_idx];

        let val_base = sam_types.len() as u32;
        sam_types.extend(mem_sam.value_types.iter().map(|t| match t {
            IrType::Ref(d) if d == &mem_desc => group_ty.clone(),
            other => other.clone(),
        }));
        let remap_v = |v: ValueId| ValueId(v.0 + val_base);

        let entry_id = mem_sam.blocks[0].id;
        let entry_is_loop_target = mem_sam
            .blocks
            .iter()
            .any(|b| b.terminator.successors().contains(&entry_id));

        let mut bb_base = blocks.len() as u32;
        let case_entry_id = BlockId(bb_base);
        if entry_is_loop_target {
            bb_base += 1;
        }
        let mut bb_map = FxHashMap::default();
        for (bi, b) in mem_sam.blocks.iter().enumerate() {
            bb_map.insert(b.id, BlockId(bb_base + bi as u32));
        }
        switch_cases.push((slot_id as i32, case_entry_id));

        let mut param_copies = Vec::new();
        for (bi, cblk) in mem_sam.blocks.iter().enumerate() {
            let mut insns = Vec::with_capacity(cblk.insns.len());
            for stmt in &cblk.insns {
                match &stmt.insn {
                    IrInsn::Param {
                        dst,
                        slot_offset,
                        ty,
                    } => {
                        if let Some(&shared_v) = shared_param_by_slot.get(slot_offset) {
                            let cp = Stmt {
                                line: stmt.line,
                                insn: IrInsn::Copy {
                                    dst: remap_v(*dst),
                                    src: shared_v,
                                    kind: ty.reg_kind(),
                                },
                            };
                            if bi == 0 && entry_is_loop_target {
                                param_copies.push(cp);
                            } else {
                                insns.push(cp);
                            }
                        }
                    }
                    IrInsn::GetField {
                        dst,
                        object,
                        owner,
                        name,
                        descriptor,
                        kind,
                    } if owner == &member.name => {
                        let (canon_name, canon_desc, orig_desc) =
                            &field_remap[&(name.as_str(), descriptor.as_str())];
                        if canon_desc != orig_desc {
                            let raw_v = alloc_ir_val(
                                IrType::Ref("Ljava/lang/Object;".to_owned()),
                                &mut sam_types,
                            );
                            insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::GetField {
                                    dst: raw_v,
                                    object: remap_v(*object),
                                    owner: group_name.to_owned(),
                                    name: canon_name.clone(),
                                    descriptor: canon_desc.clone(),
                                    kind: RegKind::Ref,
                                },
                            });
                            insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::CheckCast {
                                    dst: remap_v(*dst),
                                    value: raw_v,
                                    type_desc: orig_desc.clone(),
                                },
                            });
                        } else {
                            insns.push(Stmt {
                                line: stmt.line,
                                insn: IrInsn::GetField {
                                    dst: remap_v(*dst),
                                    object: remap_v(*object),
                                    owner: group_name.to_owned(),
                                    name: canon_name.clone(),
                                    descriptor: canon_desc.clone(),
                                    kind: *kind,
                                },
                            });
                        }
                    }
                    IrInsn::PutField {
                        src,
                        object,
                        owner,
                        name,
                        descriptor,
                        kind,
                    } if owner == &member.name => {
                        let (canon_name, canon_desc, _) =
                            &field_remap[&(name.as_str(), descriptor.as_str())];
                        insns.push(Stmt {
                            line: stmt.line,
                            insn: IrInsn::PutField {
                                src: remap_v(*src),
                                object: remap_v(*object),
                                owner: group_name.to_owned(),
                                name: canon_name.clone(),
                                descriptor: canon_desc.clone(),
                                kind: *kind,
                            },
                        });
                    }
                    other => {
                        let mut cloned = other.clone();
                        if let Some(d) = insn_def_mut_helper(&mut cloned) {
                            *d = remap_v(*d);
                        }
                        visit_insn_uses_mut(&mut cloned, |v| *v = remap_v(*v));
                        insns.push(Stmt {
                            line: stmt.line,
                            insn: cloned,
                        });
                    }
                }
            }
            if bi == 0 && entry_is_loop_target {
                blocks.push(BasicBlock {
                    id: case_entry_id,
                    insns: param_copies,
                    terminator: Terminator::Goto(bb_map[&entry_id]),
                    catch_handlers: Vec::new(),
                });
                param_copies = Vec::new();
            }
            let mut term = cblk.terminator.clone();
            visit_term_uses_mut(&mut term, |v| *v = remap_v(*v));
            super::rewrite_block_targets(&mut term, &bb_map);
            let catch_handlers = cblk
                .catch_handlers
                .iter()
                .map(|ch| {
                    let mut ch2 = ch.clone();
                    if let Some(&nb) = bb_map.get(&ch2.target_bb) {
                        ch2.target_bb = nb;
                    }
                    ch2
                })
                .collect();
            blocks.push(BasicBlock {
                id: bb_map[&cblk.id],
                insns,
                terminator: term,
                catch_handlers,
            });
        }
        remap_lambda_branch_lines(
            &mut blocks[branch_start..],
            &member.name,
            mem_sam,
            &mut next_synth_line,
            &mut sam_mapped_lines,
        );
    }

    let first_target = switch_cases[0].1;
    blocks[0].terminator = if let Some(id_v) = id_val {
        Terminator::Switch {
            value: id_v,
            cases: switch_cases,
            default_bb: first_target,
            line: None,
        }
    } else {
        Terminator::Goto(first_target)
    };

    let sam_has_mapped = !sam_mapped_lines.is_empty();
    let sam_method = IrMethod {
        access_flags: ACC_PUBLIC | ACC_FINAL,
        name: sam_name.to_owned(),
        descriptor: sam_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: sam_mapped_lines,
        blocks,
        value_types: sam_types,
        ins_size: sam_ins_size,
    };
    methods.push(sam_method);

    let mut group_cls = IrClass {
        access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        name: group_name.to_owned(),
        super_name: Some("java/lang/Object".to_owned()),
        interfaces: vec![iface.to_owned()],
        source_file: None,
        signature: None,
        nest_host: None,
        nest_members: Vec::new(),
        enclosing_method: None,
        inner_classes: Vec::new(),
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        fields,
        methods,
    }
    .with_synthesized_members();
    if sam_has_mapped && let Some(sam) = group_cls.methods.last_mut() {
        sam.keep_flags.remove(KeepFlags::SYNTHESIZED);
    }

    (group_cls, member_slots)
}

fn remap_lambda_branch_lines(
    blocks: &mut [BasicBlock],
    member_orig_class: &str,
    src_m: &IrMethod,
    next_synth_line: &mut u32,
    out_mapped: &mut Vec<crate::ir::MappedLineRange>,
) {
    let mut line_remap: FxHashMap<u32, u32> = FxHashMap::default();
    let mut alloc_line = |orig_line: u32| -> u32 {
        if let Some(&mapped) = line_remap.get(&orig_line) {
            return mapped;
        }
        let synth = *next_synth_line;
        *next_synth_line += 1;
        line_remap.insert(orig_line, synth);
        if let Some(existing) = src_m
            .mapped_lines
            .iter()
            .find(|r| r.mapped_start <= orig_line && orig_line <= r.mapped_end)
        {
            let mut frames = existing.frames.clone();
            while frames.len() > 1 && frames.last().is_some_and(|f| f.synthesized) {
                frames.pop();
            }
            out_mapped.push(crate::ir::MappedLineRange {
                mapped_start: synth,
                mapped_end: synth,
                frames,
                outline_callsite: existing.outline_callsite.clone(),
            });
        } else {
            out_mapped.push(crate::ir::MappedLineRange {
                mapped_start: synth,
                mapped_end: synth,
                frames: vec![crate::ir::InlineFrame {
                    orig_class: member_orig_class.to_owned(),
                    orig_method: src_m.name.clone(),
                    orig_descriptor: src_m.descriptor.clone(),
                    orig_line,
                    synthesized: false,
                }],
                outline_callsite: None,
            });
        }
        synth
    };
    for blk in blocks {
        for stmt in &mut blk.insns {
            if let Some(ln) = stmt.line.as_mut() {
                *ln = alloc_line(*ln);
            }
        }
        match &mut blk.terminator {
            Terminator::Return(_, ln)
            | Terminator::Throw(_, ln)
            | Terminator::IfZero { line: ln, .. }
            | Terminator::IfCmp { line: ln, .. }
            | Terminator::Switch { line: ln, .. } => {
                if let Some(l) = ln.as_mut() {
                    *l = alloc_line(*l);
                }
            }
            Terminator::Goto(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_stateful_lambda(
        name: &str,
        fields: Vec<(&str, &str)>,
        ctor_param_order: &[usize],
        read_field_idx: usize,
        int_field_idx: usize,
    ) -> IrClass {
        let mut ctor_desc = String::from("(");
        let mut ctor_types = vec![IrType::Ref(format!("L{name};"))];
        let mut ctor_insns = vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: ValueId(0),
                slot_offset: 0,
                ty: IrType::Ref(format!("L{name};")),
            },
        }];
        let mut slot = 1u16;
        let mut param_ids = Vec::new();
        for &fi in ctor_param_order {
            let desc = fields[fi].1;
            ctor_desc.push_str(desc);
            let ty = IrType::from_descriptor(desc).unwrap();
            let wide = ty.is_wide();
            let pid = ValueId(ctor_types.len() as u32);
            ctor_types.push(ty.clone());
            ctor_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: pid,
                    slot_offset: slot,
                    ty,
                },
            });
            param_ids.push((fi, pid));
            slot += if wide { 2 } else { 1 };
        }
        ctor_desc.push_str(")V");
        ctor_insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: "java/lang/Object".to_owned(),
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                args: vec![ValueId(0)],
            },
        });
        for (fi, pid) in param_ids {
            let (fname, fdesc) = fields[fi];
            let kind = if fdesc.starts_with('L') || fdesc.starts_with('[') {
                RegKind::Ref
            } else {
                RegKind::Prim32
            };
            ctor_insns.push(Stmt {
                line: None,
                insn: IrInsn::PutField {
                    src: pid,
                    object: ValueId(0),
                    owner: name.to_owned(),
                    name: fname.to_owned(),
                    descriptor: fdesc.to_owned(),
                    kind,
                },
            });
        }

        let (rf_name, rf_desc) = fields[read_field_idx];
        let (if_name, if_desc) = fields[int_field_idx];
        let sam_method = IrMethod {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "invoke".to_owned(),
            descriptor: "(Ljava/lang/Object;)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref(format!("L{name};")),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::GetField {
                            dst: ValueId(2),
                            object: ValueId(0),
                            owner: name.to_owned(),
                            name: rf_name.to_owned(),
                            descriptor: rf_desc.to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::GetField {
                            dst: ValueId(3),
                            object: ValueId(0),
                            owner: name.to_owned(),
                            name: if_name.to_owned(),
                            descriptor: if_desc.to_owned(),
                            kind: RegKind::Prim32,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(3)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref(format!("L{name};")),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::from_descriptor(rf_desc).unwrap(),
                IrType::Int,
            ],
            ins_size: 2,
        };

        IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
            name: name.to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: vec!["kotlin/jvm/functions/Function1".to_owned()],
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: fields
                .into_iter()
                .map(|(fname, fdesc)| IrField {
                    access_flags: ACC_PRIVATE | ACC_FINAL | ACC_SYNTHETIC,
                    name: fname.to_owned(),
                    descriptor: fdesc.to_owned(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                })
                .collect(),
            methods: vec![
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
                    name: "<init>".to_owned(),
                    descriptor: ctor_desc,
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: ctor_insns,
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: ctor_types,
                    ins_size: slot,
                },
                sam_method,
            ],
        }
    }

    #[test]
    fn merges_stateful_capturing_lambdas_with_erased_refs_and_reordered_fields() {
        let l0 = mk_stateful_lambda(
            "p/Caller$$ExternalSyntheticLambda0",
            vec![("f0", "Ljava/lang/String;"), ("f1", "I")],
            &[0, 1],
            0,
            1,
        );
        let l1 = mk_stateful_lambda(
            "p/Caller$$ExternalSyntheticLambda1",
            vec![("a", "I"), ("b", "Ljava/lang/CharSequence;")],
            &[0, 1],
            1,
            0,
        );
        let l2 = mk_stateful_lambda(
            "p/Caller$$ExternalSyntheticLambda2",
            vec![("refF", "Ljava/util/List;"), ("cnt", "I")],
            &[1, 0], // reversed param order relative to field order!
            0,
            1,
        );
        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Caller".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Ljava/lang/String;I)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/Caller$$ExternalSyntheticLambda2;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Caller$$ExternalSyntheticLambda2".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(ILjava/util/List;)V".to_owned(),
                                args: vec![ValueId(2), ValueId(1), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(3)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Caller$$ExternalSyntheticLambda2".to_owned(),
                                name: "invoke".to_owned(),
                                descriptor: "(Ljava/lang/Object;)I".to_owned(),
                                args: vec![ValueId(2), ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(3)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Lp/Caller$$ExternalSyntheticLambda2;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 2,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller, l0, l1, l2],
        };
        dedup_and_merge_stateless_lambdas(&mut prog);

        assert_eq!(prog.classes.len(), 2, "3 stateful lambdas must merge into 1 group");
        let group = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$StatefulLambdaGroup$"))
            .expect("expected StatefulLambdaGroup");
        assert_eq!(group.fields.len(), 3); // $id, f$0(I), f$1(Object)
        let group_sam = group.methods.iter().find(|m| m.name == "invoke").unwrap();
        assert!(matches!(group_sam.blocks[0].terminator, Terminator::Switch { .. }));
        // Merged SAM must insert CheckCast for erased String / CharSequence / List capture reads.
        let checkcast_count = group_sam
            .blocks
            .iter()
            .flat_map(|b| b.insns.iter())
            .filter(|s| matches!(s.insn, IrInsn::CheckCast { .. }))
            .count();
        assert_eq!(checkcast_count, 3);

        // Caller's <init> call should now pass (this, ConstInt(2), I, String).
        let caller_m = &prog.classes[0].methods[0];
        let ctor_call = caller_m.blocks[0]
            .insns
            .iter()
            .find_map(|s| match &s.insn {
                IrInsn::Invoke { owner, name, descriptor, args, .. } if name == "<init>" => {
                    Some((owner, descriptor, args))
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(ctor_call.0, &group.name);
        assert_eq!(ctor_call.1, "(IILjava/lang/Object;)V");
        assert_eq!(ctor_call.2.len(), 4);
        assert_eq!(ctor_call.2[2], ValueId(1)); // I slot first (f$0)
        assert_eq!(ctor_call.2[3], ValueId(0)); // Object slot second (f$1)
    }

    #[test]
    fn merges_kotlin_stateless_singleton_lambdas() {
        let mk_singleton = |name: &str, ret_val: i32| {
            let desc = format!("L{name};");
            let ty = IrType::Ref(desc.clone());
            IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: name.to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["kotlin/jvm/functions/Function0".to_owned()],
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: vec![IrField {
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL,
                    name: "INSTANCE".to_owned(),
                    descriptor: desc.clone(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                }],
                methods: vec![
                    IrMethod {
                        access_flags: 0,
                        name: "<init>".to_owned(),
                        descriptor: "()V".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: ty.clone(),
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Invoke {
                                        dst: None,
                                        kind: DexInvokeKind::Direct,
                                        owner: "java/lang/Object".to_owned(),
                                        name: "<init>".to_owned(),
                                        descriptor: "()V".to_owned(),
                                        args: vec![ValueId(0)],
                                    },
                                },
                            ],
                            terminator: Terminator::Return(None, None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![ty.clone()],
                        ins_size: 1,
                    },
                    IrMethod {
                        access_flags: ACC_STATIC,
                        name: "<clinit>".to_owned(),
                        descriptor: "()V".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: None,
                                    insn: IrInsn::NewInstance {
                                        dst: ValueId(0),
                                        class_desc: desc.clone(),
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Invoke {
                                        dst: None,
                                        kind: DexInvokeKind::Direct,
                                        owner: name.to_owned(),
                                        name: "<init>".to_owned(),
                                        descriptor: "()V".to_owned(),
                                        args: vec![ValueId(0)],
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::PutStatic {
                                        src: ValueId(0),
                                        owner: name.to_owned(),
                                        name: "INSTANCE".to_owned(),
                                        descriptor: desc.clone(),
                                        kind: RegKind::Ref,
                                    },
                                },
                            ],
                            terminator: Terminator::Return(None, None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![ty.clone()],
                        ins_size: 0,
                    },
                    IrMethod {
                        access_flags: ACC_PUBLIC | ACC_FINAL,
                        name: "invoke".to_owned(),
                        descriptor: "()Ljava/lang/Object;".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: ty.clone(),
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::ConstInt {
                                        dst: ValueId(1),
                                        value: ret_val,
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Invoke {
                                        dst: Some(ValueId(2)),
                                        kind: DexInvokeKind::Static,
                                        owner: "java/lang/Integer".to_owned(),
                                        name: "valueOf".to_owned(),
                                        descriptor: "(I)Ljava/lang/Integer;".to_owned(),
                                        args: vec![ValueId(1)],
                                    },
                                },
                            ],
                            terminator: Terminator::Return(Some(ValueId(2)), None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![ty, IrType::Int, IrType::Ref("Ljava/lang/Integer;".to_owned())],
                        ins_size: 1,
                    },
                ],
            }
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
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "go".to_owned(),
                descriptor: "()Ljava/lang/Object;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::GetStatic {
                                dst: ValueId(0),
                                owner: "p/ComposableSingletons$A$1".to_owned(),
                                name: "INSTANCE".to_owned(),
                                descriptor: "Lp/ComposableSingletons$A$1;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/ComposableSingletons$A$1".to_owned(),
                                name: "invoke".to_owned(),
                                descriptor: "()Ljava/lang/Object;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetStatic {
                                dst: ValueId(2),
                                owner: "p/ComposableSingletons$B$1".to_owned(),
                                name: "INSTANCE".to_owned(),
                                descriptor: "Lp/ComposableSingletons$B$1;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/ComposableSingletons$A$1;".to_owned()),
                    IrType::Ref("Ljava/lang/Object;".to_owned()),
                    IrType::Ref("Lp/ComposableSingletons$B$1;".to_owned()),
                ],
                ins_size: 0,
            }],
        };
        let _ = &mut caller;

        let mut prog = IrProgram {
            classes: vec![
                caller,
                mk_singleton("p/ComposableSingletons$A$1", 10),
                mk_singleton("p/ComposableSingletons$B$1", 20),
            ],
        };
        dedup_and_merge_stateless_lambdas(&mut prog);

        assert_eq!(prog.classes.len(), 2, "two Kotlin stateless singletons must merge into 1 LambdaGroup");
        let group = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$LambdaGroup$"))
            .expect("expected LambdaGroup");
        let caller_insns = &prog.classes[0].methods[0].blocks[0].insns;
        assert!(caller_insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::GetStatic { owner, name, .. } if owner == &group.name && name == "INSTANCE$0"
        )));
        assert!(caller_insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke { kind: DexInvokeKind::Virtual, owner, name, .. }
                if owner == &group.name && name == "invoke"
        )));
    }

    #[test]
    fn rewrites_nested_stateless_lambda_instance_ref_inside_merged_lambda_group() {
        let mk_synth = |name: &str, body_insns: Vec<Stmt>, ret_v: ValueId, extra_types: Vec<IrType>| {
            let desc = format!("L{name};");
            let ty = IrType::Ref(desc.clone());
            let mut vtypes = vec![ty.clone()];
            vtypes.extend(extra_types);
            let mut sam_insns = vec![Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(0),
                    slot_offset: 0,
                    ty: ty.clone(),
                },
            }];
            sam_insns.extend(body_insns);
            IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
                name: name.to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["kotlin/jvm/functions/Function0".to_owned()],
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: vec![IrField {
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
                    name: "INSTANCE".to_owned(),
                    descriptor: desc.clone(),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                }],
                methods: vec![
                    IrMethod {
                        access_flags: ACC_PUBLIC,
                        name: "<init>".to_owned(),
                        descriptor: "()V".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: ty.clone(),
                                },
                            }],
                            terminator: Terminator::Return(None, None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![ty],
                        ins_size: 1,
                    },
                    IrMethod {
                        access_flags: ACC_PUBLIC,
                        name: "invoke".to_owned(),
                        descriptor: "()Ljava/lang/Object;".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: sam_insns,
                            terminator: Terminator::Return(Some(ret_v), None),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vtypes,
                        ins_size: 1,
                    },
                ],
            }
        };

        // Lambda B returns null; Lambda A's SAM reads Lambda B's INSTANCE and invokes it!
        let lambda_b = mk_synth(
            "p/Host$$ExternalSyntheticLambda1",
            vec![Stmt {
                line: None,
                insn: IrInsn::ConstNull { dst: ValueId(1) },
            }],
            ValueId(1),
            vec![IrType::Null],
        );
        let lambda_a = mk_synth(
            "p/Host$$ExternalSyntheticLambda0",
            vec![
                Stmt {
                    line: None,
                    insn: IrInsn::GetStatic {
                        dst: ValueId(1),
                        owner: "p/Host$$ExternalSyntheticLambda1".to_owned(),
                        name: "INSTANCE".to_owned(),
                        descriptor: "Lp/Host$$ExternalSyntheticLambda1;".to_owned(),
                        kind: RegKind::Ref,
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(ValueId(2)),
                        kind: DexInvokeKind::Interface,
                        owner: "kotlin/jvm/functions/Function0".to_owned(),
                        name: "invoke".to_owned(),
                        descriptor: "()Ljava/lang/Object;".to_owned(),
                        args: vec![ValueId(1)],
                    },
                },
            ],
            ValueId(2),
            vec![
                IrType::Ref("Lp/Host$$ExternalSyntheticLambda1;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
            ],
        );

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Host".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "()Ljava/lang/Object;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::GetStatic {
                            dst: ValueId(0),
                            owner: "p/Host$$ExternalSyntheticLambda0".to_owned(),
                            name: "INSTANCE".to_owned(),
                            descriptor: "Lp/Host$$ExternalSyntheticLambda0;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lp/Host$$ExternalSyntheticLambda0;".to_owned())],
                ins_size: 0,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller, lambda_a, lambda_b],
        };
        dedup_and_merge_stateless_lambdas(&mut prog);

        assert_eq!(prog.classes.len(), 2);
        let group = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$LambdaGroup$"))
            .expect("expected LambdaGroup");
        let group_sam = group.methods.iter().find(|m| m.name == "invoke").unwrap();
        for blk in &group_sam.blocks {
            for s in &blk.insns {
                if let IrInsn::GetStatic { owner, name, .. } = &s.insn {
                    assert_ne!(
                        owner, "p/Host$$ExternalSyntheticLambda1",
                        "dangling reference to merged lambda B inside LambdaGroup!"
                    );
                    assert_eq!(owner, &group.name);
                    assert!(name.starts_with("INSTANCE$"));
                }
            }
        }
    }

    #[test]
    fn merges_stateful_lambdas_with_nearby_capture_shapes_via_multi_ctor() {
        // Lambda A captures `(String)` (1 field), Lambda B captures `(int, String)` (2 fields).
        // Pool max = 2 fields (`f$0: I`, `f$1: Ljava/lang/Object;`), slack = 2 - 1 = 1 <= 2.
        let la = mk_stateful_lambda(
            "p/Mix$$ExternalSyntheticLambda0",
            vec![("s", "Ljava/lang/String;")],
            &[0],
            0,
            0,
        );
        // Patch SAM of `la` to only read String field `s` and return 1.
        let mut la = la;
        la.methods[1].blocks[0].insns.pop();
        la.methods[1].blocks[0].insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: ValueId(3),
                value: 1,
            },
        });

        let lb = mk_stateful_lambda(
            "p/Mix$$ExternalSyntheticLambda1",
            vec![("k", "I"), ("s", "Ljava/lang/CharSequence;")],
            &[0, 1],
            1,
            0,
        );

        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Mix".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Ljava/lang/String;I)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/Mix$$ExternalSyntheticLambda0;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Mix$$ExternalSyntheticLambda0".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(2), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(3),
                                class_desc: "Lp/Mix$$ExternalSyntheticLambda1;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Mix$$ExternalSyntheticLambda1".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(ILjava/lang/CharSequence;)V".to_owned(),
                                args: vec![ValueId(3), ValueId(1), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Mix$$ExternalSyntheticLambda1".to_owned(),
                                name: "invoke".to_owned(),
                                descriptor: "(Ljava/lang/Object;)I".to_owned(),
                                args: vec![ValueId(3), ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(4)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Lp/Mix$$ExternalSyntheticLambda0;".to_owned()),
                    IrType::Ref("Lp/Mix$$ExternalSyntheticLambda1;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 2,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller, la, lb],
        };
        dedup_and_merge_stateless_lambdas(&mut prog);

        assert_eq!(prog.classes.len(), 2, "nearby capture lambdas must merge via multi-ctor group");
        let group = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$StatefulLambdaGroup$"))
            .expect("missing StatefulLambdaGroup");
        // Pool fields must be non-final since overloaded ctors only populate subsets.
        let pool_fields: Vec<_> = group.fields.iter().filter(|f| f.name.starts_with("f$")).collect();
        assert_eq!(pool_fields.len(), 2);
        assert!(pool_fields.iter().all(|f| (f.access_flags & ACC_FINAL) == 0));

        let init_descs: Vec<&str> = group
            .methods
            .iter()
            .filter(|m| m.name == "<init>")
            .map(|m| m.descriptor.as_str())
            .collect();
        assert_eq!(init_descs, vec!["(IILjava/lang/Object;)V", "(ILjava/lang/Object;)V"]);

        let run_insns = &prog.classes[0].methods[0].blocks[0].insns;
        assert!(run_insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                ..
            } if owner == &group.name && name == "<init>" && descriptor == "(ILjava/lang/Object;)V"
        )));
        assert!(run_insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                owner,
                name,
                descriptor,
                ..
            } if owner == &group.name && name == "<init>" && descriptor == "(IILjava/lang/Object;)V"
        )));
    }

    #[test]
    fn merges_stateful_lambdas_with_identical_body_into_shared_slot_without_switch() {
        let la = mk_stateful_lambda(
            "p/Id$$ExternalSyntheticLambda0",
            vec![("arg$1", "Ljava/lang/String;")],
            &[0],
            0,
            0,
        );
        let lb = mk_stateful_lambda(
            "p/Id$$ExternalSyntheticLambda1",
            vec![("cap$0", "Ljava/lang/String;")],
            &[0],
            0,
            0,
        );
        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/IdCaller".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Ljava/lang/String;)I".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(1),
                                class_desc: "Lp/Id$$ExternalSyntheticLambda0;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Id$$ExternalSyntheticLambda0".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(1), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Lp/Id$$ExternalSyntheticLambda1;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "p/Id$$ExternalSyntheticLambda1".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(2), ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Lp/Id$$ExternalSyntheticLambda0;".to_owned()),
                    IrType::Ref("Lp/Id$$ExternalSyntheticLambda1;".to_owned()),
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![caller, la, lb],
        };
        dedup_and_merge_stateless_lambdas(&mut prog);

        assert_eq!(prog.classes.len(), 2);
        let group = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$StatefulLambdaGroup$"))
            .unwrap();
        let sam = group.methods.iter().find(|m| m.name == "invoke").unwrap();
        assert!(
            sam.blocks.iter().all(|b| !matches!(b.terminator, Terminator::Switch { .. })),
            "identical stateful lambda bodies must share slot 0 without Switch: {:?}",
            sam.blocks
        );
        // Both call sites must pass slot_id = 0!
        let init_id_consts: Vec<i32> = prog.classes[0].methods[0].blocks[0]
            .insns
            .iter()
            .filter_map(|s| match s.insn {
                IrInsn::ConstInt { value, .. } => Some(value),
                _ => None,
            })
            .collect();
        assert_eq!(init_id_consts, vec![0, 0]);
    }
}
