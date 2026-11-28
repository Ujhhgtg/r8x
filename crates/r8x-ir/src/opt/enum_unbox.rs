//! Inter-procedural Enum Unboxing: converts eligible unkept `enum` types with contiguous 0-based
//! ordinals and constant instance fields into 1-based `int`s (`null -> 0`, `ordinal i -> i + 1`)
//! backed by `$r8x$EnumUnboxingSharedUtility` and `$r8x$EnumUnboxingLocalUtility$N` helpers.

use super::{
    ACC_ANNOTATION, ACC_FINAL, ACC_INTERFACE, ACC_NATIVE, ACC_PUBLIC, ACC_STATIC,
    ACC_SYNCHRONIZED, ACC_SYNTHETIC, alloc_ir_val, const_value_to_insn, count_value_uses,
    descriptor_to_internal_opt,
};
use crate::ir::{
    ArrayElemKind, BasicBlock, BlockId, CmpCond, ConstValue, DexInvokeKind, ExternalHierarchy,
    IrClass, IrInsn, IrMethod, IrProgram, IrType, PrimKind, RegKind, Stmt, Terminator, ValueId,
    parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::collections::VecDeque;

const ACC_ENUM: u16 = 0x4000;
const LOCAL_UTIL_CHUNK_SIZE: usize = 64;
const SHARED_UTIL_NAME: &str = "$r8x$EnumUnboxingSharedUtility";

#[derive(Clone, Debug)]
enum FieldInitConst {
    Val(ConstValue),
    Null,
}

impl FieldInitConst {
    fn to_insn(&self, dst: ValueId, desc: &str) -> Option<IrInsn> {
        match self {
            Self::Null => Some(IrInsn::ConstNull { dst }),
            Self::Val(cv) => const_value_to_insn(dst, cv, desc),
        }
    }
}

#[derive(Clone, Debug)]
struct EnumConstantInfo {
    field_name: String,
    runtime_name: String,
    ordinal: i32,
    field_values: FxHashMap<String, FieldInitConst>,
}

#[derive(Clone, Debug)]
struct CandidateEnum {
    name: String,
    desc: String,
    arr_desc: String,
    /// Ordered by ordinal `0..k`.
    constants: Vec<EnumConstantInfo>,
    const_field_to_ord: FxHashMap<String, i32>,
    instance_fields: FxHashMap<String, String>, // field_name -> descriptor
    getters: FxHashMap<(String, String), String>, // (method_name, method_desc) -> field_name
    boilerplate_methods: FxHashSet<usize>,
}

#[derive(Default, Clone)]
struct SharedUsage {
    ordinal: bool,
    hash_code: bool,
    compare_to: bool,
    equals: bool,
    are_equal: bool,
    check_not_null: bool,
    check_not_null_msg: bool,
    values: bool,
}

#[derive(Default, Clone)]
struct LocalUsage {
    name: bool,
    name_or_null: bool,
    value_of: bool,
    fields: FxHashSet<String>,
}

struct EnumScanDelta {
    disqualified: Vec<usize>,
    shared: SharedUsage,
    local: FxHashMap<usize, LocalUsage>,
}

impl EnumScanDelta {
    fn new() -> Self {
        Self {
            disqualified: Vec::new(),
            shared: SharedUsage::default(),
            local: FxHashMap::default(),
        }
    }

    fn merge(&mut self, other: Self) {
        self.disqualified.extend(other.disqualified);
        self.shared.ordinal |= other.shared.ordinal;
        self.shared.hash_code |= other.shared.hash_code;
        self.shared.compare_to |= other.shared.compare_to;
        self.shared.equals |= other.shared.equals;
        self.shared.are_equal |= other.shared.are_equal;
        self.shared.check_not_null |= other.shared.check_not_null;
        self.shared.check_not_null_msg |= other.shared.check_not_null_msg;
        self.shared.values |= other.shared.values;
        for (ei, lu) in other.local {
            let entry = self.local.entry(ei).or_default();
            entry.name |= lu.name;
            entry.name_or_null |= lu.name_or_null;
            entry.value_of |= lu.value_of;
            entry.fields.extend(lu.fields);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TypeEnumTag {
    None,
    Val(usize),
    Arr(usize),
    Null,
}

struct ActiveUnboxed<'a> {
    candidates: &'a [CandidateEnum],
    desc_to_val: FxHashMap<&'a str, usize>,
    desc_to_arr: FxHashMap<&'a str, usize>,
    name_to_idx: FxHashMap<&'a str, usize>,
    alive: Vec<bool>,
    shared_util_name: String,
    local_util_names: Vec<String>,
}

impl<'a> ActiveUnboxed<'a> {
    fn classify_ir_type(&self, ty: &IrType) -> TypeEnumTag {
        match ty {
            IrType::Null => TypeEnumTag::Null,
            IrType::Ref(d) => self.classify_desc(d),
            _ => TypeEnumTag::None,
        }
    }

    fn classify_desc(&self, desc: &str) -> TypeEnumTag {
        if let Some(&ei) = self.desc_to_val.get(desc)
            && self.alive[ei]
        {
            TypeEnumTag::Val(ei)
        } else if let Some(&ei) = self.desc_to_arr.get(desc)
            && self.alive[ei]
        {
            TypeEnumTag::Arr(ei)
        } else {
            TypeEnumTag::None
        }
    }

    fn mentions_any_alive(&self, desc: &str) -> Option<usize> {
        let bare = desc.trim_start_matches('[');
        if let Some(&ei) = self.desc_to_val.get(bare)
            && self.alive[ei]
        {
            Some(ei)
        } else {
            None
        }
    }

    fn local_util_for(&self, ei: usize) -> &str {
        &self.local_util_names[ei / LOCAL_UTIL_CHUNK_SIZE]
    }
}

/// Unbox eligible unkept enum classes to 1-based `int`s and emit minimal helper utilities.
pub fn unbox_enums(program: &mut IrProgram, ext: &ExternalHierarchy) {
    if program.classes.is_empty() {
        return;
    }

    let mut subclasses: FxHashSet<&str> = FxHashSet::default();
    for cls in &program.classes {
        if let Some(sup) = &cls.super_name {
            subclasses.insert(sup.as_str());
        }
    }

    let mut candidates = Vec::new();
    for cls in &program.classes {
        if let Some(cand) = analyze_enum_candidate(cls, subclasses.contains(cls.name.as_str())) {
            candidates.push(cand);
        }
    }
    if candidates.is_empty() {
        return;
    }

    candidates.sort_by(|a, b| a.name.cmp(&b.name));

    let mut program_classes: FxHashSet<String> = FxHashSet::default();
    for cls in &program.classes {
        program_classes.insert(cls.name.clone());
    }

    let desc_to_val: FxHashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.desc.as_str(), i))
        .collect();
    let desc_to_arr: FxHashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.arr_desc.as_str(), i))
        .collect();
    let name_to_idx: FxHashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    let shared_util_name = pick_unique_util_name(&program_classes, SHARED_UTIL_NAME);
    let num_chunks = candidates.len().div_ceil(LOCAL_UTIL_CHUNK_SIZE);
    let mut local_util_names = Vec::with_capacity(num_chunks);
    for chunk_i in 0..num_chunks {
        let base = format!("$r8x$EnumUnboxingLocalUtility${chunk_i}");
        local_util_names.push(pick_unique_util_name(&program_classes, &base));
    }

    let mut alive = vec![true; candidates.len()];

    // Whole-program soundness scan across all non-boilerplate members.
    let active_for_scan = ActiveUnboxed {
        candidates: &candidates,
        desc_to_val: desc_to_val.clone(),
        desc_to_arr: desc_to_arr.clone(),
        name_to_idx: name_to_idx.clone(),
        alive: alive.clone(),
        shared_util_name: shared_util_name.clone(),
        local_util_names: local_util_names.clone(),
    };
    let delta = scan_program_soundness(program, &active_for_scan, &program_classes);
    for ei in delta.disqualified {
        alive[ei] = false;
    }

    // Iterative signature-collision resolution (same-class and across class/interface hierarchy).
    resolve_signature_collisions(program, ext, &desc_to_val, &desc_to_arr, &name_to_idx, &mut alive);

    if !alive.iter().any(|&a| a) {
        return;
    }

    let active = ActiveUnboxed {
        candidates: &candidates,
        desc_to_val,
        desc_to_arr,
        name_to_idx,
        alive,
        shared_util_name,
        local_util_names,
    };

    // Re-collect helper usage strictly for surviving unboxed enums.
    let usage = scan_program_soundness(program, &active, &program_classes);
    debug_assert!(
        usage.disqualified.is_empty(),
        "surviving unboxed enums should have zero disqualifications on second pass"
    );

    let removed_classes: FxHashSet<String> = candidates
        .iter()
        .enumerate()
        .filter(|(ei, _)| active.alive[*ei])
        .map(|(_, c)| c.name.clone())
        .collect();

    let mut shared_profile = KeepFlags::empty();
    let mut local_profiles = vec![KeepFlags::empty(); candidates.len()];
    for cls in &program.classes {
        if let Some(&ei) = active.name_to_idx.get(cls.name.as_str())
            && active.alive[ei]
        {
            let mut flags = cls.keep_flags & KeepFlags::ART_PROFILE;
            for m in &cls.methods {
                if m.keep_flags.intersects(KeepFlags::ART_HSP) {
                    flags |= KeepFlags::ART_PROFILE | (m.keep_flags & KeepFlags::ART_METHOD_FLAGS);
                }
            }
            if !flags.is_empty() {
                local_profiles[ei] |= flags;
                shared_profile |= flags;
            }
        }
    }

    // Remove unboxed enum classes.
    program.classes.retain(|c| !removed_classes.contains(&c.name));

    // Rewrite remaining classes and methods in parallel.
    program.classes.par_iter_mut().for_each(|cls| {
        rewrite_class(cls, &active, &removed_classes);
    });

    // Emit utility classes (only referenced helpers).
    let utilities = build_utility_classes(
        &active,
        &usage.shared,
        &usage.local,
        shared_profile,
        &local_profiles,
    );
    program.classes.extend(utilities);
}

fn pick_unique_util_name(existing: &FxHashSet<String>, base: &str) -> String {
    if !existing.contains(base) {
        return base.to_owned();
    }
    let mut seq = 0usize;
    loop {
        let cand = format!("{base}_{seq}");
        if !existing.contains(&cand) {
            return cand;
        }
        seq += 1;
    }
}

fn analyze_enum_candidate(
    cls: &IrClass,
    has_subclass: bool,
) -> Option<CandidateEnum> {
    if (cls.access_flags & ACC_ENUM) == 0 || has_subclass {
        return None;
    }
    if (cls.access_flags & (ACC_INTERFACE | ACC_ANNOTATION)) != 0 {
        return None;
    }
    if cls.super_name.as_deref() != Some("java/lang/Enum") || !cls.interfaces.is_empty() {
        return None;
    }
    if cls
        .keep_flags
        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
    {
        return None;
    }
    if !annotations_safe_for_unbox(&cls.annotations) {
        return None;
    }

    let enum_desc = format!("L{};", cls.name);
    let arr_desc = format!("[{enum_desc}");

    let mut const_fields: FxHashSet<String> = FxHashSet::default();
    let mut values_field: Option<String> = None;
    let mut entries_field: Option<String> = None;
    let mut instance_fields: FxHashMap<String, String> = FxHashMap::default();

    for f in &cls.fields {
        if f.keep_flags
            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
            || !annotations_safe_for_unbox(&f.annotations)
        {
            return None;
        }
        if (f.access_flags & ACC_STATIC) != 0 {
            if (f.access_flags & (ACC_FINAL | ACC_ENUM)) == (ACC_FINAL | ACC_ENUM)
                && f.descriptor == enum_desc
            {
                const_fields.insert(f.name.clone());
            } else if f.descriptor == arr_desc && values_field.is_none() {
                values_field = Some(f.name.clone());
            } else if f.descriptor == "Lkotlin/enums/EnumEntries;" && entries_field.is_none() {
                entries_field = Some(f.name.clone());
            } else {
                return None;
            }
        } else {
            if (f.access_flags & ACC_FINAL) == 0 || !is_supported_instance_field_desc(&f.descriptor) {
                return None;
            }
            instance_fields.insert(f.name.clone(), f.descriptor.clone());
        }
    }

    if const_fields.is_empty() {
        return None;
    }

    let mut clinit_m: Option<&IrMethod> = None;
    let mut init_m: Option<&IrMethod> = None;
    let mut values_helper_m: Option<&IrMethod> = None;
    let mut getters: FxHashMap<(String, String), String> = FxHashMap::default();
    let mut boilerplate_methods = FxHashSet::default();

    for (mi, m) in cls.methods.iter().enumerate() {
        if (m.access_flags & (ACC_NATIVE | ACC_SYNCHRONIZED)) != 0 {
            return None;
        }
        if m.name == "<clinit>" && m.descriptor == "()V" {
            if clinit_m.is_some()
                || m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                return None;
            }
            clinit_m = Some(m);
            boilerplate_methods.insert(mi);
        } else if m.name == "<init>" {
            if init_m.is_some()
                || m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            {
                return None;
            }
            init_m = Some(m);
            boilerplate_methods.insert(mi);
        } else if m.name == "values" && m.descriptor == format!("(){arr_desc}") {
            // `-keepclassmembers enum *` marks values() KEPT_ROOT | PIN_NAME; allow that.
            boilerplate_methods.insert(mi);
        } else if m.name == "valueOf" && m.descriptor == format!("(Ljava/lang/String;){enum_desc}")
        {
            boilerplate_methods.insert(mi);
        } else if m.name == "$values"
            && m.descriptor == format!("(){arr_desc}")
            && (m.access_flags & ACC_STATIC) != 0
            && !m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        {
            values_helper_m = Some(m);
            boilerplate_methods.insert(mi);
        } else if m.name == "getEntries"
            && m.descriptor == "()Lkotlin/enums/EnumEntries;"
            && (m.access_flags & ACC_STATIC) != 0
            && !m.keep_flags.intersects(
                KeepFlags::KEPT_ROOT
                    | KeepFlags::PIN_NAME
                    | KeepFlags::PIN_DESCRIPTOR
                    | KeepFlags::NO_INLINE,
            )
            && verify_get_entries_helper(&cls.name, entries_field.as_deref(), m)
        {
            boilerplate_methods.insert(mi);
        } else if (m.access_flags & ACC_STATIC) == 0
            && !m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            && let Some(field_name) = match_trivial_getter(&cls.name, m, &instance_fields)
        {
            getters.insert((m.name.clone(), m.descriptor.clone()), field_name);
            boilerplate_methods.insert(mi);
        } else {
            return None;
        }
    }

    let clinit = clinit_m?;
    let init = init_m?;
    let init_plan = analyze_enum_init(&cls.name, init, &instance_fields)?;

    if let Some(vh) = values_helper_m
        && !verify_values_helper(&cls.name, &enum_desc, &arr_desc, vh, &const_fields)
    {
        return None;
    }

    let constants = analyze_enum_clinit(
        &cls.name,
        &enum_desc,
        &arr_desc,
        clinit,
        &init_plan,
        &const_fields,
        values_field.as_deref(),
        entries_field.as_deref(),
        values_helper_m.is_some(),
    )?;

    let mut const_field_to_ord = FxHashMap::default();
    for c in &constants {
        const_field_to_ord.insert(c.field_name.clone(), c.ordinal);
    }

    Some(CandidateEnum {
        name: cls.name.clone(),
        desc: enum_desc,
        arr_desc,
        constants,
        const_field_to_ord,
        instance_fields,
        getters,
        boilerplate_methods,
    })
}

fn annotations_safe_for_unbox(anns: &[r8x_classfile::RawAnnotation]) -> bool {
    anns.iter().all(|a| {
        if a.visibility != r8x_classfile::AnnotationVisibility::Runtime {
            return true;
        }
        let bare = a
            .descriptor
            .strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(&a.descriptor);
        bare == "kotlin/Metadata" || bare.starts_with("dalvik/annotation/")
    })
}

fn linear_single_path_insns(m: &IrMethod) -> Option<(Vec<&Stmt>, &Terminator)> {
    if m.blocks.is_empty() {
        return None;
    }
    let id_contiguous = m
        .blocks
        .iter()
        .enumerate()
        .all(|(i, b)| b.id.0 as usize == i);
    let block_map: FxHashMap<BlockId, usize> = if id_contiguous {
        FxHashMap::default()
    } else {
        m.blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect()
    };

    let mut cur_idx = if id_contiguous {
        0usize
    } else {
        *block_map.get(&BlockId(0))?
    };
    let mut visited = vec![false; m.blocks.len()];
    let mut stmts = Vec::new();
    loop {
        if visited[cur_idx] {
            return None;
        }
        visited[cur_idx] = true;
        let blk = &m.blocks[cur_idx];
        if !blk.catch_handlers.is_empty() {
            return None;
        }
        stmts.extend(blk.insns.iter());
        match &blk.terminator {
            Terminator::Goto(next) => {
                cur_idx = if id_contiguous {
                    let ni = next.0 as usize;
                    if ni >= m.blocks.len() {
                        return None;
                    }
                    ni
                } else {
                    *block_map.get(next)?
                };
            }
            other => return Some((stmts, other)),
        }
    }
}

fn is_supported_instance_field_desc(desc: &str) -> bool {
    matches!(
        desc,
        "Z" | "B" | "C" | "S" | "I" | "F" | "J" | "D" | "Ljava/lang/String;"
    )
}

fn match_trivial_getter(
    owner: &str,
    m: &IrMethod,
    instance_fields: &FxHashMap<String, String>,
) -> Option<String> {
    let (insns, term) = linear_single_path_insns(m)?;
    let (params, ret) = parse_method_descriptor(&m.descriptor)?;
    if !params.is_empty() {
        return None;
    }
    let Terminator::Return(Some(ret_v), _) = term else {
        return None;
    };
    let mut this_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut field_vals: FxHashMap<ValueId, String> = FxHashMap::default();
    for stmt in insns {
        match &stmt.insn {
            IrInsn::Param {
                dst, slot_offset: 0, ..
            } => {
                this_vals.insert(*dst);
            }
            IrInsn::Copy { dst, src, .. } => {
                if this_vals.contains(src) {
                    this_vals.insert(*dst);
                } else if let Some(f) = field_vals.get(src).cloned() {
                    field_vals.insert(*dst, f);
                } else {
                    return None;
                }
            }
            IrInsn::GetField {
                dst,
                object,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner && this_vals.contains(object) => {
                if instance_fields.get(name.as_str()).map(String::as_str) != Some(descriptor.as_str())
                    || ret != descriptor
                {
                    return None;
                }
                field_vals.insert(*dst, name.clone());
            }
            _ => return None,
        }
    }
    field_vals.get(ret_v).cloned()
}

struct EnumInitPlan {
    ctor_descriptor: String,
    extra_param_fields: Vec<(usize, String)>, // (ctor_arg_idx including 0=this,1=name,2=ord -> field_name)
    const_fields: FxHashMap<String, FieldInitConst>,
}

fn analyze_enum_init(
    owner: &str,
    m: &IrMethod,
    instance_fields: &FxHashMap<String, String>,
) -> Option<EnumInitPlan> {
    let (insns, term) = linear_single_path_insns(m)?;
    if !matches!(term, Terminator::Return(None, _)) {
        return None;
    }
    let (params, ret) = parse_method_descriptor(&m.descriptor)?;
    if ret != "V" || params.len() < 2 || params[0] != "Ljava/lang/String;" || params[1] != "I" {
        return None;
    }

    let mut slot_to_arg_idx: FxHashMap<u16, usize> = FxHashMap::default();
    slot_to_arg_idx.insert(0, 0); // `this`
    let mut cur_slot = 1u16;
    for (pi, &pdesc) in params.iter().enumerate() {
        slot_to_arg_idx.insert(cur_slot, pi + 1);
        cur_slot += if pdesc == "J" || pdesc == "D" { 2 } else { 1 };
    }

    let mut val_to_arg: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut val_to_const: FxHashMap<ValueId, FieldInitConst> = FxHashMap::default();
    let mut called_super = false;
    let mut written_fields: FxHashSet<String> = FxHashSet::default();
    let mut extra_param_fields: Vec<(usize, String)> = Vec::new();
    let mut const_fields: FxHashMap<String, FieldInitConst> = FxHashMap::default();

    for stmt in insns {
        match &stmt.insn {
            IrInsn::Param {
                dst, slot_offset, ..
            } => {
                let &arg_idx = slot_to_arg_idx.get(slot_offset)?;
                val_to_arg.insert(*dst, arg_idx);
            }
            IrInsn::Copy { dst, src, .. } => {
                if let Some(&a) = val_to_arg.get(src) {
                    val_to_arg.insert(*dst, a);
                } else if let Some(c) = val_to_const.get(src).cloned() {
                    val_to_const.insert(*dst, c);
                } else {
                    return None;
                }
            }
            IrInsn::ConstInt { dst, value } => {
                val_to_const.insert(*dst, FieldInitConst::Val(ConstValue::Int(*value)));
            }
            IrInsn::ConstLong { dst, value } => {
                val_to_const.insert(*dst, FieldInitConst::Val(ConstValue::Long(*value)));
            }
            IrInsn::ConstFloat { dst, bits } => {
                val_to_const.insert(*dst, FieldInitConst::Val(ConstValue::Float(*bits)));
            }
            IrInsn::ConstDouble { dst, bits } => {
                val_to_const.insert(*dst, FieldInitConst::Val(ConstValue::Double(*bits)));
            }
            IrInsn::ConstString { dst, value } => {
                val_to_const.insert(
                    *dst,
                    FieldInitConst::Val(ConstValue::String(value.clone())),
                );
            }
            IrInsn::ConstNull { dst } => {
                val_to_const.insert(*dst, FieldInitConst::Null);
            }
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: i_owner,
                name,
                descriptor,
                args,
            } if i_owner == "java/lang/Enum"
                && name == "<init>"
                && descriptor == "(Ljava/lang/String;I)V"
                && args.len() == 3
                && !called_super =>
            {
                if val_to_arg.get(&args[0]) != Some(&0)
                    || val_to_arg.get(&args[1]) != Some(&1)
                    || val_to_arg.get(&args[2]) != Some(&2)
                {
                    return None;
                }
                called_super = true;
            }
            IrInsn::PutField {
                src,
                object,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner && val_to_arg.get(object) == Some(&0) => {
                if instance_fields.get(name.as_str()).map(String::as_str) != Some(descriptor.as_str())
                {
                    return None;
                }
                if !written_fields.insert(name.clone()) {
                    return None;
                }
                if let Some(&arg_idx) = val_to_arg.get(src) {
                    if arg_idx < 3 {
                        return None;
                    }
                    extra_param_fields.push((arg_idx, name.clone()));
                } else if let Some(cv) = val_to_const.get(src).cloned() {
                    const_fields.insert(name.clone(), cv);
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if !called_super || written_fields.len() != instance_fields.len() {
        return None;
    }

    Some(EnumInitPlan {
        ctor_descriptor: m.descriptor.clone(),
        extra_param_fields,
        const_fields,
    })
}

fn verify_values_helper(
    owner: &str,
    enum_desc: &str,
    arr_desc: &str,
    m: &IrMethod,
    const_fields: &FxHashSet<String>,
) -> bool {
    let Some((insns, term)) = linear_single_path_insns(m) else {
        return false;
    };
    let Terminator::Return(Some(ret_v), _) = term else {
        return false;
    };
    let mut arr_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut elem_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut int_vals: FxHashSet<ValueId> = FxHashSet::default();
    for stmt in insns {
        match &stmt.insn {
            IrInsn::ConstInt { dst, .. } => {
                int_vals.insert(*dst);
            }
            IrInsn::Copy { dst, src, .. } => {
                if arr_vals.contains(src) {
                    arr_vals.insert(*dst);
                } else if elem_vals.contains(src) {
                    elem_vals.insert(*dst);
                } else if int_vals.contains(src) {
                    int_vals.insert(*dst);
                } else {
                    return false;
                }
            }
            IrInsn::NewArray {
                dst,
                len,
                array_desc,
            } if array_desc == arr_desc && int_vals.contains(len) => {
                arr_vals.insert(*dst);
            }
            IrInsn::GetStatic {
                dst,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner && descriptor == enum_desc && const_fields.contains(name) => {
                elem_vals.insert(*dst);
            }
            IrInsn::ArrayPut {
                src, array, index, ..
            } if arr_vals.contains(array) && int_vals.contains(index) && elem_vals.contains(src) => {}
            _ => return false,
        }
    }
    arr_vals.contains(ret_v)
}

#[allow(clippy::too_many_arguments)]
fn analyze_enum_clinit(
    owner: &str,
    enum_desc: &str,
    arr_desc: &str,
    m: &IrMethod,
    init_plan: &EnumInitPlan,
    const_fields: &FxHashSet<String>,
    values_field: Option<&str>,
    entries_field: Option<&str>,
    has_values_helper: bool,
) -> Option<Vec<EnumConstantInfo>> {
    let (insns, term) = linear_single_path_insns(m)?;
    if !matches!(term, Terminator::Return(None, _)) {
        return None;
    }

    #[derive(Clone)]
    struct PendingInstance {
        runtime_name: String,
        ordinal: i32,
        field_values: FxHashMap<String, FieldInitConst>,
    }

    #[derive(Clone)]
    enum ClinitVal {
        Const(FieldInitConst),
        UninitEnum,
        InitEnum(PendingInstance),
        ValuesArray,
        EntriesObj,
    }

    let mut vals: FxHashMap<ValueId, ClinitVal> = FxHashMap::default();
    let mut written_consts: FxHashMap<String, EnumConstantInfo> = FxHashMap::default();

    for stmt in insns {
        match &stmt.insn {
            IrInsn::ConstInt { dst, value } => {
                vals.insert(*dst, ClinitVal::Const(FieldInitConst::Val(ConstValue::Int(*value))));
            }
            IrInsn::ConstLong { dst, value } => {
                vals.insert(*dst, ClinitVal::Const(FieldInitConst::Val(ConstValue::Long(*value))));
            }
            IrInsn::ConstFloat { dst, bits } => {
                vals.insert(*dst, ClinitVal::Const(FieldInitConst::Val(ConstValue::Float(*bits))));
            }
            IrInsn::ConstDouble { dst, bits } => {
                vals.insert(*dst, ClinitVal::Const(FieldInitConst::Val(ConstValue::Double(*bits))));
            }
            IrInsn::ConstString { dst, value } => {
                vals.insert(
                    *dst,
                    ClinitVal::Const(FieldInitConst::Val(ConstValue::String(value.clone()))),
                );
            }
            IrInsn::ConstNull { dst } => {
                vals.insert(*dst, ClinitVal::Const(FieldInitConst::Null));
            }
            IrInsn::Copy { dst, src, .. } => {
                let v = vals.get(src)?.clone();
                vals.insert(*dst, v);
            }
            IrInsn::NewInstance { dst, class_desc } if class_desc == enum_desc => {
                vals.insert(*dst, ClinitVal::UninitEnum);
            }
            IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: i_owner,
                name,
                descriptor,
                args,
            } if i_owner == owner && name == "<init>" && descriptor == &init_plan.ctor_descriptor =>
            {
                if args.len() < 3 || !matches!(vals.get(&args[0]), Some(ClinitVal::UninitEnum)) {
                    return None;
                }
                let runtime_name = match vals.get(&args[1]) {
                    Some(ClinitVal::Const(FieldInitConst::Val(ConstValue::String(s)))) => s.clone(),
                    _ => return None,
                };
                let ordinal = match vals.get(&args[2]) {
                    Some(ClinitVal::Const(FieldInitConst::Val(ConstValue::Int(ord)))) => *ord,
                    _ => return None,
                };
                if ordinal < 0 {
                    return None;
                }
                let mut field_values = init_plan.const_fields.clone();
                for (arg_idx, f_name) in &init_plan.extra_param_fields {
                    let arg_v = *args.get(*arg_idx)?;
                    let Some(ClinitVal::Const(fc)) = vals.get(&arg_v) else {
                        return None;
                    };
                    field_values.insert(f_name.clone(), fc.clone());
                }
                vals.insert(
                    args[0],
                    ClinitVal::InitEnum(PendingInstance {
                        runtime_name,
                        ordinal,
                        field_values,
                    }),
                );
            }
            IrInsn::PutStatic {
                src,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner => {
                if const_fields.contains(name) && descriptor == enum_desc {
                    let Some(ClinitVal::InitEnum(inst)) = vals.get(src).cloned() else {
                        return None;
                    };
                    if written_consts.contains_key(name) {
                        return None;
                    }
                    written_consts.insert(
                        name.clone(),
                        EnumConstantInfo {
                            field_name: name.clone(),
                            runtime_name: inst.runtime_name,
                            ordinal: inst.ordinal,
                            field_values: inst.field_values,
                        },
                    );
                } else if values_field == Some(name.as_str()) && descriptor == arr_desc {
                    if !matches!(vals.get(src), Some(ClinitVal::ValuesArray)) {
                        return None;
                    }
                } else if entries_field == Some(name.as_str())
                    && descriptor == "Lkotlin/enums/EnumEntries;"
                {
                    if !matches!(vals.get(src), Some(ClinitVal::EntriesObj)) {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            IrInsn::NewArray {
                dst,
                len,
                array_desc,
            } if array_desc == arr_desc => {
                if !matches!(vals.get(len), Some(ClinitVal::Const(FieldInitConst::Val(ConstValue::Int(_)))))
                {
                    return None;
                }
                vals.insert(*dst, ClinitVal::ValuesArray);
            }
            IrInsn::GetStatic {
                dst,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner => {
                if let Some(info) = written_consts.get(name)
                    && descriptor == enum_desc
                {
                    vals.insert(
                        *dst,
                        ClinitVal::InitEnum(PendingInstance {
                            runtime_name: info.runtime_name.clone(),
                            ordinal: info.ordinal,
                            field_values: info.field_values.clone(),
                        }),
                    );
                } else if values_field == Some(name.as_str()) && descriptor == arr_desc {
                    vals.insert(*dst, ClinitVal::ValuesArray);
                } else {
                    return None;
                }
            }
            IrInsn::ArrayPut {
                src, array, index, ..
            } => {
                if !matches!(vals.get(array), Some(ClinitVal::ValuesArray))
                    || !matches!(vals.get(index), Some(ClinitVal::Const(FieldInitConst::Val(ConstValue::Int(_)))))
                    || !matches!(vals.get(src), Some(ClinitVal::InitEnum(_)))
                {
                    return None;
                }
            }
            IrInsn::Invoke {
                dst: Some(dst),
                kind: DexInvokeKind::Static,
                owner: i_owner,
                name,
                descriptor,
                args,
            } if i_owner == owner
                && name == "$values"
                && descriptor.as_str() == format!("(){arr_desc}")
                && args.is_empty()
                && has_values_helper =>
            {
                vals.insert(*dst, ClinitVal::ValuesArray);
            }
            IrInsn::CheckCast {
                dst,
                value,
                type_desc,
            } if type_desc == "[Ljava/lang/Enum;"
                && matches!(vals.get(value), Some(ClinitVal::ValuesArray)) =>
            {
                vals.insert(*dst, ClinitVal::ValuesArray);
            }
            IrInsn::Invoke {
                dst: Some(dst),
                kind: DexInvokeKind::Static,
                owner: i_owner,
                name,
                descriptor,
                args,
            } if i_owner == "kotlin/enums/EnumEntriesKt"
                && name == "enumEntries"
                && descriptor == "([Ljava/lang/Enum;)Lkotlin/enums/EnumEntries;"
                && args.len() == 1
                && matches!(vals.get(&args[0]), Some(ClinitVal::ValuesArray)) =>
            {
                vals.insert(*dst, ClinitVal::EntriesObj);
            }
            _ => return None,
        }
    }

    if written_consts.len() != const_fields.len() {
        return None;
    }

    let mut ordered: Vec<EnumConstantInfo> = written_consts.into_values().collect();
    ordered.sort_by_key(|c| c.ordinal);
    for (idx, c) in ordered.iter().enumerate() {
        if c.ordinal != idx as i32 {
            return None;
        }
    }
    Some(ordered)
}

fn scan_program_soundness(
    program: &IrProgram,
    active: &ActiveUnboxed<'_>,
    program_classes: &FxHashSet<String>,
) -> EnumScanDelta {
    program
        .classes
        .par_iter()
        .enumerate()
        .map(|(ci, cls)| scan_class_soundness(ci, cls, active, program_classes))
        .reduce(EnumScanDelta::new, |mut acc, d| {
            acc.merge(d);
            acc
        })
}

fn scan_class_soundness(
    ci: usize,
    cls: &IrClass,
    active: &ActiveUnboxed<'_>,
    program_classes: &FxHashSet<String>,
) -> EnumScanDelta {
    let mut delta = EnumScanDelta::new();
    let mut reject = |ei: usize| delta.disqualified.push(ei);

    let self_cand = active
        .name_to_idx
        .get(cls.name.as_str())
        .copied()
        .filter(|&ei| active.alive[ei]);

    // If this class IS a candidate enum, metadata & annotations were checked in analyze_enum_candidate;
    // still scan non-boilerplate methods if any somehow exist.
    if self_cand.is_none() {
        check_annotations(&cls.annotations, active, &mut reject);
        if cls
            .keep_flags
            .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
            && let Some(sig) = &cls.signature
        {
            signature_mentions_alive_enum(sig, &active.name_to_idx, &active.alive, &mut reject);
        }
        for f in &cls.fields {
            check_annotations(&f.annotations, active, &mut reject);
            if let Some(ei) = active.mentions_any_alive(&f.descriptor) {
                let tag = active.classify_desc(&f.descriptor);
                if matches!(tag, TypeEnumTag::None)
                    || f.keep_flags
                        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
                {
                    reject(ei);
                }
            }
            if f.keep_flags
                .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
                && let Some(sig) = &f.signature
            {
                signature_mentions_alive_enum(sig, &active.name_to_idx, &active.alive, &mut reject);
            }
        }
    }

    for (mi, m) in cls.methods.iter().enumerate() {
        if let Some(ei) = self_cand
            && active.candidates[ei].boilerplate_methods.contains(&mi)
        {
            continue;
        }
        scan_method_soundness(cls, m, active, program_classes, &mut delta);
    }

    let _ = ci;
    delta
}

fn check_annotations(
    anns: &[r8x_classfile::RawAnnotation],
    active: &ActiveUnboxed<'_>,
    reject: &mut impl FnMut(usize),
) {
    for ann in anns {
        check_ann_desc(&ann.descriptor, active, reject);
        for elem in &ann.elements {
            check_ann_value(&elem.value, active, reject);
        }
    }
}

fn check_ann_desc(desc: &str, active: &ActiveUnboxed<'_>, reject: &mut impl FnMut(usize)) {
    let bare = desc.trim_start_matches('[');
    if let Some(internal) = bare.strip_prefix('L').and_then(|s| s.strip_suffix(';')) {
        if let Some(&ei) = active.name_to_idx.get(internal)
            && active.alive[ei]
        {
            reject(ei);
        }
    } else if let Some(&ei) = active.name_to_idx.get(desc)
        && active.alive[ei]
    {
        reject(ei);
    }
}

fn check_ann_value(
    val: &r8x_classfile::AnnotationValue,
    active: &ActiveUnboxed<'_>,
    reject: &mut impl FnMut(usize),
) {
    use r8x_classfile::AnnotationValue;
    match val {
        AnnotationValue::Class(desc) => check_ann_desc(desc, active, reject),
        AnnotationValue::Enum { type_desc, .. } => {
            if let Some(ei) = active.mentions_any_alive(type_desc) {
                reject(ei);
            }
        }
        AnnotationValue::Method {
            owner, descriptor, ..
        } => {
            if let Some(&ei) = active.name_to_idx.get(owner.as_str())
                && active.alive[ei]
            {
                reject(ei);
            }
            if let Some((params, ret)) = parse_method_descriptor(descriptor) {
                for p in params {
                    if let Some(ei) = active.mentions_any_alive(p) {
                        reject(ei);
                    }
                }
                if let Some(ei) = active.mentions_any_alive(ret) {
                    reject(ei);
                }
            }
        }
        AnnotationValue::Annotation(nested) => {
            check_ann_desc(&nested.descriptor, active, reject);
            for e in &nested.elements {
                check_ann_value(&e.value, active, reject);
            }
        }
        AnnotationValue::Array(items) => {
            for item in items {
                check_ann_value(item, active, reject);
            }
        }
        _ => {}
    }
}

fn scan_method_soundness(
    cls: &IrClass,
    m: &IrMethod,
    active: &ActiveUnboxed<'_>,
    program_classes: &FxHashSet<String>,
    delta: &mut EnumScanDelta,
) {
    check_annotations(&m.annotations, active, &mut |ei| delta.disqualified.push(ei));
    for pa in &m.parameter_annotations {
        check_annotations(pa, active, &mut |ei| delta.disqualified.push(ei));
    }
    if let Some(def) = &m.annotation_default {
        check_ann_value(def, active, &mut |ei| delta.disqualified.push(ei));
    }

    let kept_or_native = m
        .keep_flags
        .intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::PIN_DESCRIPTOR | KeepFlags::NO_INLINE)
        || (m.access_flags & ACC_NATIVE) != 0;

    if kept_or_native && let Some(sig) = &m.signature {
        signature_mentions_alive_enum(sig, &active.name_to_idx, &active.alive, &mut |ei| {
            delta.disqualified.push(ei);
        });
    }

    let Some((params, ret)) = parse_method_descriptor(&m.descriptor) else {
        return;
    };
    let ret_tag = active.classify_desc(ret);
    if let Some(ei) = active.mentions_any_alive(ret)
        && (matches!(ret_tag, TypeEnumTag::None) || kept_or_native)
    {
        delta.disqualified.push(ei);
    }

    let is_static = (m.access_flags & ACC_STATIC) != 0;
    let mut param_slot_tags: Vec<(u16, TypeEnumTag)> = Vec::with_capacity(params.len() + 1);
    let mut cur_slot = 0u16;
    if !is_static {
        param_slot_tags.push((0, TypeEnumTag::None));
        cur_slot = 1;
    }
    for &p in &params {
        let tag = active.classify_desc(p);
        if let Some(ei) = active.mentions_any_alive(p)
            && (matches!(tag, TypeEnumTag::None) || kept_or_native)
        {
            delta.disqualified.push(ei);
        }
        param_slot_tags.push((cur_slot, tag));
        cur_slot += if p == "J" || p == "D" { 2 } else { 1 };
    }

    if m.blocks.is_empty() {
        return;
    }

    let val_tags: Vec<TypeEnumTag> = m
        .value_types
        .iter()
        .map(|ty| active.classify_ir_type(ty))
        .collect();
    let uses = count_value_uses(m);

    let reject_val = |v: ValueId, disq: &mut Vec<usize>| {
        if let Some(tag) = val_tags.get(v.0 as usize).copied() {
            match tag {
                TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) => disq.push(ei),
                TypeEnumTag::None | TypeEnumTag::Null => {}
            }
        }
    };

    for blk in &m.blocks {
        for ch in &blk.catch_handlers {
            if let Some(ct) = &ch.catch_type {
                if let Some(&ei) = active.name_to_idx.get(ct.as_str())
                    && active.alive[ei]
                {
                    delta.disqualified.push(ei);
                } else if let Some(ei) = active.mentions_any_alive(ct) {
                    delta.disqualified.push(ei);
                }
            }
        }

        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst, slot_offset, ..
                } => {
                    let expected = param_slot_tags
                        .iter()
                        .find(|&&(s, _)| s == *slot_offset)
                        .map_or(TypeEnumTag::None, |&(_, t)| t);
                    let actual = val_tags[dst.0 as usize];
                    match (expected, actual) {
                        (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {}
                        (e, a) => {
                            if let TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) = e {
                                delta.disqualified.push(ei);
                            }
                            if let TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) = a {
                                delta.disqualified.push(ei);
                            }
                        }
                    }
                }
                IrInsn::ConstNull { .. } => {}
                IrInsn::Copy { dst, src, .. } => {
                    let d_tag = val_tags[dst.0 as usize];
                    let s_tag = val_tags[src.0 as usize];
                    match (d_tag, s_tag) {
                        (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Val(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::None | TypeEnumTag::Null, TypeEnumTag::None | TypeEnumTag::Null) => {}
                        _ => {
                            reject_val(*dst, &mut delta.disqualified);
                            reject_val(*src, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::MoveException { dst, .. }
                | IrInsn::ConstInt { dst, .. }
                | IrInsn::ConstLong { dst, .. }
                | IrInsn::ConstFloat { dst, .. }
                | IrInsn::ConstDouble { dst, .. }
                | IrInsn::ConstString { dst, .. } => {
                    reject_val(*dst, &mut delta.disqualified);
                }
                IrInsn::ConstClass { dst, descriptor } => {
                    if let Some(ei) = active.mentions_any_alive(descriptor) {
                        delta.disqualified.push(ei);
                    }
                    reject_val(*dst, &mut delta.disqualified);
                }
                IrInsn::ConstMethodType { dst, descriptor } => {
                    if let Some(ei) = active.mentions_any_alive(descriptor) {
                        delta.disqualified.push(ei);
                    }
                    reject_val(*dst, &mut delta.disqualified);
                }
                IrInsn::ConstMethodHandle { dst, handle } => {
                    if let Some(ei) = active.mentions_any_alive(&handle.owner) {
                        delta.disqualified.push(ei);
                    }
                    if let Some(ei) = active.mentions_any_alive(&handle.descriptor) {
                        delta.disqualified.push(ei);
                    }
                    reject_val(*dst, &mut delta.disqualified);
                }
                IrInsn::Unary { dst, src, .. } => {
                    reject_val(*dst, &mut delta.disqualified);
                    reject_val(*src, &mut delta.disqualified);
                }
                IrInsn::Binary { dst, lhs, rhs, .. }
                | IrInsn::CmpLong { dst, lhs, rhs }
                | IrInsn::CmpFloat { dst, lhs, rhs, .. }
                | IrInsn::CmpDouble { dst, lhs, rhs, .. } => {
                    reject_val(*dst, &mut delta.disqualified);
                    reject_val(*lhs, &mut delta.disqualified);
                    reject_val(*rhs, &mut delta.disqualified);
                }
                IrInsn::NewInstance { dst, class_desc } => {
                    if let Some(ei) = active.mentions_any_alive(class_desc) {
                        delta.disqualified.push(ei);
                    }
                    reject_val(*dst, &mut delta.disqualified);
                }
                IrInsn::NewArray {
                    dst,
                    len,
                    array_desc,
                } => {
                    reject_val(*len, &mut delta.disqualified);
                    let arr_tag = active.classify_desc(array_desc);
                    let dst_tag = val_tags[dst.0 as usize];
                    match (arr_tag, dst_tag) {
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::None, TypeEnumTag::None) => {
                            if let Some(ei) = active.mentions_any_alive(array_desc) {
                                delta.disqualified.push(ei);
                            }
                        }
                        _ => {
                            if let Some(ei) = active.mentions_any_alive(array_desc) {
                                delta.disqualified.push(ei);
                            }
                            reject_val(*dst, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::CheckCast {
                    dst,
                    value,
                    type_desc,
                }
                | IrInsn::InstanceOf {
                    dst,
                    value,
                    type_desc,
                } => {
                    if let Some(ei) = active.mentions_any_alive(type_desc) {
                        delta.disqualified.push(ei);
                    }
                    reject_val(*dst, &mut delta.disqualified);
                    reject_val(*value, &mut delta.disqualified);
                }
                IrInsn::MonitorEnter { object } | IrInsn::MonitorExit { object } => {
                    reject_val(*object, &mut delta.disqualified);
                }
                IrInsn::ArrayLength { dst, array } => {
                    reject_val(*dst, &mut delta.disqualified);
                    if let TypeEnumTag::Val(ei) = val_tags[array.0 as usize] {
                        delta.disqualified.push(ei);
                    }
                }
                IrInsn::ArrayGet { dst, array, index, .. } => {
                    reject_val(*index, &mut delta.disqualified);
                    let a_tag = val_tags[array.0 as usize];
                    let d_tag = val_tags[dst.0 as usize];
                    match (a_tag, d_tag) {
                        (TypeEnumTag::Arr(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {}
                        (TypeEnumTag::Null, TypeEnumTag::None | TypeEnumTag::Null) => {}
                        _ => {
                            reject_val(*array, &mut delta.disqualified);
                            reject_val(*dst, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::ArrayPut {
                    src, array, index, ..
                } => {
                    reject_val(*index, &mut delta.disqualified);
                    let a_tag = val_tags[array.0 as usize];
                    let s_tag = val_tags[src.0 as usize];
                    match (a_tag, s_tag) {
                        (TypeEnumTag::Arr(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::None | TypeEnumTag::Null, TypeEnumTag::None | TypeEnumTag::Null) => {}
                        _ => {
                            reject_val(*array, &mut delta.disqualified);
                            reject_val(*src, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::GetStatic {
                    dst,
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    let f_tag = active.classify_desc(descriptor);
                    let d_tag = val_tags[dst.0 as usize];
                    if let Some(&owner_ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[owner_ei]
                    {
                        if descriptor.as_str() == active.candidates[owner_ei].desc
                            && active.candidates[owner_ei].const_field_to_ord.contains_key(name)
                            && d_tag == TypeEnumTag::Val(owner_ei)
                        {
                            // Valid read of enum constant field.
                        } else {
                            delta.disqualified.push(owner_ei);
                        }
                    }
                    match (f_tag, d_tag) {
                        (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                        }
                        _ => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                            reject_val(*dst, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::PutStatic {
                    src,
                    owner,
                    descriptor,
                    ..
                } => {
                    if let Some(&owner_ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[owner_ei]
                    {
                        delta.disqualified.push(owner_ei);
                    }
                    let f_tag = active.classify_desc(descriptor);
                    let s_tag = val_tags[src.0 as usize];
                    match (f_tag, s_tag) {
                        (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Val(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                        }
                        _ => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                            reject_val(*src, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::GetField {
                    dst,
                    object,
                    owner,
                    name,
                    descriptor,
                    ..
                } => {
                    if let Some(&owner_ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[owner_ei]
                    {
                        let obj_tag = val_tags[object.0 as usize];
                        if active.candidates[owner_ei]
                            .instance_fields
                            .get(name.as_str())
                            .map(String::as_str)
                            == Some(descriptor.as_str())
                            && (obj_tag == TypeEnumTag::Val(owner_ei) || obj_tag == TypeEnumTag::Null)
                        {
                            delta
                                .local
                                .entry(owner_ei)
                                .or_default()
                                .fields
                                .insert(name.clone());
                            reject_val(*dst, &mut delta.disqualified);
                        } else {
                            delta.disqualified.push(owner_ei);
                            reject_val(*object, &mut delta.disqualified);
                            reject_val(*dst, &mut delta.disqualified);
                        }
                    } else {
                        reject_val(*object, &mut delta.disqualified);
                        let f_tag = active.classify_desc(descriptor);
                        let d_tag = val_tags[dst.0 as usize];
                        match (f_tag, d_tag) {
                            (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                            (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                            (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {
                                if let Some(ei) = active.mentions_any_alive(descriptor) {
                                    delta.disqualified.push(ei);
                                }
                            }
                            _ => {
                                if let Some(ei) = active.mentions_any_alive(descriptor) {
                                    delta.disqualified.push(ei);
                                }
                                reject_val(*dst, &mut delta.disqualified);
                            }
                        }
                    }
                }
                IrInsn::PutField {
                    src,
                    object,
                    owner,
                    descriptor,
                    ..
                } => {
                    if let Some(&owner_ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[owner_ei]
                    {
                        delta.disqualified.push(owner_ei);
                    }
                    reject_val(*object, &mut delta.disqualified);
                    let f_tag = active.classify_desc(descriptor);
                    let s_tag = val_tags[src.0 as usize];
                    match (f_tag, s_tag) {
                        (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                        (TypeEnumTag::Val(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                        (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
                        (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                        }
                        _ => {
                            if let Some(ei) = active.mentions_any_alive(descriptor) {
                                delta.disqualified.push(ei);
                            }
                            reject_val(*src, &mut delta.disqualified);
                        }
                    }
                }
                IrInsn::Invoke {
                    dst,
                    kind,
                    owner,
                    name,
                    descriptor,
                    args,
                } => {
                    scan_invoke_soundness(
                        *dst,
                        *kind,
                        owner,
                        name,
                        descriptor,
                        args,
                        active,
                        program_classes,
                        &val_tags,
                        &uses,
                        delta,
                    );
                }
                IrInsn::InvokeDynamic { dst, args, .. } => {
                    if let Some(d) = dst {
                        reject_val(*d, &mut delta.disqualified);
                    }
                    for &a in args {
                        reject_val(a, &mut delta.disqualified);
                    }
                }
            }
        }

        match &blk.terminator {
            Terminator::Return(Some(v), _) => {
                let v_tag = val_tags[v.0 as usize];
                match (ret_tag, v_tag) {
                    (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                    (TypeEnumTag::Val(_), TypeEnumTag::Null) => {}
                    (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                    (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
                    (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {}
                    _ => {
                        if let TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) = ret_tag {
                            delta.disqualified.push(ei);
                        }
                        reject_val(*v, &mut delta.disqualified);
                    }
                }
            }
            Terminator::Return(None, _) | Terminator::Goto(_) => {}
            Terminator::Throw(v, _) | Terminator::Switch { value: v, .. } => {
                reject_val(*v, &mut delta.disqualified);
            }
            Terminator::IfZero { .. } => {}
            Terminator::IfCmp { lhs, rhs, .. } => {
                let l_tag = val_tags[lhs.0 as usize];
                let r_tag = val_tags[rhs.0 as usize];
                match (l_tag, r_tag) {
                    (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
                    (TypeEnumTag::Val(_), TypeEnumTag::Null)
                    | (TypeEnumTag::Null, TypeEnumTag::Val(_)) => {}
                    (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
                    (TypeEnumTag::Arr(_), TypeEnumTag::Null)
                    | (TypeEnumTag::Null, TypeEnumTag::Arr(_)) => {}
                    (TypeEnumTag::None | TypeEnumTag::Null, TypeEnumTag::None | TypeEnumTag::Null) => {}
                    _ => {
                        reject_val(*lhs, &mut delta.disqualified);
                        reject_val(*rhs, &mut delta.disqualified);
                    }
                }
            }
        }
    }

    let _ = cls;
}

#[allow(clippy::too_many_arguments)]
fn scan_invoke_soundness(
    dst: Option<ValueId>,
    kind: DexInvokeKind,
    owner: &str,
    name: &str,
    descriptor: &str,
    args: &[ValueId],
    active: &ActiveUnboxed<'_>,
    program_classes: &FxHashSet<String>,
    val_tags: &[TypeEnumTag],
    uses: &[u32],
    delta: &mut EnumScanDelta,
) {
    let reject_val = |v: ValueId, disq: &mut Vec<usize>| {
        if let Some(tag) = val_tags.get(v.0 as usize).copied() {
            match tag {
                TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) => disq.push(ei),
                TypeEnumTag::None | TypeEnumTag::Null => {}
            }
        }
    };

    // 1. Static Enum methods on E: values() and valueOf(String)
    if kind == DexInvokeKind::Static
        && let Some(&ei) = active.name_to_idx.get(owner)
        && active.alive[ei]
    {
        if name == "values" && descriptor == format!("(){}", active.candidates[ei].arr_desc) && args.is_empty()
        {
            let dst_ok = dst.is_none_or(|d| val_tags[d.0 as usize] == TypeEnumTag::Arr(ei));
            if dst_ok {
                delta.shared.values = true;
            } else {
                delta.disqualified.push(ei);
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
            }
            return;
        }
        if name == "valueOf"
            && descriptor == format!("(Ljava/lang/String;){}", active.candidates[ei].desc)
            && args.len() == 1
        {
            let arg_ok = matches!(val_tags[args[0].0 as usize], TypeEnumTag::None | TypeEnumTag::Null);
            let dst_ok = dst.is_none_or(|d| val_tags[d.0 as usize] == TypeEnumTag::Val(ei));
            if arg_ok && dst_ok {
                delta.local.entry(ei).or_default().value_of = true;
            } else {
                delta.disqualified.push(ei);
                reject_val(args[0], &mut delta.disqualified);
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
            }
            return;
        }
        delta.disqualified.push(ei);
        for &a in args {
            reject_val(a, &mut delta.disqualified);
        }
        if let Some(d) = dst {
            reject_val(d, &mut delta.disqualified);
        }
        return;
    }

    // 2. Instance calls on EnumVal(ei) receiver
    if kind != DexInvokeKind::Static
        && let Some(&recv_v) = args.first()
        && let TypeEnumTag::Val(ei) = val_tags[recv_v.0 as usize]
    {
        let valid_owner = owner == active.candidates[ei].name
            || owner == "java/lang/Enum"
            || owner == "java/lang/Object";
        if kind != DexInvokeKind::Super && valid_owner {
            if name == "ordinal" && descriptor == "()I" && args.len() == 1 {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta.shared.ordinal = true;
                return;
            }
            if (name == "name" || name == "toString")
                && descriptor == "()Ljava/lang/String;"
                && args.len() == 1
            {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta.local.entry(ei).or_default().name = true;
                return;
            }
            if name == "hashCode" && descriptor == "()I" && args.len() == 1 {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta.shared.hash_code = true;
                return;
            }
            if name == "compareTo"
                && (descriptor == format!("({})I", active.candidates[ei].desc)
                    || descriptor == "(Ljava/lang/Enum;)I")
                && args.len() == 2
            {
                let rhs = val_tags[args[1].0 as usize];
                if rhs == TypeEnumTag::Val(ei) || rhs == TypeEnumTag::Null {
                    if let Some(d) = dst {
                        reject_val(d, &mut delta.disqualified);
                    }
                    delta.shared.compare_to = true;
                    return;
                }
            }
            if name == "equals" && descriptor == "(Ljava/lang/Object;)Z" && args.len() == 2 {
                let rhs = val_tags[args[1].0 as usize];
                if rhs == TypeEnumTag::Val(ei) || rhs == TypeEnumTag::Null {
                    if let Some(d) = dst {
                        reject_val(d, &mut delta.disqualified);
                    }
                    delta.shared.equals = true;
                    return;
                }
            }
            if owner == active.candidates[ei].name
                && args.len() == 1
                && let Some(field_name) = active.candidates[ei]
                    .getters
                    .get(&(name.to_owned(), descriptor.to_owned()))
            {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta
                    .local
                    .entry(ei)
                    .or_default()
                    .fields
                    .insert(field_name.clone());
                return;
            }
        }
        delta.disqualified.push(ei);
        for &a in args {
            reject_val(a, &mut delta.disqualified);
        }
        if let Some(d) = dst {
            reject_val(d, &mut delta.disqualified);
        }
        return;
    }

    // 3. Recognized Kotlin/JDK helpers: Intrinsics, Objects, StringBuilder.append, String.valueOf
    if kind == DexInvokeKind::Static && owner == "kotlin/jvm/internal/Intrinsics" {
        if matches!(
            name,
            "checkNotNull" | "checkNotNullParameter" | "checkNotNullExpressionValue"
        ) && descriptor.ends_with(")V")
            && !args.is_empty()
            && let TypeEnumTag::Val(_ei) = val_tags[args[0].0 as usize]
            && args[1..]
                .iter()
                .all(|&a| matches!(val_tags[a.0 as usize], TypeEnumTag::None | TypeEnumTag::Null))
        {
            delta.shared.check_not_null = true;
            return;
        }
        if name == "areEqual"
            && descriptor == "(Ljava/lang/Object;Ljava/lang/Object;)Z"
            && args.len() == 2
        {
            let a0 = val_tags[args[0].0 as usize];
            let a1 = val_tags[args[1].0 as usize];
            if is_matching_unboxed_pair(a0, a1) {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta.shared.are_equal = true;
                return;
            }
        }
    }

    if kind == DexInvokeKind::Static && owner == "java/util/Objects" {
        if name == "equals"
            && descriptor == "(Ljava/lang/Object;Ljava/lang/Object;)Z"
            && args.len() == 2
        {
            let a0 = val_tags[args[0].0 as usize];
            let a1 = val_tags[args[1].0 as usize];
            if is_matching_unboxed_pair(a0, a1) {
                if let Some(d) = dst {
                    reject_val(d, &mut delta.disqualified);
                }
                delta.shared.are_equal = true;
                return;
            }
        }
        if name == "requireNonNull"
            && (descriptor == "(Ljava/lang/Object;)Ljava/lang/Object;"
                || descriptor == "(Ljava/lang/Object;Ljava/lang/String;)Ljava/lang/Object;")
            && !args.is_empty()
            && let TypeEnumTag::Val(_) = val_tags[args[0].0 as usize]
            && dst.is_none_or(|d| uses.get(d.0 as usize).copied().unwrap_or(0) == 0)
            && args[1..]
                .iter()
                .all(|&a| matches!(val_tags[a.0 as usize], TypeEnumTag::None | TypeEnumTag::Null))
        {
            if descriptor == "(Ljava/lang/Object;Ljava/lang/String;)Ljava/lang/Object;" {
                delta.shared.check_not_null_msg = true;
            } else {
                delta.shared.check_not_null = true;
            }
            return;
        }
    }

    if kind == DexInvokeKind::Virtual
        && owner == "java/lang/StringBuilder"
        && name == "append"
        && descriptor == "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
        && args.len() == 2
        && let TypeEnumTag::Val(ei) = val_tags[args[1].0 as usize]
        && matches!(val_tags[args[0].0 as usize], TypeEnumTag::None)
    {
        if let Some(d) = dst {
            reject_val(d, &mut delta.disqualified);
        }
        delta.local.entry(ei).or_default().name_or_null = true;
        return;
    }

    if kind == DexInvokeKind::Static
        && owner == "java/lang/String"
        && name == "valueOf"
        && descriptor == "(Ljava/lang/Object;)Ljava/lang/String;"
        && args.len() == 1
        && let TypeEnumTag::Val(ei) = val_tags[args[0].0 as usize]
    {
        if let Some(d) = dst {
            reject_val(d, &mut delta.disqualified);
        }
        delta.local.entry(ei).or_default().name_or_null = true;
        return;
    }

    // 4. All other Invokes: strict type & signature consistency.
    if let Some(&ei) = active.name_to_idx.get(owner)
        && active.alive[ei]
    {
        delta.disqualified.push(ei);
    }
    let Some((params, ret)) = parse_method_descriptor(descriptor) else {
        return;
    };
    let is_external = !program_classes.contains(owner);

    let arg_start = if kind == DexInvokeKind::Static {
        0
    } else {
        if let Some(&this_v) = args.first() {
            reject_val(this_v, &mut delta.disqualified);
        }
        1
    };

    for (pi, &p_desc) in params.iter().enumerate() {
        if let Some(ei) = active.mentions_any_alive(p_desc)
            && (is_external || matches!(active.classify_desc(p_desc), TypeEnumTag::None))
        {
            delta.disqualified.push(ei);
        }
        let Some(&arg_v) = args.get(arg_start + pi) else {
            continue;
        };
        let expected = active.classify_desc(p_desc);
        let actual = val_tags[arg_v.0 as usize];
        match (expected, actual) {
            (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
            (TypeEnumTag::Val(_), TypeEnumTag::Null) => {}
            (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
            (TypeEnumTag::Arr(_), TypeEnumTag::Null) => {}
            (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {}
            _ => {
                if let TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) = expected {
                    delta.disqualified.push(ei);
                }
                reject_val(arg_v, &mut delta.disqualified);
            }
        }
    }

    if let Some(ei) = active.mentions_any_alive(ret)
        && (is_external || matches!(active.classify_desc(ret), TypeEnumTag::None))
    {
        delta.disqualified.push(ei);
    }
    if let Some(d) = dst {
        let expected = active.classify_desc(ret);
        let actual = val_tags[d.0 as usize];
        match (expected, actual) {
            (TypeEnumTag::Val(a), TypeEnumTag::Val(b)) if a == b => {}
            (TypeEnumTag::Arr(a), TypeEnumTag::Arr(b)) if a == b => {}
            (TypeEnumTag::None, TypeEnumTag::None | TypeEnumTag::Null) => {}
            _ => {
                if let TypeEnumTag::Val(ei) | TypeEnumTag::Arr(ei) = expected {
                    delta.disqualified.push(ei);
                }
                reject_val(d, &mut delta.disqualified);
            }
        }
    }
}

#[inline]
fn is_matching_unboxed_pair(a0: TypeEnumTag, a1: TypeEnumTag) -> bool {
    match (a0, a1) {
        (TypeEnumTag::Val(x), TypeEnumTag::Val(y)) => x == y,
        (TypeEnumTag::Val(_), TypeEnumTag::Null) | (TypeEnumTag::Null, TypeEnumTag::Val(_)) => true,
        _ => false,
    }
}

fn verify_get_entries_helper(
    owner: &str,
    entries_field: Option<&str>,
    m: &IrMethod,
) -> bool {
    let Some(ef) = entries_field else {
        return false;
    };
    if m.blocks.is_empty() {
        return true;
    }
    let Some((insns, term)) = linear_single_path_insns(m) else {
        return false;
    };
    let Terminator::Return(Some(ret_v), _) = term else {
        return false;
    };
    let mut entry_vals: FxHashSet<ValueId> = FxHashSet::default();
    for stmt in insns {
        match &stmt.insn {
            IrInsn::GetStatic {
                dst,
                owner: f_owner,
                name,
                descriptor,
                ..
            } if f_owner == owner && name == ef && descriptor == "Lkotlin/enums/EnumEntries;" => {
                entry_vals.insert(*dst);
            }
            IrInsn::Copy { dst, src, .. } if entry_vals.contains(src) => {
                entry_vals.insert(*dst);
            }
            _ => return false,
        }
    }
    entry_vals.contains(ret_v)
}

fn signature_mentions_alive_enum(
    sig: &str,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &[bool],
    out: &mut impl FnMut(usize),
) {
    let bytes = sig.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'L' {
            i += 1;
            let start = i;
            while i < n && !matches!(bytes[i], b';' | b'<' | b'.' | b':') {
                i += 1;
            }
            if i < n
                && matches!(bytes[i], b';' | b'<' | b'.')
                && let Some(&ei) = name_to_idx.get(&sig[start..i])
                && alive[ei]
            {
                out(ei);
            }
            if i < n && bytes[i] == b';' {
                i += 1;
            }
        } else if bytes[i] == b'T' {
            i += 1;
            while i < n && bytes[i] != b';' {
                i += 1;
            }
            if i < n {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

fn any_signature_enum_alive(
    sig: &str,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &[bool],
) -> bool {
    let mut found = false;
    signature_mentions_alive_enum(sig, name_to_idx, alive, &mut |_| found = true);
    found
}

fn rewrite_type_with_alive<'d>(
    desc: &'d str,
    desc_to_val: &FxHashMap<&str, usize>,
    desc_to_arr: &FxHashMap<&str, usize>,
    alive: &[bool],
) -> Cow<'d, str> {
    if let Some(&ei) = desc_to_val.get(desc)
        && alive[ei]
    {
        Cow::Borrowed("I")
    } else if let Some(&ei) = desc_to_arr.get(desc)
        && alive[ei]
    {
        Cow::Borrowed("[I")
    } else {
        Cow::Borrowed(desc)
    }
}

fn rewrite_method_desc_with_alive<'d>(
    desc: &'d str,
    desc_to_val: &FxHashMap<&str, usize>,
    desc_to_arr: &FxHashMap<&str, usize>,
    alive: &[bool],
) -> Cow<'d, str> {
    let Some((params, ret)) = parse_method_descriptor(desc) else {
        return Cow::Borrowed(desc);
    };
    let ret_rw = rewrite_type_with_alive(ret, desc_to_val, desc_to_arr, alive);
    let any_param_changed = params.iter().any(|&p| {
        (desc_to_val.get(p).is_some_and(|&ei| alive[ei]))
            || (desc_to_arr.get(p).is_some_and(|&ei| alive[ei]))
    });
    if !any_param_changed && ret_rw.as_ref() == ret {
        return Cow::Borrowed(desc);
    }
    let mut out = String::with_capacity(desc.len() + 2);
    out.push('(');
    for p in params {
        out.push_str(&rewrite_type_with_alive(p, desc_to_val, desc_to_arr, alive));
    }
    out.push(')');
    out.push_str(&ret_rw);
    Cow::Owned(out)
}

fn collect_enums_in_desc(
    desc: &str,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &[bool],
    out: &mut Vec<usize>,
) {
    if let Some((params, ret)) = parse_method_descriptor(desc) {
        for p in params {
            collect_enums_in_type_desc(p, name_to_idx, alive, out);
        }
        collect_enums_in_type_desc(ret, name_to_idx, alive, out);
    } else {
        collect_enums_in_type_desc(desc, name_to_idx, alive, out);
    }
}

fn collect_enums_in_type_desc(
    desc: &str,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &[bool],
    out: &mut Vec<usize>,
) {
    if let Some(internal) = descriptor_to_internal_opt(desc.trim_start_matches('['))
        && let Some(&ei) = name_to_idx.get(internal)
        && alive[ei]
    {
        out.push(ei);
    }
}

#[inline]
fn desc_mentions_enum(desc: &str, name_to_idx: &FxHashMap<&str, usize>, alive: &[bool]) -> bool {
    if let Some((params, ret)) = parse_method_descriptor(desc) {
        type_mentions_enum(ret, name_to_idx, alive)
            || params
                .iter()
                .any(|p| type_mentions_enum(p, name_to_idx, alive))
    } else {
        type_mentions_enum(desc, name_to_idx, alive)
    }
}

#[inline]
fn type_mentions_enum(desc: &str, name_to_idx: &FxHashMap<&str, usize>, alive: &[bool]) -> bool {
    descriptor_to_internal_opt(desc.trim_start_matches('['))
        .and_then(|internal| name_to_idx.get(internal))
        .is_some_and(|&ei| alive[ei])
}

fn resolve_signature_collisions(
    program: &IrProgram,
    ext: &ExternalHierarchy,
    desc_to_val: &FxHashMap<&str, usize>,
    desc_to_arr: &FxHashMap<&str, usize>,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &mut [bool],
) {
    let n = program.classes.len();
    let cls_map: FxHashMap<&str, usize> = program
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.as_str(), i))
        .collect();

    loop {
        let mut to_kill: FxHashSet<usize> = FxHashSet::default();

        let cls_touches_method: Vec<bool> = program
            .classes
            .iter()
            .map(|cls| {
                if name_to_idx
                    .get(cls.name.as_str())
                    .is_some_and(|&ei| alive[ei])
                {
                    return false;
                }
                cls.methods
                    .iter()
                    .any(|m| desc_mentions_enum(&m.descriptor, name_to_idx, alive))
            })
            .collect();

        let cls_touches_any: Vec<bool> = program
            .classes
            .iter()
            .enumerate()
            .map(|(ci, cls)| {
                if name_to_idx
                    .get(cls.name.as_str())
                    .is_some_and(|&ei| alive[ei])
                {
                    return false;
                }
                cls_touches_method[ci]
                    || cls
                        .fields
                        .iter()
                        .any(|f| desc_mentions_enum(&f.descriptor, name_to_idx, alive))
            })
            .collect();

        // Memoized ancestor check: true iff any strict program ancestor has a method touching an alive enum.
        let mut anc_memo: Vec<Option<bool>> = vec![None; n];
        for ci in 0..n {
            if anc_memo[ci].is_none() {
                compute_anc_touches_enum(
                    ci,
                    &program.classes,
                    &cls_map,
                    &cls_touches_method,
                    &mut anc_memo,
                );
            }
        }

        for (ci, cls) in program.classes.iter().enumerate() {
            if !cls_touches_any[ci] && !anc_memo[ci].unwrap_or(false) {
                continue;
            }

            if cls_touches_any[ci] {
                // 1. Same-class field collisions.
                let mut seen_fields: FxHashMap<(&str, Cow<'_, str>), &str> = FxHashMap::default();
                for f in &cls.fields {
                    let rw = rewrite_type_with_alive(&f.descriptor, desc_to_val, desc_to_arr, alive);
                    if let Some(&prev_orig) = seen_fields.get(&(f.name.as_str(), rw.clone())) {
                        if prev_orig != f.descriptor {
                            pick_collision_culprits(
                                prev_orig,
                                &f.descriptor,
                                name_to_idx,
                                alive,
                                &mut to_kill,
                            );
                        }
                    } else {
                        seen_fields.insert((f.name.as_str(), rw), f.descriptor.as_str());
                    }
                }

                // 2. Same-class method collisions.
                let mut seen_methods: FxHashMap<(&str, Cow<'_, str>), &str> = FxHashMap::default();
                for m in &cls.methods {
                    let rw = rewrite_method_desc_with_alive(
                        &m.descriptor,
                        desc_to_val,
                        desc_to_arr,
                        alive,
                    );
                    if let Some(&prev_orig) = seen_methods.get(&(m.name.as_str(), rw.clone())) {
                        if prev_orig != m.descriptor {
                            pick_collision_culprits(
                                prev_orig,
                                &m.descriptor,
                                name_to_idx,
                                alive,
                                &mut to_kill,
                            );
                        }
                    } else {
                        seen_methods.insert((m.name.as_str(), rw), m.descriptor.as_str());
                    }
                }
            }

            // 3. Hierarchy method collisions against supertypes/interfaces (program + external).
            if cls_touches_method[ci] || anc_memo[ci].unwrap_or(false) {
                let anc_sigs = collect_ancestor_method_sigs(cls, program, &cls_map, ext);
                let mut anc_map: FxHashMap<(&str, Cow<'_, str>), Vec<&str>> = FxHashMap::default();
                for (aname, adesc) in &anc_sigs {
                    let rw = rewrite_method_desc_with_alive(
                        adesc,
                        desc_to_val,
                        desc_to_arr,
                        alive,
                    );
                    anc_map
                        .entry((aname.as_str(), rw))
                        .or_default()
                        .push(adesc.as_str());
                }
                // Detect collisions between two inherited ancestors (e.g. Base.pick(Enum) vs
                // Iface.pick(int) both inherited by Sub without redeclaration).
                for orig_list in anc_map.values() {
                    if orig_list.len() > 1 {
                        let first = orig_list[0];
                        for &other in &orig_list[1..] {
                            if other != first {
                                pick_collision_culprits(
                                    first,
                                    other,
                                    name_to_idx,
                                    alive,
                                    &mut to_kill,
                                );
                            }
                        }
                    }
                }
                for m in &cls.methods {
                    let rw = rewrite_method_desc_with_alive(
                        &m.descriptor,
                        desc_to_val,
                        desc_to_arr,
                        alive,
                    );
                    if let Some(orig_list) = anc_map.get(&(m.name.as_str(), rw)) {
                        for &adesc in orig_list {
                            if adesc != m.descriptor {
                                pick_collision_culprits(
                                    adesc,
                                    &m.descriptor,
                                    name_to_idx,
                                    alive,
                                    &mut to_kill,
                                );
                            }
                        }
                    }
                }
            }
        }

        if to_kill.is_empty() {
            break;
        }
        for ei in to_kill {
            alive[ei] = false;
        }
    }
}

fn compute_anc_touches_enum(
    ci: usize,
    classes: &[IrClass],
    cls_map: &FxHashMap<&str, usize>,
    cls_touches_method: &[bool],
    memo: &mut [Option<bool>],
) -> bool {
    if let Some(cached) = memo[ci] {
        return cached;
    }
    // Guard against cyclic hierarchies if ever encountered in synthetic IR.
    memo[ci] = Some(false);
    let cls = &classes[ci];
    let mut found = false;
    if let Some(sup) = &cls.super_name
        && sup != "java/lang/Object"
        && let Some(&si) = cls_map.get(sup.as_str())
    {
        found |= cls_touches_method[si]
            || compute_anc_touches_enum(si, classes, cls_map, cls_touches_method, memo);
    }
    for iface in &cls.interfaces {
        if let Some(&ii) = cls_map.get(iface.as_str()) {
            found |= cls_touches_method[ii]
                || compute_anc_touches_enum(ii, classes, cls_map, cls_touches_method, memo);
        }
    }
    memo[ci] = Some(found);
    found
}

fn collect_ancestor_method_sigs(
    start: &IrClass,
    program: &IrProgram,
    cls_map: &FxHashMap<&str, usize>,
    ext: &ExternalHierarchy,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut queue = VecDeque::new();
    let mut visited: FxHashSet<&str> = FxHashSet::default();
    if let Some(sup) = &start.super_name {
        queue.push_back(sup.as_str());
    }
    for iface in &start.interfaces {
        queue.push_back(iface.as_str());
    }
    while let Some(cur) = queue.pop_front() {
        if !visited.insert(cur) {
            continue;
        }
        if let Some(&ci) = cls_map.get(cur) {
            let c = &program.classes[ci];
            for m in &c.methods {
                if m.name != "<init>" && m.name != "<clinit>" {
                    out.push((m.name.clone(), m.descriptor.clone()));
                }
            }
            if let Some(sup) = &c.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &c.interfaces {
                queue.push_back(iface.as_str());
            }
        } else if let Some(info) = ext.classes.get(cur) {
            for (mn, md) in &info.virtual_methods {
                out.push((mn.clone(), md.clone()));
            }
            for (mn, md) in &info.abstract_methods {
                out.push((mn.clone(), md.clone()));
            }
            if let Some(sup) = &info.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &info.interfaces {
                queue.push_back(iface.as_str());
            }
        }
    }
    out
}

fn pick_collision_culprits(
    desc_a: &str,
    desc_b: &str,
    name_to_idx: &FxHashMap<&str, usize>,
    alive: &[bool],
    to_kill: &mut FxHashSet<usize>,
) {
    let mut ea = Vec::new();
    let mut eb = Vec::new();
    collect_enums_in_desc(desc_a, name_to_idx, alive, &mut ea);
    collect_enums_in_desc(desc_b, name_to_idx, alive, &mut eb);
    if !ea.is_empty() && eb.is_empty() {
        to_kill.extend(ea);
    } else if ea.is_empty() && !eb.is_empty() {
        to_kill.extend(eb);
    } else {
        let mut all = ea;
        all.extend(eb);
        all.sort_unstable();
        all.dedup();
        if let Some(&last) = all.last() {
            // Candidates are sorted lexicographically by name, so largest index breaks tie deterministically.
            to_kill.insert(last);
        }
    }
}

fn rewrite_class(cls: &mut IrClass, active: &ActiveUnboxed<'_>, removed_classes: &FxHashSet<String>) {
    cls.inner_classes.retain(|ic| {
        !removed_classes.contains(&ic.inner_class)
            && ic.outer_class.as_ref().is_none_or(|o| !removed_classes.contains(o))
    });
    cls.nest_members.retain(|m| !removed_classes.contains(m));
    if let Some(nh) = &cls.nest_host
        && removed_classes.contains(nh)
    {
        cls.nest_host = None;
    }
    if let Some(sig) = &cls.signature
        && !cls.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        && any_signature_enum_alive(sig, &active.name_to_idx, &active.alive)
    {
        cls.signature = None;
    }

    for f in &mut cls.fields {
        let tag = active.classify_desc(&f.descriptor);
        match tag {
            TypeEnumTag::Val(_) => f.descriptor = "I".to_owned(),
            TypeEnumTag::Arr(_) => f.descriptor = "[I".to_owned(),
            _ => {}
        }
        if let Some(sig) = &f.signature
            && !f.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
            && any_signature_enum_alive(sig, &active.name_to_idx, &active.alive)
        {
            f.signature = None;
        }
    }

    for m in &mut cls.methods {
        rewrite_method(m, active);
    }
}

fn rewrite_method(m: &mut IrMethod, active: &ActiveUnboxed<'_>) {
    let orig_desc = m.descriptor.clone();
    if let Cow::Owned(new_desc) = rewrite_method_desc_with_alive(
        &orig_desc,
        &active.desc_to_val,
        &active.desc_to_arr,
        &active.alive,
    ) {
        m.descriptor = new_desc;
    }

    if let Some(sig) = &m.signature
        && !m.keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME)
        && any_signature_enum_alive(sig, &active.name_to_idx, &active.alive)
    {
        m.signature = None;
    }

    if m.blocks.is_empty() {
        return;
    }

    let val_tags: Vec<TypeEnumTag> = m
        .value_types
        .iter()
        .map(|ty| active.classify_ir_type(ty))
        .collect();
    for (vi, &tag) in val_tags.iter().enumerate() {
        match tag {
            TypeEnumTag::Val(_) => m.value_types[vi] = IrType::Int,
            TypeEnumTag::Arr(_) => m.value_types[vi] = IrType::Ref("[I".to_owned()),
            TypeEnumTag::None | TypeEnumTag::Null => {}
        }
    }

    let orig_ret_is_unboxed_val = parse_method_descriptor(&orig_desc)
        .is_some_and(|(_, ret)| matches!(active.classify_desc(ret), TypeEnumTag::Val(_)));

    let ensure_int_zero = |v: ValueId,
                           line: Option<u32>,
                           out: &mut Vec<Stmt>,
                           value_types: &mut Vec<IrType>|
     -> ValueId {
        if val_tags.get(v.0 as usize).copied() == Some(TypeEnumTag::Null) {
            let z = alloc_ir_val(IrType::Int, value_types);
            out.push(Stmt {
                line,
                insn: IrInsn::ConstInt { dst: z, value: 0 },
            });
            z
        } else {
            v
        }
    };

    for blk in &mut m.blocks {
        let old_insns = std::mem::take(&mut blk.insns);
        let mut new_insns = Vec::with_capacity(old_insns.len() + 2);

        for stmt in old_insns {
            let line = stmt.line;
            match stmt.insn {
                IrInsn::Param {
                    dst,
                    slot_offset,
                    ty,
                } => {
                    let new_ty = match val_tags[dst.0 as usize] {
                        TypeEnumTag::Val(_) => IrType::Int,
                        TypeEnumTag::Arr(_) => IrType::Ref("[I".to_owned()),
                        _ => ty,
                    };
                    new_insns.push(Stmt {
                        line,
                        insn: IrInsn::Param {
                            dst,
                            slot_offset,
                            ty: new_ty,
                        },
                    });
                }
                IrInsn::ConstNull { dst } => {
                    if matches!(val_tags[dst.0 as usize], TypeEnumTag::Val(_)) {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::ConstInt { dst, value: 0 },
                        });
                    } else {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::ConstNull { dst },
                        });
                    }
                }
                IrInsn::Copy { dst, src, kind } => {
                    if matches!(val_tags[dst.0 as usize], TypeEnumTag::Val(_)) {
                        if val_tags[src.0 as usize] == TypeEnumTag::Null {
                            new_insns.push(Stmt {
                                line,
                                insn: IrInsn::ConstInt { dst, value: 0 },
                            });
                        } else {
                            new_insns.push(Stmt {
                                line,
                                insn: IrInsn::Copy {
                                    dst,
                                    src,
                                    kind: RegKind::Prim32,
                                },
                            });
                        }
                    } else {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::Copy { dst, src, kind },
                        });
                    }
                }
                IrInsn::GetStatic {
                    dst,
                    owner,
                    name,
                    descriptor,
                    kind,
                } => {
                    if let Some(&ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[ei]
                    {
                        let ord = active.candidates[ei].const_field_to_ord[&name];
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::ConstInt {
                                dst,
                                value: ord + 1,
                            },
                        });
                    } else {
                        let (nd, nk) = match active.classify_desc(&descriptor) {
                            TypeEnumTag::Val(_) => ("I".to_owned(), RegKind::Prim32),
                            TypeEnumTag::Arr(_) => ("[I".to_owned(), RegKind::Ref),
                            _ => (descriptor, kind),
                        };
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::GetStatic {
                                dst,
                                owner,
                                name,
                                descriptor: nd,
                                kind: nk,
                            },
                        });
                    }
                }
                IrInsn::PutStatic {
                    src,
                    owner,
                    name,
                    descriptor,
                    kind,
                } => match active.classify_desc(&descriptor) {
                    TypeEnumTag::Val(_) => {
                        let s = ensure_int_zero(src, line, &mut new_insns, &mut m.value_types);
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutStatic {
                                src: s,
                                owner,
                                name,
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        });
                    }
                    TypeEnumTag::Arr(_) => {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutStatic {
                                src,
                                owner,
                                name,
                                descriptor: "[I".to_owned(),
                                kind: RegKind::Ref,
                            },
                        });
                    }
                    _ => {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutStatic {
                                src,
                                owner,
                                name,
                                descriptor,
                                kind,
                            },
                        });
                    }
                },
                IrInsn::GetField {
                    dst,
                    object,
                    owner,
                    name,
                    descriptor,
                    kind,
                } => {
                    if let Some(&ei) = active.name_to_idx.get(owner.as_str())
                        && active.alive[ei]
                    {
                        let obj = ensure_int_zero(object, line, &mut new_insns, &mut m.value_types);
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::Invoke {
                                dst: Some(dst),
                                kind: DexInvokeKind::Static,
                                owner: active.local_util_for(ei).to_owned(),
                                name: local_field_helper_name(ei, &name),
                                descriptor: format!("(I){descriptor}"),
                                args: vec![obj],
                            },
                        });
                    } else {
                        let (nd, nk) = match active.classify_desc(&descriptor) {
                            TypeEnumTag::Val(_) => ("I".to_owned(), RegKind::Prim32),
                            TypeEnumTag::Arr(_) => ("[I".to_owned(), RegKind::Ref),
                            _ => (descriptor, kind),
                        };
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::GetField {
                                dst,
                                object,
                                owner,
                                name,
                                descriptor: nd,
                                kind: nk,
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
                } => match active.classify_desc(&descriptor) {
                    TypeEnumTag::Val(_) => {
                        let s = ensure_int_zero(src, line, &mut new_insns, &mut m.value_types);
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutField {
                                src: s,
                                object,
                                owner,
                                name,
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        });
                    }
                    TypeEnumTag::Arr(_) => {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutField {
                                src,
                                object,
                                owner,
                                name,
                                descriptor: "[I".to_owned(),
                                kind: RegKind::Ref,
                            },
                        });
                    }
                    _ => {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::PutField {
                                src,
                                object,
                                owner,
                                name,
                                descriptor,
                                kind,
                            },
                        });
                    }
                },
                IrInsn::NewArray {
                    dst,
                    len,
                    array_desc,
                } => {
                    let new_desc = if matches!(active.classify_desc(&array_desc), TypeEnumTag::Arr(_))
                    {
                        "[I".to_owned()
                    } else {
                        array_desc
                    };
                    new_insns.push(Stmt {
                        line,
                        insn: IrInsn::NewArray {
                            dst,
                            len,
                            array_desc: new_desc,
                        },
                    });
                }
                IrInsn::ArrayGet {
                    dst,
                    array,
                    index,
                    elem_kind,
                } => {
                    let ek = if matches!(val_tags[array.0 as usize], TypeEnumTag::Arr(_)) {
                        ArrayElemKind::Int
                    } else {
                        elem_kind
                    };
                    new_insns.push(Stmt {
                        line,
                        insn: IrInsn::ArrayGet {
                            dst,
                            array,
                            index,
                            elem_kind: ek,
                        },
                    });
                }
                IrInsn::ArrayPut {
                    src,
                    array,
                    index,
                    elem_kind,
                } => {
                    if matches!(val_tags[array.0 as usize], TypeEnumTag::Arr(_)) {
                        let s = ensure_int_zero(src, line, &mut new_insns, &mut m.value_types);
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::ArrayPut {
                                src: s,
                                array,
                                index,
                                elem_kind: ArrayElemKind::Int,
                            },
                        });
                    } else {
                        new_insns.push(Stmt {
                            line,
                            insn: IrInsn::ArrayPut {
                                src,
                                array,
                                index,
                                elem_kind,
                            },
                        });
                    }
                }
                IrInsn::Invoke {
                    dst,
                    kind,
                    owner,
                    name,
                    descriptor,
                    args,
                } => {
                    rewrite_invoke(
                        line,
                        dst,
                        kind,
                        owner,
                        name,
                        descriptor,
                        args,
                        active,
                        &val_tags,
                        &mut m.value_types,
                        &mut new_insns,
                    );
                }
                other => {
                    new_insns.push(Stmt { line, insn: other });
                }
            }
        }

        // Rewrite block terminator if it reads unboxed / Null values.
        match &mut blk.terminator {
            Terminator::Return(Some(v), line) => {
                if orig_ret_is_unboxed_val {
                    *v = ensure_int_zero(*v, *line, &mut new_insns, &mut m.value_types);
                }
            }
            Terminator::IfZero { value, is_ref, .. } => {
                if matches!(val_tags[value.0 as usize], TypeEnumTag::Val(_)) {
                    *is_ref = false;
                }
            }
            Terminator::IfCmp {
                lhs,
                rhs,
                is_ref,
                line,
                ..
            } => {
                let lt = val_tags[lhs.0 as usize];
                let rt = val_tags[rhs.0 as usize];
                if matches!(lt, TypeEnumTag::Val(_)) || matches!(rt, TypeEnumTag::Val(_)) {
                    *is_ref = false;
                    *lhs = ensure_int_zero(*lhs, *line, &mut new_insns, &mut m.value_types);
                    *rhs = ensure_int_zero(*rhs, *line, &mut new_insns, &mut m.value_types);
                }
            }
            _ => {}
        }

        blk.insns = new_insns;
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_invoke(
    line: Option<u32>,
    dst: Option<ValueId>,
    kind: DexInvokeKind,
    owner: String,
    name: String,
    descriptor: String,
    args: Vec<ValueId>,
    active: &ActiveUnboxed<'_>,
    val_tags: &[TypeEnumTag],
    value_types: &mut Vec<IrType>,
    out: &mut Vec<Stmt>,
) {
    let ensure_int_zero = |v: ValueId, out: &mut Vec<Stmt>, value_types: &mut Vec<IrType>| -> ValueId {
        if val_tags.get(v.0 as usize).copied() == Some(TypeEnumTag::Null) {
            let z = alloc_ir_val(IrType::Int, value_types);
            out.push(Stmt {
                line,
                insn: IrInsn::ConstInt { dst: z, value: 0 },
            });
            z
        } else {
            v
        }
    };

    // 1. E.values() / E.valueOf(String)
    if kind == DexInvokeKind::Static
        && let Some(&ei) = active.name_to_idx.get(owner.as_str())
        && active.alive[ei]
    {
        if name == "values" {
            let n_v = alloc_ir_val(IrType::Int, value_types);
            out.push(Stmt {
                line,
                insn: IrInsn::ConstInt {
                    dst: n_v,
                    value: active.candidates[ei].constants.len() as i32,
                },
            });
            out.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst,
                    kind: DexInvokeKind::Static,
                    owner: active.shared_util_name.clone(),
                    name: "values".to_owned(),
                    descriptor: "(I)[I".to_owned(),
                    args: vec![n_v],
                },
            });
            return;
        }
        if name == "valueOf" {
            out.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst,
                    kind: DexInvokeKind::Static,
                    owner: active.local_util_for(ei).to_owned(),
                    name: local_value_of_helper_name(ei),
                    descriptor: "(Ljava/lang/String;)I".to_owned(),
                    args,
                },
            });
            return;
        }
    }

    // 2. Instance methods on unboxed EnumVal receiver
    if kind != DexInvokeKind::Static
        && let Some(&recv_v) = args.first()
        && let TypeEnumTag::Val(ei) = val_tags[recv_v.0 as usize]
    {
        match name.as_str() {
            "ordinal" => {
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "ordinal".to_owned(),
                        descriptor: "(I)I".to_owned(),
                        args: vec![recv_v],
                    },
                });
                return;
            }
            "name" | "toString" => {
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Static,
                        owner: active.local_util_for(ei).to_owned(),
                        name: local_name_helper_name(ei),
                        descriptor: "(I)Ljava/lang/String;".to_owned(),
                        args: vec![recv_v],
                    },
                });
                return;
            }
            "hashCode" => {
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "hashCode".to_owned(),
                        descriptor: "(I)I".to_owned(),
                        args: vec![recv_v],
                    },
                });
                return;
            }
            "compareTo" => {
                let rhs = ensure_int_zero(args[1], out, value_types);
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "compareTo".to_owned(),
                        descriptor: "(II)I".to_owned(),
                        args: vec![recv_v, rhs],
                    },
                });
                return;
            }
            "equals" => {
                let rhs = ensure_int_zero(args[1], out, value_types);
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "equals".to_owned(),
                        descriptor: "(II)Z".to_owned(),
                        args: vec![recv_v, rhs],
                    },
                });
                return;
            }
            _ => {
                if let Some(field_name) = active.candidates[ei]
                    .getters
                    .get(&(name.clone(), descriptor.clone()))
                {
                    let f_desc = &active.candidates[ei].instance_fields[field_name];
                    out.push(Stmt {
                        line,
                        insn: IrInsn::Invoke {
                            dst,
                            kind: DexInvokeKind::Static,
                            owner: active.local_util_for(ei).to_owned(),
                            name: local_field_helper_name(ei, field_name),
                            descriptor: format!("(I){f_desc}"),
                            args: vec![recv_v],
                        },
                    });
                    return;
                }
            }
        }
    }

    // 3. Kotlin Intrinsics & JDK Objects / StringBuilder / String helpers
    if kind == DexInvokeKind::Static && owner == "kotlin/jvm/internal/Intrinsics" {
        if matches!(
            name.as_str(),
            "checkNotNull" | "checkNotNullParameter" | "checkNotNullExpressionValue"
        ) && descriptor.ends_with(")V")
            && let Some(&a0) = args.first()
            && matches!(val_tags[a0.0 as usize], TypeEnumTag::Val(_))
        {
            out.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: active.shared_util_name.clone(),
                    name: "checkNotNull".to_owned(),
                    descriptor: "(I)V".to_owned(),
                    args: vec![a0],
                },
            });
            return;
        }
        if name == "areEqual"
            && descriptor == "(Ljava/lang/Object;Ljava/lang/Object;)Z"
            && args.len() == 2
            && is_matching_unboxed_pair(val_tags[args[0].0 as usize], val_tags[args[1].0 as usize])
        {
            let a0 = ensure_int_zero(args[0], out, value_types);
            let a1 = ensure_int_zero(args[1], out, value_types);
            out.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst,
                    kind: DexInvokeKind::Static,
                    owner: active.shared_util_name.clone(),
                    name: "areEqual".to_owned(),
                    descriptor: "(II)Z".to_owned(),
                    args: vec![a0, a1],
                },
            });
            return;
        }
    }

    if kind == DexInvokeKind::Static && owner == "java/util/Objects" {
        if name == "equals"
            && descriptor == "(Ljava/lang/Object;Ljava/lang/Object;)Z"
            && args.len() == 2
            && is_matching_unboxed_pair(val_tags[args[0].0 as usize], val_tags[args[1].0 as usize])
        {
            let a0 = ensure_int_zero(args[0], out, value_types);
            let a1 = ensure_int_zero(args[1], out, value_types);
            out.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst,
                    kind: DexInvokeKind::Static,
                    owner: active.shared_util_name.clone(),
                    name: "areEqual".to_owned(),
                    descriptor: "(II)Z".to_owned(),
                    args: vec![a0, a1],
                },
            });
            return;
        }
        if name == "requireNonNull"
            && !args.is_empty()
            && matches!(val_tags[args[0].0 as usize], TypeEnumTag::Val(_))
        {
            if descriptor == "(Ljava/lang/Object;Ljava/lang/String;)Ljava/lang/Object;"
                && args.len() == 2
            {
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "checkNotNullMsg".to_owned(),
                        descriptor: "(ILjava/lang/String;)V".to_owned(),
                        args: vec![args[0], args[1]],
                    },
                });
            } else {
                out.push(Stmt {
                    line,
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: active.shared_util_name.clone(),
                        name: "checkNotNull".to_owned(),
                        descriptor: "(I)V".to_owned(),
                        args: vec![args[0]],
                    },
                });
            }
            return;
        }
    }

    if kind == DexInvokeKind::Virtual
        && owner == "java/lang/StringBuilder"
        && name == "append"
        && descriptor == "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
        && args.len() == 2
        && let TypeEnumTag::Val(ei) = val_tags[args[1].0 as usize]
    {
        let str_v = alloc_ir_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
        out.push(Stmt {
            line,
            insn: IrInsn::Invoke {
                dst: Some(str_v),
                kind: DexInvokeKind::Static,
                owner: active.local_util_for(ei).to_owned(),
                name: local_name_or_null_helper_name(ei),
                descriptor: "(I)Ljava/lang/String;".to_owned(),
                args: vec![args[1]],
            },
        });
        out.push(Stmt {
            line,
            insn: IrInsn::Invoke {
                dst,
                kind: DexInvokeKind::Virtual,
                owner,
                name,
                descriptor: "(Ljava/lang/String;)Ljava/lang/StringBuilder;".to_owned(),
                args: vec![args[0], str_v],
            },
        });
        return;
    }

    if kind == DexInvokeKind::Static
        && owner == "java/lang/String"
        && name == "valueOf"
        && descriptor == "(Ljava/lang/Object;)Ljava/lang/String;"
        && args.len() == 1
        && let TypeEnumTag::Val(ei) = val_tags[args[0].0 as usize]
    {
        out.push(Stmt {
            line,
            insn: IrInsn::Invoke {
                dst,
                kind: DexInvokeKind::Static,
                owner: active.local_util_for(ei).to_owned(),
                name: local_name_or_null_helper_name(ei),
                descriptor: "(I)Ljava/lang/String;".to_owned(),
                args: vec![args[0]],
            },
        });
        return;
    }

    // 4. General Invoke descriptor/null-arg rewrite
    let new_desc = rewrite_method_desc_with_alive(
        &descriptor,
        &active.desc_to_val,
        &active.desc_to_arr,
        &active.alive,
    )
    .into_owned();
    let mut new_args = args;
    if let Some((params, _)) = parse_method_descriptor(&descriptor) {
        let arg_start = if kind == DexInvokeKind::Static { 0 } else { 1 };
        for (pi, &p_desc) in params.iter().enumerate() {
            if matches!(active.classify_desc(p_desc), TypeEnumTag::Val(_))
                && let Some(arg_slot) = new_args.get_mut(arg_start + pi)
            {
                *arg_slot = ensure_int_zero(*arg_slot, out, value_types);
            }
        }
    }
    out.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst,
            kind,
            owner,
            name,
            descriptor: new_desc,
            args: new_args,
        },
    });
}

#[inline]
fn local_name_helper_name(ei: usize) -> String {
    format!("name${ei}")
}

#[inline]
fn local_name_or_null_helper_name(ei: usize) -> String {
    format!("nameOrNull${ei}")
}

#[inline]
fn local_value_of_helper_name(ei: usize) -> String {
    format!("valueOf${ei}")
}

#[inline]
fn local_field_helper_name(ei: usize, field_name: &str) -> String {
    format!("field${ei}${field_name}")
}

fn build_utility_classes(
    active: &ActiveUnboxed<'_>,
    shared: &SharedUsage,
    local: &FxHashMap<usize, LocalUsage>,
    shared_profile: KeepFlags,
    local_profiles: &[KeepFlags],
) -> Vec<IrClass> {
    let mut out = Vec::new();

    // 1. $r8x$EnumUnboxingSharedUtility
    let mut shared_methods = Vec::new();
    if shared.ordinal {
        shared_methods.push(build_shared_ordinal());
    }
    if shared.hash_code {
        shared_methods.push(build_shared_hash_code());
    }
    if shared.compare_to {
        shared_methods.push(build_shared_compare_to());
    }
    if shared.equals {
        shared_methods.push(build_shared_equals());
    }
    if shared.are_equal {
        shared_methods.push(build_shared_are_equal());
    }
    if shared.check_not_null {
        shared_methods.push(build_shared_check_not_null());
    }
    if shared.check_not_null_msg {
        shared_methods.push(build_shared_check_not_null_msg());
    }
    if shared.values {
        shared_methods.push(build_shared_values());
    }
    if !shared_methods.is_empty() {
        let shared_method_flags = if shared_profile.intersects(KeepFlags::ART_HSP) {
            shared_profile & KeepFlags::ART_METHOD_FLAGS
        } else {
            KeepFlags::empty()
        };
        for m in &mut shared_methods {
            m.keep_flags |= shared_method_flags;
        }
        let mut util = make_synthetic_util_class(
            active.shared_util_name.clone(),
            shared_methods,
        );
        util.keep_flags |= shared_profile & KeepFlags::ART_PROFILE;
        out.push(util);
    }

    // 2. Chunked $r8x$EnumUnboxingLocalUtility$N
    let mut sorted_eis: Vec<usize> = local.keys().copied().collect();
    sorted_eis.sort_unstable();

    let mut by_chunk: FxHashMap<usize, Vec<IrMethod>> = FxHashMap::default();
    let mut chunk_profile: FxHashMap<usize, KeepFlags> = FxHashMap::default();
    for ei in sorted_eis {
        if !active.alive[ei] {
            continue;
        }
        let chunk_idx = ei / LOCAL_UTIL_CHUNK_SIZE;
        let cand = &active.candidates[ei];
        let lu = &local[&ei];
        let ei_prof = local_profiles.get(ei).copied().unwrap_or(KeepFlags::empty());
        let ei_mflags = if ei_prof.intersects(KeepFlags::ART_HSP) {
            ei_prof & KeepFlags::ART_METHOD_FLAGS
        } else {
            KeepFlags::empty()
        };
        if !ei_prof.is_empty() {
            *chunk_profile.entry(chunk_idx).or_default() |= ei_prof & KeepFlags::ART_PROFILE;
        }
        let methods = by_chunk.entry(chunk_idx).or_default();
        let before = methods.len();

        if lu.name {
            methods.push(build_local_name_method(
                local_name_helper_name(ei),
                cand,
                false,
            ));
        }
        if lu.name_or_null {
            methods.push(build_local_name_method(
                local_name_or_null_helper_name(ei),
                cand,
                true,
            ));
        }
        if lu.value_of {
            methods.push(build_local_value_of_method(
                local_value_of_helper_name(ei),
                cand,
            ));
        }
        let mut sorted_fields: Vec<&String> = lu.fields.iter().collect();
        sorted_fields.sort();
        for fname in sorted_fields {
            methods.push(build_local_field_method(
                local_field_helper_name(ei, fname),
                cand,
                fname,
            ));
        }
        for m in &mut methods[before..] {
            m.keep_flags |= ei_mflags;
        }
    }

    let mut chunk_keys: Vec<usize> = by_chunk.keys().copied().collect();
    chunk_keys.sort_unstable();
    for chunk_idx in chunk_keys {
        let methods = by_chunk.remove(&chunk_idx).unwrap();
        if !methods.is_empty() {
            let mut util = make_synthetic_util_class(
                active.local_util_names[chunk_idx].clone(),
                methods,
            );
            if let Some(&prof) = chunk_profile.get(&chunk_idx) {
                util.keep_flags |= prof;
            }
            out.push(util);
        }
    }

    out
}

fn make_synthetic_util_class(name: String, methods: Vec<IrMethod>) -> IrClass {
    IrClass {
        access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        name,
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
        methods,
    }.with_synthesized_members()
}

fn make_static_util_method(
    name: String,
    descriptor: String,
    ins_size: u16,
    value_types: Vec<IrType>,
    blocks: Vec<BasicBlock>,
) -> IrMethod {
    IrMethod {
        access_flags: ACC_PUBLIC | ACC_STATIC,
        name,
        descriptor,
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks,
        value_types,
        ins_size,
    }
}

fn build_throw_npe_block(id: BlockId, npe_v: ValueId, msg_v: Option<(ValueId, &str)>) -> BasicBlock {
    let mut insns = Vec::new();
    let mut init_args = vec![npe_v];
    let init_desc = if let Some((mv, msg)) = msg_v {
        insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstString {
                dst: mv,
                value: msg.to_owned(),
            },
        });
        init_args.push(mv);
        "(Ljava/lang/String;)V"
    } else {
        "()V"
    };
    insns.push(Stmt {
        line: None,
        insn: IrInsn::NewInstance {
            dst: npe_v,
            class_desc: "Ljava/lang/NullPointerException;".to_owned(),
        },
    });
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: None,
            kind: DexInvokeKind::Direct,
            owner: "java/lang/NullPointerException".to_owned(),
            name: "<init>".to_owned(),
            descriptor: init_desc.to_owned(),
            args: init_args,
        },
    });
    BasicBlock {
        id,
        insns,
        terminator: Terminator::Throw(npe_v, None),
        catch_handlers: Vec::new(),
    }
}

fn build_shared_ordinal() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    let v3 = ValueId(3);
    make_static_util_method(
        "ordinal".to_owned(),
        "(I)I".to_owned(),
        1,
        vec![
            IrType::Int,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
            IrType::Int,
            IrType::Int,
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: v0,
                        slot_offset: 0,
                        ty: IrType::Int,
                    },
                }],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            build_throw_npe_block(BlockId(1), v1, None),
            BasicBlock {
                id: BlockId(2),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt { dst: v2, value: 1 },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: v3,
                            op: crate::ir::BinOp::Sub,
                            kind: PrimKind::Int,
                            lhs: v0,
                            rhs: v2,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(v3), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_hash_code() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    make_static_util_method(
        "hashCode".to_owned(),
        "(I)I".to_owned(),
        1,
        vec![
            IrType::Int,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: v0,
                        slot_offset: 0,
                        ty: IrType::Int,
                    },
                }],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            build_throw_npe_block(BlockId(1), v1, None),
            BasicBlock {
                id: BlockId(2),
                insns: Vec::new(),
                terminator: Terminator::Return(Some(v0), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_compare_to() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    let v3 = ValueId(3);
    make_static_util_method(
        "compareTo".to_owned(),
        "(II)I".to_owned(),
        2,
        vec![
            IrType::Int,
            IrType::Int,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
            IrType::Int,
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v0,
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v1,
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                ],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(2),
                    false_bb: BlockId(1),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(1),
                insns: Vec::new(),
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v1,
                    is_ref: false,
                    true_bb: BlockId(2),
                    false_bb: BlockId(3),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            build_throw_npe_block(BlockId(2), v2, None),
            BasicBlock {
                id: BlockId(3),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::Binary {
                        dst: v3,
                        op: crate::ir::BinOp::Sub,
                        kind: PrimKind::Int,
                        lhs: v0,
                        rhs: v1,
                    },
                }],
                terminator: Terminator::Return(Some(v3), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_equals() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    let v3 = ValueId(3);
    make_static_util_method(
        "equals".to_owned(),
        "(II)Z".to_owned(),
        2,
        vec![
            IrType::Int,
            IrType::Int,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
            IrType::Int,
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v0,
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v1,
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                ],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            build_throw_npe_block(BlockId(1), v2, None),
            BasicBlock {
                id: BlockId(2),
                insns: Vec::new(),
                terminator: Terminator::IfCmp {
                    cond: CmpCond::Eq,
                    lhs: v0,
                    rhs: v1,
                    is_ref: false,
                    true_bb: BlockId(3),
                    false_bb: BlockId(4),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(3),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::ConstInt { dst: v3, value: 1 },
                }],
                terminator: Terminator::Return(Some(v3), None),
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(4),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::ConstInt { dst: v3, value: 0 },
                }],
                terminator: Terminator::Return(Some(v3), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_are_equal() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    make_static_util_method(
        "areEqual".to_owned(),
        "(II)Z".to_owned(),
        2,
        vec![IrType::Int, IrType::Int, IrType::Int],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v0,
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v1,
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                ],
                terminator: Terminator::IfCmp {
                    cond: CmpCond::Eq,
                    lhs: v0,
                    rhs: v1,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(1),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::ConstInt { dst: v2, value: 1 },
                }],
                terminator: Terminator::Return(Some(v2), None),
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(2),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::ConstInt { dst: v2, value: 0 },
                }],
                terminator: Terminator::Return(Some(v2), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_check_not_null() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    make_static_util_method(
        "checkNotNull".to_owned(),
        "(I)V".to_owned(),
        1,
        vec![
            IrType::Int,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: v0,
                        slot_offset: 0,
                        ty: IrType::Int,
                    },
                }],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            build_throw_npe_block(BlockId(1), v1, None),
            BasicBlock {
                id: BlockId(2),
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_check_not_null_msg() -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    make_static_util_method(
        "checkNotNullMsg".to_owned(),
        "(ILjava/lang/String;)V".to_owned(),
        2,
        vec![
            IrType::Int,
            IrType::Ref("Ljava/lang/String;".to_owned()),
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v0,
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v1,
                            slot_offset: 1,
                            ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                        },
                    },
                ],
                terminator: Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: v0,
                    is_ref: false,
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(1),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: v2,
                            class_desc: "Ljava/lang/NullPointerException;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/NullPointerException".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "(Ljava/lang/String;)V".to_owned(),
                            args: vec![v2, v1],
                        },
                    },
                ],
                terminator: Terminator::Throw(v2, None),
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(2),
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_shared_values() -> IrMethod {
    let v0 = ValueId(0); // n
    let v1 = ValueId(1); // arr
    let v2 = ValueId(2); // idx
    let v3 = ValueId(3); // elem = idx + 1
    let v4 = ValueId(4); // const 1
    let v5 = ValueId(5); // next idx
    make_static_util_method(
        "values".to_owned(),
        "(I)[I".to_owned(),
        1,
        vec![
            IrType::Int,
            IrType::Ref("[I".to_owned()),
            IrType::Int,
            IrType::Int,
            IrType::Int,
            IrType::Int,
        ],
        vec![
            BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: v0,
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewArray {
                            dst: v1,
                            len: v0,
                            array_desc: "[I".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt { dst: v2, value: 0 },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt { dst: v4, value: 1 },
                    },
                ],
                terminator: Terminator::Goto(BlockId(1)),
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(1),
                insns: Vec::new(),
                terminator: Terminator::IfCmp {
                    cond: CmpCond::Lt,
                    lhs: v2,
                    rhs: v0,
                    is_ref: false,
                    true_bb: BlockId(2),
                    false_bb: BlockId(3),
                    line: None,
                },
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(2),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: v3,
                            op: crate::ir::BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: v2,
                            rhs: v4,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ArrayPut {
                            src: v3,
                            array: v1,
                            index: v2,
                            elem_kind: ArrayElemKind::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: v5,
                            op: crate::ir::BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: v2,
                            rhs: v4,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: v2,
                            src: v5,
                            kind: RegKind::Prim32,
                        },
                    },
                ],
                terminator: Terminator::Goto(BlockId(1)),
                catch_handlers: Vec::new(),
            },
            BasicBlock {
                id: BlockId(3),
                insns: Vec::new(),
                terminator: Terminator::Return(Some(v1), None),
                catch_handlers: Vec::new(),
            },
        ],
    )
}

fn build_local_name_method(name: String, cand: &CandidateEnum, null_as_string: bool) -> IrMethod {
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    let k = cand.constants.len();
    let default_bb = BlockId((k + 1) as u32);
    let cases: Vec<(i32, BlockId)> = (0..k).map(|i| ((i + 1) as i32, BlockId((i + 1) as u32))).collect();

    let mut blocks = Vec::with_capacity(k + 2);
    blocks.push(BasicBlock {
        id: BlockId(0),
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: v0,
                slot_offset: 0,
                ty: IrType::Int,
            },
        }],
        terminator: Terminator::Switch {
            value: v0,
            cases,
            default_bb,
            line: None,
        },
        catch_handlers: Vec::new(),
    });
    for (i, c) in cand.constants.iter().enumerate() {
        blocks.push(BasicBlock {
            id: BlockId((i + 1) as u32),
            insns: vec![Stmt {
                line: None,
                insn: IrInsn::ConstString {
                    dst: v1,
                    value: c.runtime_name.clone(),
                },
            }],
            terminator: Terminator::Return(Some(v1), None),
            catch_handlers: Vec::new(),
        });
    }
    if null_as_string {
        blocks.push(BasicBlock {
            id: default_bb,
            insns: vec![Stmt {
                line: None,
                insn: IrInsn::ConstString {
                    dst: v1,
                    value: "null".to_owned(),
                },
            }],
            terminator: Terminator::Return(Some(v1), None),
            catch_handlers: Vec::new(),
        });
    } else {
        blocks.push(build_throw_npe_block(default_bb, v2, None));
    }

    make_static_util_method(
        name,
        "(I)Ljava/lang/String;".to_owned(),
        1,
        vec![
            IrType::Int,
            IrType::Ref("Ljava/lang/String;".to_owned()),
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
        ],
        blocks,
    )
}

fn build_local_value_of_method(name: String, cand: &CandidateEnum) -> IrMethod {
    let v0 = ValueId(0); // String arg
    let v1 = ValueId(1); // NPE
    let v2 = ValueId(2); // const string
    let v3 = ValueId(3); // bool / return int
    let v4 = ValueId(4); // IAE

    let k = cand.constants.len();
    let npe_bb = BlockId(1);
    let first_check_bb = BlockId(2);
    let iae_bb = BlockId((2 + 2 * k) as u32);

    let mut blocks = Vec::with_capacity(3 + 2 * k);
    blocks.push(BasicBlock {
        id: BlockId(0),
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: v0,
                slot_offset: 0,
                ty: IrType::Ref("Ljava/lang/String;".to_owned()),
            },
        }],
        terminator: Terminator::IfZero {
            cond: CmpCond::Eq,
            value: v0,
            is_ref: true,
            true_bb: npe_bb,
            false_bb: first_check_bb,
            line: None,
        },
        catch_handlers: Vec::new(),
    });
    blocks.push(build_throw_npe_block(npe_bb, v1, Some((v2, "Name is null"))));

    for (i, c) in cand.constants.iter().enumerate() {
        let check_bb = BlockId((2 + 2 * i) as u32);
        let ret_bb = BlockId((2 + 2 * i + 1) as u32);
        let next_bb = if i + 1 < k {
            BlockId((2 + 2 * (i + 1)) as u32)
        } else {
            iae_bb
        };
        blocks.push(BasicBlock {
            id: check_bb,
            insns: vec![
                Stmt {
                    line: None,
                    insn: IrInsn::ConstString {
                        dst: v2,
                        value: c.runtime_name.clone(),
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(v3),
                        kind: DexInvokeKind::Virtual,
                        owner: "java/lang/String".to_owned(),
                        name: "equals".to_owned(),
                        descriptor: "(Ljava/lang/Object;)Z".to_owned(),
                        args: vec![v0, v2],
                    },
                },
            ],
            terminator: Terminator::IfZero {
                cond: CmpCond::Ne,
                value: v3,
                is_ref: false,
                true_bb: ret_bb,
                false_bb: next_bb,
                line: None,
            },
            catch_handlers: Vec::new(),
        });
        blocks.push(BasicBlock {
            id: ret_bb,
            insns: vec![Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: v3,
                    value: (i + 1) as i32,
                },
            }],
            terminator: Terminator::Return(Some(v3), None),
            catch_handlers: Vec::new(),
        });
    }

    let canonical_name = cand.name.replace('/', ".").replace('$', ".");
    let v_msg = ValueId(5);
    blocks.push(BasicBlock {
        id: iae_bb,
        insns: vec![
            Stmt {
                line: None,
                insn: IrInsn::ConstString {
                    dst: v2,
                    value: format!("No enum constant {canonical_name}."),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: Some(v_msg),
                    kind: DexInvokeKind::Virtual,
                    owner: "java/lang/String".to_owned(),
                    name: "concat".to_owned(),
                    descriptor: "(Ljava/lang/String;)Ljava/lang/String;".to_owned(),
                    args: vec![v2, v0],
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::NewInstance {
                    dst: v4,
                    class_desc: "Ljava/lang/IllegalArgumentException;".to_owned(),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Direct,
                    owner: "java/lang/IllegalArgumentException".to_owned(),
                    name: "<init>".to_owned(),
                    descriptor: "(Ljava/lang/String;)V".to_owned(),
                    args: vec![v4, v_msg],
                },
            },
        ],
        terminator: Terminator::Throw(v4, None),
        catch_handlers: Vec::new(),
    });

    make_static_util_method(
        name,
        "(Ljava/lang/String;)I".to_owned(),
        1,
        vec![
            IrType::Ref("Ljava/lang/String;".to_owned()),
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
            IrType::Ref("Ljava/lang/String;".to_owned()),
            IrType::Int,
            IrType::Ref("Ljava/lang/IllegalArgumentException;".to_owned()),
            IrType::Ref("Ljava/lang/String;".to_owned()),
        ],
        blocks,
    )
}

fn build_local_field_method(name: String, cand: &CandidateEnum, field_name: &str) -> IrMethod {
    let field_desc = &cand.instance_fields[field_name];
    let ret_ir_ty = IrType::from_descriptor(field_desc)
        .expect("enum field descriptor must produce valid IrType");
    let v0 = ValueId(0);
    let v1 = ValueId(1);
    let v2 = ValueId(2);
    let k = cand.constants.len();
    let default_bb = BlockId((k + 1) as u32);
    let cases: Vec<(i32, BlockId)> = (0..k).map(|i| ((i + 1) as i32, BlockId((i + 1) as u32))).collect();

    let mut blocks = Vec::with_capacity(k + 2);
    blocks.push(BasicBlock {
        id: BlockId(0),
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: v0,
                slot_offset: 0,
                ty: IrType::Int,
            },
        }],
        terminator: Terminator::Switch {
            value: v0,
            cases,
            default_bb,
            line: None,
        },
        catch_handlers: Vec::new(),
    });

    for (i, c) in cand.constants.iter().enumerate() {
        let fc = &c.field_values[field_name];
        let insn = fc
            .to_insn(v1, field_desc)
            .expect("verified enum constant field must materialize as IR const");
        blocks.push(BasicBlock {
            id: BlockId((i + 1) as u32),
            insns: vec![Stmt { line: None, insn }],
            terminator: Terminator::Return(Some(v1), None),
            catch_handlers: Vec::new(),
        });
    }
    blocks.push(build_throw_npe_block(default_bb, v2, None));

    make_static_util_method(
        name,
        format!("(I){field_desc}"),
        1,
        vec![
            IrType::Int,
            ret_ir_ty,
            IrType::Ref("Ljava/lang/NullPointerException;".to_owned()),
        ],
        blocks,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IrField;
    use crate::opt::ACC_PRIVATE;

    fn mk_enum_class(name: &str, consts: &[(&str, Option<i32>)], keep_flags: KeepFlags) -> IrClass {
        let desc = format!("L{name};");
        let arr_desc = format!("[{desc}");
        let mut fields: Vec<IrField> = consts
            .iter()
            .map(|(cname, _)| IrField {
                access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_ENUM,
                name: (*cname).to_owned(),
                descriptor: desc.clone(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            })
            .collect();
        fields.push(IrField {
            access_flags: ACC_PRIVATE | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
            name: "$VALUES".to_owned(),
            descriptor: arr_desc.clone(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });

        let has_payload = consts.iter().any(|(_, p)| p.is_some());
        let init_desc = if has_payload {
            "(Ljava/lang/String;II)V".to_owned()
        } else {
            "(Ljava/lang/String;I)V".to_owned()
        };
        if has_payload {
            fields.push(IrField {
                access_flags: ACC_PUBLIC | ACC_FINAL,
                name: "code".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            });
        }

        let mut init_insns = vec![
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(0),
                    slot_offset: 0,
                    ty: IrType::Ref(desc.clone()),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(1),
                    slot_offset: 1,
                    ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(2),
                    slot_offset: 2,
                    ty: IrType::Int,
                },
            },
        ];
        let mut init_val_types = vec![
            IrType::Ref(desc.clone()),
            IrType::Ref("Ljava/lang/String;".to_owned()),
            IrType::Int,
        ];
        if has_payload {
            init_insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(3),
                    slot_offset: 3,
                    ty: IrType::Int,
                },
            });
            init_val_types.push(IrType::Int);
        }
        init_insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: "java/lang/Enum".to_owned(),
                name: "<init>".to_owned(),
                descriptor: "(Ljava/lang/String;I)V".to_owned(),
                args: vec![ValueId(0), ValueId(1), ValueId(2)],
            },
        });
        if has_payload {
            init_insns.push(Stmt {
                line: None,
                insn: IrInsn::PutField {
                    src: ValueId(3),
                    object: ValueId(0),
                    owner: name.to_owned(),
                    name: "code".to_owned(),
                    descriptor: "I".to_owned(),
                    kind: RegKind::Prim32,
                },
            });
        }

        let init_m = IrMethod {
            access_flags: ACC_SYNTHETIC,
            name: "<init>".to_owned(),
            descriptor: init_desc.clone(),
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
            value_types: init_val_types,
            ins_size: if has_payload { 4 } else { 3 },
        };

        let mut clinit_insns = Vec::new();
        let mut clinit_vtypes = Vec::new();
        for (ord, (cname, payload)) in consts.iter().enumerate() {
            let obj = alloc_ir_val(IrType::Ref(desc.clone()), &mut clinit_vtypes);
            let s_v = alloc_ir_val(IrType::Ref("Ljava/lang/String;".to_owned()), &mut clinit_vtypes);
            let o_v = alloc_ir_val(IrType::Int, &mut clinit_vtypes);
            clinit_insns.push(Stmt {
                line: None,
                insn: IrInsn::NewInstance {
                    dst: obj,
                    class_desc: desc.clone(),
                },
            });
            clinit_insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstString {
                    dst: s_v,
                    value: (*cname).to_owned(),
                },
            });
            clinit_insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: o_v,
                    value: ord as i32,
                },
            });
            let mut ctor_args = vec![obj, s_v, o_v];
            if let Some(p) = payload {
                let p_v = alloc_ir_val(IrType::Int, &mut clinit_vtypes);
                clinit_insns.push(Stmt {
                    line: None,
                    insn: IrInsn::ConstInt { dst: p_v, value: *p },
                });
                ctor_args.push(p_v);
            }
            clinit_insns.push(Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Direct,
                    owner: name.to_owned(),
                    name: "<init>".to_owned(),
                    descriptor: init_desc.clone(),
                    args: ctor_args,
                },
            });
            clinit_insns.push(Stmt {
                line: None,
                insn: IrInsn::PutStatic {
                    src: obj,
                    owner: name.to_owned(),
                    name: (*cname).to_owned(),
                    descriptor: desc.clone(),
                    kind: RegKind::Ref,
                },
            });
        }
        let clinit_m = IrMethod {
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
                insns: clinit_insns,
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: clinit_vtypes,
            ins_size: 0,
        };

        let values_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "values".to_owned(),
            descriptor: format!("(){arr_desc}"),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
            mapped_lines: Vec::new(),
            blocks: Vec::new(),
            value_types: Vec::new(),
            ins_size: 0,
        };
        let value_of_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "valueOf".to_owned(),
            descriptor: format!("(Ljava/lang/String;){desc}"),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
            mapped_lines: Vec::new(),
            blocks: Vec::new(),
            value_types: Vec::new(),
            ins_size: 1,
        };

        IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL | ACC_ENUM,
            name: name.to_owned(),
            super_name: Some("java/lang/Enum".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags,
            fields,
            methods: vec![clinit_m, init_m, values_m, value_of_m],
        }
    }

    #[test]
    fn unboxes_simple_and_payload_enums_and_rewrites_intrinsics() {
        let color = mk_enum_class("p/Color", &[("RED", None), ("GREEN", None)], KeepFlags::REACHABLE);
        let mode = mk_enum_class("p/Mode", &[("FAST", Some(10)), ("SLOW", Some(20))], KeepFlags::REACHABLE);

        let caller = IrClass {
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
            keep_flags: KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "use".to_owned(),
                descriptor: "(Lp/Color;Lp/Mode;)I".to_owned(),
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
                                ty: IrType::Ref("Lp/Color;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Lp/Mode;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(2),
                                value: "c".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "kotlin/jvm/internal/Intrinsics".to_owned(),
                                name: "checkNotNullParameter".to_owned(),
                                descriptor: "(Ljava/lang/Object;Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(0), ValueId(2)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetStatic {
                                dst: ValueId(3),
                                owner: "p/Color".to_owned(),
                                name: "GREEN".to_owned(),
                                descriptor: "Lp/Color;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Static,
                                owner: "kotlin/jvm/internal/Intrinsics".to_owned(),
                                name: "areEqual".to_owned(),
                                descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)Z".to_owned(),
                                args: vec![ValueId(0), ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(5)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Color".to_owned(),
                                name: "name".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(3)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(6),
                                object: ValueId(1),
                                owner: "p/Mode".to_owned(),
                                name: "code".to_owned(),
                                descriptor: "I".to_owned(),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(6)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/Color;".to_owned()),
                    IrType::Ref("Lp/Mode;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Lp/Color;".to_owned()),
                    IrType::Int,
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 2,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![color, mode, caller],
        };
        unbox_enums(&mut prog, &ExternalHierarchy::default());

        assert!(!prog.classes.iter().any(|c| c.name == "p/Color" || c.name == "p/Mode"));
        assert!(prog.classes.iter().any(|c| c.name == SHARED_UTIL_NAME));
        let local_util = prog
            .classes
            .iter()
            .find(|c| c.name.contains("$r8x$EnumUnboxingLocalUtility$"))
            .expect("missing local utility");
        assert!(local_util.methods.iter().any(|m| m.name.starts_with("name$")));
        assert!(local_util.methods.iter().any(|m| m.name.contains("$code")));

        let main = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        let use_m = &main.methods[0];
        assert_eq!(use_m.descriptor, "(II)I");
        let insns = &use_m.blocks[0].insns;
        assert!(insns.iter().any(|s| matches!(s.insn, IrInsn::ConstInt { value: 2, .. })));
        assert!(insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke { owner, name, descriptor, .. }
                if owner == SHARED_UTIL_NAME && name == "areEqual" && descriptor == "(II)Z"
        )));
    }

    #[test]
    fn disqualifies_escaping_kept_annotated_and_colliding_enums() {
        let escaped = mk_enum_class("p/Escaped", &[("A", None)], KeepFlags::REACHABLE);
        let kept = mk_enum_class("p/Kept", &[("A", None)], KeepFlags::KEPT_ROOT);
        let mut annotated = mk_enum_class("p/Annotated", &[("A", None)], KeepFlags::REACHABLE);
        annotated.annotations.push(r8x_classfile::RawAnnotation {
            visibility: r8x_classfile::AnnotationVisibility::Runtime,
            descriptor: "Lp/CustomAnn;".to_owned(),
            elements: Vec::new(),
        });
        let colliding = mk_enum_class("p/Colliding", &[("A", None)], KeepFlags::REACHABLE);

        let caller = IrClass {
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
            keep_flags: KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![
                // Overload collision: f(I)V and f(Lp/Colliding;)V would collide!
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "f".to_owned(),
                    descriptor: "(I)V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "f".to_owned(),
                    descriptor: "(Lp/Colliding;)V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                },
                // Escape via Object param in external call
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "escape".to_owned(),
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
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(0),
                                    owner: "p/Escaped".to_owned(),
                                    name: "A".to_owned(),
                                    descriptor: "Lp/Escaped;".to_owned(),
                                    kind: RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Static,
                                    owner: "p/Ext".to_owned(),
                                    name: "sink".to_owned(),
                                    descriptor: "(Ljava/lang/Object;)V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lp/Escaped;".to_owned())],
                    ins_size: 0,
                },
            ],
        };

        let mut prog = IrProgram {
            classes: vec![escaped, kept, annotated, colliding, caller],
        };
        unbox_enums(&mut prog, &ExternalHierarchy::default());

        assert!(prog.classes.iter().any(|c| c.name == "p/Escaped"));
        assert!(prog.classes.iter().any(|c| c.name == "p/Kept"));
        assert!(prog.classes.iter().any(|c| c.name == "p/Annotated"));
        assert!(prog.classes.iter().any(|c| c.name == "p/Colliding"));
        assert!(!prog.classes.iter().any(|c| c.name == SHARED_UTIL_NAME));
    }

    #[test]
    fn unboxes_kotlin_enum_with_checkcast_entries_and_disqualifies_when_get_entries_called() {
        let mk_kotlin_enum = |name: &str| {
            let mut cls = mk_enum_class(name, &[("FIRST", None), ("SECOND", None)], KeepFlags::REACHABLE);
            let desc = format!("L{name};");
            let arr_desc = format!("[{desc}");
            cls.fields.push(IrField {
                access_flags: ACC_PRIVATE | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
                name: "$ENTRIES".to_owned(),
                descriptor: "Lkotlin/enums/EnumEntries;".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            });
            // Upgrade <clinit> to a 3-block Goto chain (simulating inlined $values()) + CheckCast + EnumEntriesKt
            let clinit = cls.methods.iter_mut().find(|m| m.name == "<clinit>").unwrap();
            let arr_v = alloc_ir_val(IrType::Ref(arr_desc.clone()), &mut clinit.value_types);
            let len_v = alloc_ir_val(IrType::Int, &mut clinit.value_types);
            let cast_v = alloc_ir_val(IrType::Ref("[Ljava/lang/Enum;".to_owned()), &mut clinit.value_types);
            let ent_v = alloc_ir_val(IrType::Ref("Lkotlin/enums/EnumEntries;".to_owned()), &mut clinit.value_types);
            clinit.blocks[0].terminator = Terminator::Goto(BlockId(1));
            clinit.blocks.push(BasicBlock {
                id: BlockId(1),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt { dst: len_v, value: 2 },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewArray {
                            dst: arr_v,
                            len: len_v,
                            array_desc: arr_desc.clone(),
                        },
                    },
                ],
                terminator: Terminator::Goto(BlockId(2)),
                catch_handlers: Vec::new(),
            });
            clinit.blocks.push(BasicBlock {
                id: BlockId(2),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: arr_v,
                            owner: name.to_owned(),
                            name: "$VALUES".to_owned(),
                            descriptor: arr_desc.clone(),
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::GetStatic {
                            dst: arr_v,
                            owner: name.to_owned(),
                            name: "$VALUES".to_owned(),
                            descriptor: arr_desc,
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::CheckCast {
                            dst: cast_v,
                            value: arr_v,
                            type_desc: "[Ljava/lang/Enum;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ent_v),
                            kind: DexInvokeKind::Static,
                            owner: "kotlin/enums/EnumEntriesKt".to_owned(),
                            name: "enumEntries".to_owned(),
                            descriptor: "([Ljava/lang/Enum;)Lkotlin/enums/EnumEntries;".to_owned(),
                            args: vec![cast_v],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ent_v,
                            owner: name.to_owned(),
                            name: "$ENTRIES".to_owned(),
                            descriptor: "Lkotlin/enums/EnumEntries;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            });
            // Add static getEntries()
            cls.methods.push(IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "getEntries".to_owned(),
                descriptor: "()Lkotlin/enums/EnumEntries;".to_owned(),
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
                        insn: IrInsn::GetStatic {
                            dst: ValueId(0),
                            owner: name.to_owned(),
                            name: "$ENTRIES".to_owned(),
                            descriptor: "Lkotlin/enums/EnumEntries;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lkotlin/enums/EnumEntries;".to_owned())],
                ins_size: 0,
            });
            cls
        };

        let mut unboxed_kt = mk_kotlin_enum("p/KtFree");
        unboxed_kt.keep_flags |= KeepFlags::ART_PROFILE;
        unboxed_kt.methods[0].keep_flags |= KeepFlags::ART_PROFILE | KeepFlags::ART_POST_STARTUP;
        let entries_called_kt = mk_kotlin_enum("p/KtEntriesUsed");
        let caller = IrClass {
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
            keep_flags: KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Lp/KtFree;)I".to_owned(),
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
                                ty: IrType::Ref("Lp/KtFree;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Static,
                                owner: "p/KtEntriesUsed".to_owned(),
                                name: "getEntries".to_owned(),
                                descriptor: "()Lkotlin/enums/EnumEntries;".to_owned(),
                                args: Vec::new(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/KtFree".to_owned(),
                                name: "ordinal".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/KtFree;".to_owned()),
                    IrType::Ref("Lkotlin/enums/EnumEntries;".to_owned()),
                    IrType::Int,
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![unboxed_kt, entries_called_kt, caller],
        };
        unbox_enums(&mut prog, &ExternalHierarchy::default());

        assert!(!prog.classes.iter().any(|c| c.name == "p/KtFree"));
        assert!(prog.classes.iter().any(|c| c.name == "p/KtEntriesUsed"));
        let shared = prog
            .classes
            .iter()
            .find(|c| c.name == "$r8x$EnumUnboxingSharedUtility")
            .expect("shared enum utility");
        assert!(shared.keep_flags.contains(KeepFlags::ART_PROFILE));
        assert!(
            shared.methods[0]
                .keep_flags
                .contains(KeepFlags::ART_PROFILE | KeepFlags::ART_POST_STARTUP)
        );
        let main = prog.classes.iter().find(|c| c.name == "p/Main").unwrap();
        assert_eq!(main.methods[0].descriptor, "(I)I");
    }

    #[test]
    fn value_of_helper_formats_canonical_enum_name_with_constant_name_in_iae() {
        let cand = CandidateEnum {
            name: "p/Main$Mode".to_owned(),
            desc: "Lp/Main$Mode;".to_owned(),
            arr_desc: "[Lp/Main$Mode;".to_owned(),
            constants: vec![EnumConstantInfo {
                field_name: "FAST".to_owned(),
                runtime_name: "FAST".to_owned(),
                ordinal: 0,
                field_values: FxHashMap::default(),
            }],
            const_field_to_ord: FxHashMap::default(),
            instance_fields: FxHashMap::default(),
            getters: FxHashMap::default(),
            boilerplate_methods: FxHashSet::default(),
        };
        let m = build_local_value_of_method("valueOf$0".to_owned(), &cand);
        let iae_blk = m.blocks.last().unwrap();
        let has_prefix = iae_blk.insns.iter().any(|s| {
            matches!(&s.insn, IrInsn::ConstString { value, .. } if value == "No enum constant p.Main.Mode.")
        });
        let has_concat = iae_blk.insns.iter().any(|s| {
            matches!(
                &s.insn,
                IrInsn::Invoke {
                    owner,
                    name,
                    args,
                    ..
                } if owner == "java/lang/String" && name == "concat" && args.len() == 2 && args[1] == ValueId(0)
            )
        });
        assert!(has_prefix && has_concat, "IAE block must concatenate constant name: {:?}", iae_blk.insns);
    }

    #[test]
    fn class_only_art_profile_on_unboxed_enum_does_not_emit_flagless_method_rules() {
        let e = mk_enum_class(
            "p/Flagless",
            &[("A", None), ("B", None)],
            KeepFlags::REACHABLE | KeepFlags::ART_PROFILE,
        );
        let caller = IrClass {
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
            keep_flags: KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "run".to_owned(),
                descriptor: "(Lp/Flagless;)Ljava/lang/String;".to_owned(),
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
                                ty: IrType::Ref("Lp/Flagless;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Virtual,
                                owner: "p/Flagless".to_owned(),
                                name: "name".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/Flagless;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 1,
            }],
        };

        let mut prog = IrProgram {
            classes: vec![e, caller],
        };
        unbox_enums(&mut prog, &ExternalHierarchy::default());

        assert!(!prog.classes.iter().any(|c| c.name == "p/Flagless"));
        let local = prog
            .classes
            .iter()
            .find(|c| c.name == "$r8x$EnumUnboxingLocalUtility$0")
            .expect("local enum utility");
        assert!(local.keep_flags.contains(KeepFlags::ART_PROFILE));
        for m in &local.methods {
            assert!(
                !m.keep_flags.intersects(KeepFlags::ART_METHOD_FLAGS),
                "utility method {} must not inherit bare ART_PROFILE without H/S/P: {:?}",
                m.name,
                m.keep_flags
            );
        }
        let rules = crate::art_profile::residual_art_profile(&prog);
        assert_eq!(rules, vec!["L$r8x$EnumUnboxingLocalUtility$0;".to_owned()]);
    }
}
