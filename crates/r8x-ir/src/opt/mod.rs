//! Option-A IR optimizer (`-assume*`, constant/branch DCE, access widening, devirtualization,
//! targeted inlining, stateless lambda deduplication/merging, and post-opt pruning).

pub mod access;
pub mod arg_prune;
pub mod assume;
pub mod class_merge;
pub mod const_dce;
pub mod devirt;
pub mod enum_unbox;
pub mod inline;
pub mod lambda_merge;
pub mod outline;
pub mod prune;
pub mod staticize;

use crate::ir::{
    AnnotationVisibility, ArrayElemKind, BlockId, ConstValue, ExternalHierarchy, IrInsn, IrMethod,
    IrProgram, IrType, PrimKind, Terminator, ValueId, parse_method_descriptor,
};
use r8x_proguard::RuleSet;
use r8x_symbols::KeepFlags;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

pub const ACC_PUBLIC: u16 = 0x0001;
pub const ACC_PRIVATE: u16 = 0x0002;
pub const ACC_PROTECTED: u16 = 0x0004;
pub const ACC_STATIC: u16 = 0x0008;
pub const ACC_FINAL: u16 = 0x0010;
pub const ACC_SYNCHRONIZED: u16 = 0x0020;
pub const ACC_NATIVE: u16 = 0x0100;
pub const ACC_INTERFACE: u16 = 0x0200;
pub const ACC_ABSTRACT: u16 = 0x0400;
pub const ACC_SYNTHETIC: u16 = 0x1000;
pub const ACC_ANNOTATION: u16 = 0x2000;

/// Returns `true` if a non-final class/interface is matched by a keep rule without
/// `allowoptimization`, meaning external code (e.g. dynamically loaded DEXes or proxies) may
/// subclass/implement it at runtime and closed-world hierarchy assumptions do not hold.
#[inline]
pub(crate) fn is_open_world_class(access_flags: u16, keep_flags: KeepFlags) -> bool {
    if (access_flags & (ACC_INTERFACE | ACC_FINAL)) == ACC_FINAL {
        return false;
    }
    keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::NO_INLINE)
        && !keep_flags.contains(KeepFlags::ALLOW_OPTIMIZATION)
}

/// Returns `true` if a non-static, non-private, non-final method is matched by a keep rule
/// without `allowoptimization`, preventing closed-world devirtualization of calls through it.
#[inline]
pub(crate) fn is_open_world_method(access_flags: u16, keep_flags: KeepFlags) -> bool {
    if (access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_FINAL)) != 0 {
        return false;
    }
    keep_flags.intersects(KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::NO_INLINE)
        && !keep_flags.contains(KeepFlags::ALLOW_OPTIMIZATION)
}

/// Execute Option-A optimizations over `program` according to `rules` and `ext`.
pub fn optimize_program(program: &mut IrProgram, rules: &RuleSet, ext: &ExternalHierarchy) {
    optimize_program_with_mode(program, rules, ext, false);
}

/// Strip DEX-non-emitted `BUILD` (`CLASS`-retention) annotations, unkept `DebugMetadata` in Full Mode,
/// and unkept `kotlin/Metadata` (when obfuscating) immediately after `-assume*` rules so downstream
/// static-only merging, class staticization, lambda merging, and enum unboxing see clean shapes.
pub fn strip_non_semantic_annotations(program: &mut IrProgram, rules: &RuleSet, full_mode: bool) {
    let strip_debug_metadata = full_mode && !rules.dont_obfuscate;
    let strip_kotlin_metadata = !rules.dont_obfuscate;
    let keep_build_anns = rules.keeps_attribute_explicit("RuntimeInvisibleAnnotations");
    let keep_build_param_anns =
        rules.keeps_attribute_explicit("RuntimeInvisibleParameterAnnotations");

    for cls in &mut program.classes {
        let is_kept_root = cls.keep_flags.contains(KeepFlags::KEPT_ROOT);
        let is_pinned_cls = cls
            .keep_flags
            .intersects(KeepFlags::KEEP_METADATA | KeepFlags::PIN_NAME);

        cls.annotations.retain(|ann| {
            if ann.visibility == AnnotationVisibility::Build
                && (!keep_build_anns
                    || ann.descriptor == "Lkotlin/jvm/internal/SourceDebugExtension;")
            {
                return false;
            }
            if strip_debug_metadata
                && !is_kept_root
                && ann.descriptor == "Lkotlin/coroutines/jvm/internal/DebugMetadata;"
            {
                return false;
            }
            if strip_kotlin_metadata
                && !is_pinned_cls
                && ann.descriptor == "Lkotlin/Metadata;"
            {
                return false;
            }
            true
        });

        if !keep_build_anns {
            for f in &mut cls.fields {
                f.annotations
                    .retain(|ann| ann.visibility != AnnotationVisibility::Build);
            }
        }
        for m in &mut cls.methods {
            if !keep_build_anns {
                m.annotations
                    .retain(|ann| ann.visibility != AnnotationVisibility::Build);
            }
            if !keep_build_param_anns {
                for slot in &mut m.parameter_annotations {
                    slot.retain(|ann| ann.visibility != AnnotationVisibility::Build);
                }
                if m.parameter_annotations.iter().all(|v| v.is_empty()) {
                    m.parameter_annotations.clear();
                }
            }
        }
    }
}

/// Execute Option-A optimizations over `program` according to `rules`, `ext`, and R8 mode.
pub fn optimize_program_with_mode(
    program: &mut IrProgram,
    rules: &RuleSet,
    ext: &ExternalHierarchy,
    full_mode: bool,
) {
    if rules.dont_optimize {
        if !rules.assume_rules.is_empty() {
            let side_effect_free_clinits = assume::fold_assume_rules(program, rules, ext);
            if !rules.dont_shrink {
                let pure_clinits = compute_pure_clinit_classes(program, &side_effect_free_clinits);
                prune::prune_dead_ir_with_pure_clinits(program, ext, &pure_clinits);
            }
        }
        if rules.allow_access_modification {
            access::widen_access(program, rules, ext);
        }
        return;
    }

    let detail = std::env::var_os("R8X_TIMING_DETAIL").is_some();
    let optimize_null_checks = full_mode || !rules.dont_obfuscate;
    let opt_null_early = const_dce::ConstDceOptions {
        drop_redundant_null_checks: optimize_null_checks,
        lower_null_checks_to_get_class: false,
        skip_entry_const_hoist: true,
    };
    let opt_null_late = const_dce::ConstDceOptions {
        drop_redundant_null_checks: optimize_null_checks,
        lower_null_checks_to_get_class: optimize_null_checks,
        skip_entry_const_hoist: true,
    };
    let opt_null_final = const_dce::ConstDceOptions {
        skip_entry_const_hoist: false,
        ..opt_null_late
    };

    let mut t0 = std::time::Instant::now();
    let side_effect_free_clinits = assume::fold_assume_rules(program, rules, ext);
    let ms_assume = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    strip_non_semantic_annotations(program, rules, full_mode);
    let ms_strip_ann = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    let pure_clinits_early = compute_pure_clinit_classes(program, &side_effect_free_clinits);
    const_dce::propagate_and_dce_with_options(program, &pure_clinits_early, ext, opt_null_early);
    const_dce::promote_clinit_constants_and_strip_empty(program);
    let ms_const1 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    prune::prune_dead_ir_with_pure_clinits(program, ext, &pure_clinits_early);
    let ms_prune1 = t0.elapsed().as_millis();
    let ms_const1b = 0u128;

    t0 = std::time::Instant::now();
    access::widen_access(program, rules, ext);
    let ms_access = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    devirt::devirtualize_program(program, ext);
    devirt::rebind_inherited_invokes(program, ext);
    let ms_devirt1 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    inline::inline_program_with_options(program, ext, &pure_clinits_early, 2, opt_null_early);
    let ms_inline1 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    arg_prune::prune_dead_and_const_params_with_options(program, ext, false, false, false);
    let ms_arg_prune1 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    let pure_clinits_const2 = compute_pure_clinit_classes(program, &side_effect_free_clinits);
    const_dce::propagate_and_dce_with_options(program, &pure_clinits_const2, ext, opt_null_early);
    const_dce::promote_clinit_constants_and_strip_empty(program);
    devirt::devirtualize_program(program, ext);
    prune::prune_dead_ir_with_pure_clinits(program, ext, &pure_clinits_const2);
    let ms_const2 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    staticize::staticize_singletons(program, ext);
    let ms_staticize = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    lambda_merge::dedup_and_merge_stateless_lambdas(program);
    let ms_lambda = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    class_merge::vertical_class_merge(program, ext);
    let ms_vmerge = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    class_merge::horizontal_class_merge(program, ext);
    let ms_hmerge = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    enum_unbox::unbox_enums(program, ext);
    let ms_eunbox = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    devirt::devirtualize_program(program, ext);
    devirt::rebind_inherited_invokes(program, ext);
    let ms_devirt2 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    let pure_clinits_late = compute_pure_clinit_classes(program, &side_effect_free_clinits);
    inline::inline_program_with_options(program, ext, &pure_clinits_late, 1, opt_null_late);
    let ms_inline2 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    arg_prune::prune_dead_and_const_params_with_options(program, ext, true, true, true);
    let ms_arg_prune2 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    outline::fold_string_builders(program);
    let ms_sb_fold = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    let pure_clinits_const3 = compute_pure_clinit_classes(program, &side_effect_free_clinits);
    const_dce::propagate_and_dce_with_options(program, &pure_clinits_const3, ext, opt_null_late);
    const_dce::promote_clinit_constants_and_strip_empty(program);
    let ms_const3 = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    outline::outline_repeated_sequences(program, ext);
    let ms_outline = t0.elapsed().as_millis();

    t0 = std::time::Instant::now();
    let pure_clinits_end = compute_pure_clinit_classes(program, &side_effect_free_clinits);
    const_dce::propagate_and_dce_with_options(program, &pure_clinits_end, ext, opt_null_final);
    const_dce::promote_clinit_constants_and_strip_empty(program);
    prune::prune_dead_ir_with_pure_clinits(program, ext, &pure_clinits_end);
    devirt::rebind_inherited_invokes(program, ext);
    let ms_prune2 = t0.elapsed().as_millis();

    // Re-widen any synthetic classes/members emitted by lambda_merge, vmerge, hmerge, enum_unbox,
    // or outline before Full Mode root-package repackaging.
    if rules.allow_access_modification {
        access::widen_access(program, rules, ext);
    }

    if detail {
        eprintln!(
            "[r8x:opt] assume={}ms strip_ann={}ms const1={}ms prune1={}ms const1b={}ms access={}ms devirt1={}ms inline1={}ms arg_prune1={}ms const2={}ms staticize={}ms lambda={}ms vmerge={}ms hmerge={}ms eunbox={}ms devirt2={}ms inline2={}ms arg_prune2={}ms sb_fold={}ms const3={}ms outline={}ms prune2={}ms",
            ms_assume,
            ms_strip_ann,
            ms_const1,
            ms_prune1,
            ms_const1b,
            ms_access,
            ms_devirt1,
            ms_inline1,
            ms_arg_prune1,
            ms_const2,
            ms_staticize,
            ms_lambda,
            ms_vmerge,
            ms_hmerge,
            ms_eunbox,
            ms_devirt2,
            ms_inline2,
            ms_arg_prune2,
            ms_sb_fold,
            ms_const3,
            ms_outline,
            ms_prune2
        );
    }
}

/// Compute classes whose `<clinit>` has no observable side effects (including pure object
/// allocations via pure constructors and calls to 1-block pure constant getters).
pub(crate) fn is_pure_jdk_class(owner: &str) -> bool {
    matches!(
        owner,
        "java/lang/Object"
            | "java/lang/StringBuilder"
            | "java/util/ArrayDeque"
            | "java/util/ArrayList"
            | "java/util/HashMap"
            | "java/util/HashSet"
            | "java/util/IdentityHashMap"
            | "java/util/LinkedHashMap"
            | "java/util/LinkedHashSet"
            | "java/util/WeakHashMap"
            | "java/util/concurrent/ConcurrentHashMap"
            | "java/util/concurrent/CopyOnWriteArrayList"
            | "java/util/concurrent/atomic/AtomicBoolean"
            | "java/util/concurrent/atomic/AtomicInteger"
            | "java/util/concurrent/atomic/AtomicLong"
            | "java/util/concurrent/atomic/AtomicReference"
    )
}

pub(crate) fn is_pure_jdk_ctor(owner: &str, descriptor: &str) -> bool {
    match owner {
        "java/lang/Object" => descriptor == "()V",
        "java/util/concurrent/atomic/AtomicBoolean" => matches!(descriptor, "()V" | "(Z)V"),
        "java/util/concurrent/atomic/AtomicInteger" => matches!(descriptor, "()V" | "(I)V"),
        "java/util/concurrent/atomic/AtomicLong" => matches!(descriptor, "()V" | "(J)V"),
        "java/util/concurrent/atomic/AtomicReference" => {
            matches!(descriptor, "()V" | "(Ljava/lang/Object;)V")
        }
        "java/lang/StringBuilder"
        | "java/util/ArrayDeque"
        | "java/util/ArrayList"
        | "java/util/HashMap"
        | "java/util/HashSet"
        | "java/util/IdentityHashMap"
        | "java/util/LinkedHashMap"
        | "java/util/LinkedHashSet"
        | "java/util/WeakHashMap"
        | "java/util/concurrent/ConcurrentHashMap"
        | "java/util/concurrent/CopyOnWriteArrayList" => descriptor == "()V",
        _ => false,
    }
}

fn is_same_or_prog_super(
    cls: &crate::ir::IrClass,
    owner: &str,
    program: &IrProgram,
    cls_by_name: &FxHashMap<&str, usize>,
) -> bool {
    let mut cur: Option<&str> = Some(cls.name.as_str());
    for _ in 0..64 {
        let Some(name) = cur else {
            return false;
        };
        if name == owner {
            return true;
        }
        cur = cls_by_name
            .get(name)
            .and_then(|&idx| program.classes[idx].super_name.as_deref());
    }
    false
}

/// Compute `(cls_name, init_descriptor) -> required_nonnull_arg_mask` for constructors guaranteed
/// to only write `this` fields, null-check specified arguments, and call pure `<init>` delegates.
pub(crate) fn compute_pure_ctors(program: &IrProgram) -> FxHashMap<(String, String), u64> {
    let cls_by_name = build_class_index(program);
    let eval_pure_ctor_mask = |cls: &crate::ir::IrClass,
                               m: &IrMethod,
                               prev_pure: Option<&FxHashMap<(&str, &str), u64>>|
     -> Option<u64> {
        let valid_super = cls.super_name.as_deref() == Some("java/lang/Object")
            || cls
                .super_name
                .as_deref()
                .is_some_and(|s| cls_by_name.contains_key(s));
        if !valid_super
            || m.name != "<init>"
            || (m.access_flags & (ACC_NATIVE | ACC_SYNCHRONIZED)) != 0
            || m.blocks.len() != 1
            || !m.blocks[0].catch_handlers.is_empty()
            || !matches!(m.blocks[0].terminator, Terminator::Return(None, _))
        {
            return None;
        }

        let mut slot_to_arg_idx: FxHashMap<u16, usize> = FxHashMap::default();
        slot_to_arg_idx.insert(0, 0);
        if let Some((params, _)) = parse_method_descriptor(&m.descriptor) {
            let mut slot = 1u16;
            for (pi, &p) in params.iter().enumerate() {
                slot_to_arg_idx.insert(slot, pi + 1);
                slot += if matches!(p, "J" | "D") { 2 } else { 1 };
            }
        }

        let defs = count_value_defs(m);
        let uses = count_value_uses(m);
        let mut this_v = None;
        let mut param_arg_idx: FxHashMap<ValueId, usize> = FxHashMap::default();
        let mut known_nn_local: FxHashSet<ValueId> = FxHashSet::default();
        for stmt in &m.blocks[0].insns {
            match &stmt.insn {
                IrInsn::Param {
                    dst, slot_offset, ..
                } if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 => {
                    if *slot_offset == 0 {
                        if this_v.is_some() {
                            return None;
                        }
                        this_v = Some(*dst);
                        known_nn_local.insert(*dst);
                    } else if let Some(&arg_idx) = slot_to_arg_idx.get(slot_offset)
                        && (1..64).contains(&arg_idx)
                    {
                        param_arg_idx.insert(*dst, arg_idx);
                    }
                }
                IrInsn::ConstString { dst, .. } | IrInsn::ConstClass { dst, .. }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    known_nn_local.insert(*dst);
                }
                _ => {}
            }
        }
        let tv = this_v?;

        let mut req_nn_mask = 0u64;
        for stmt in &m.blocks[0].insns {
            match &stmt.insn {
                IrInsn::Param { .. }
                | IrInsn::ConstInt { .. }
                | IrInsn::ConstLong { .. }
                | IrInsn::ConstFloat { .. }
                | IrInsn::ConstDouble { .. }
                | IrInsn::ConstNull { .. }
                | IrInsn::ConstString { .. }
                | IrInsn::ConstClass { .. }
                | IrInsn::Copy { .. }
                | IrInsn::Unary { .. }
                | IrInsn::CmpLong { .. }
                | IrInsn::CmpFloat { .. }
                | IrInsn::CmpDouble { .. } => {}
                IrInsn::Binary { op, .. }
                    if !matches!(op, crate::ir::BinOp::Div | crate::ir::BinOp::Rem) => {}
                IrInsn::PutField { object, owner, .. }
                    if *object == tv
                        && is_same_or_prog_super(cls, owner, program, &cls_by_name) => {}
                IrInsn::Invoke {
                    dst,
                    kind: crate::ir::DexInvokeKind::Virtual,
                    owner,
                    name,
                    descriptor,
                    args,
                } if owner == "java/lang/Object"
                    && name == "getClass"
                    && descriptor == "()Ljava/lang/Class;"
                    && args.len() == 1
                    && dst.is_none_or(|d| uses.get(d.0 as usize).copied().unwrap_or(0) == 0) =>
                {
                    let &k = param_arg_idx.get(&args[0])?;
                    req_nn_mask |= 1u64 << k;
                }
                IrInsn::Invoke {
                    dst: None,
                    kind: crate::ir::DexInvokeKind::Static,
                    owner,
                    name,
                    args,
                    ..
                } if owner == "kotlin/jvm/internal/Intrinsics"
                    && matches!(
                        name.as_str(),
                        "checkNotNullParameter"
                            | "checkParameterIsNotNull"
                            | "checkNotNullExpressionValue"
                            | "checkNotNull"
                    )
                    && !args.is_empty() =>
                {
                    let &k = param_arg_idx.get(&args[0])?;
                    req_nn_mask |= 1u64 << k;
                }
                IrInsn::Invoke {
                    dst,
                    kind: crate::ir::DexInvokeKind::Static,
                    owner,
                    name,
                    args,
                    ..
                } if owner == "java/util/Objects"
                    && name == "requireNonNull"
                    && !args.is_empty()
                    && dst.is_none_or(|d| uses.get(d.0 as usize).copied().unwrap_or(0) == 0) =>
                {
                    let &k = param_arg_idx.get(&args[0])?;
                    req_nn_mask |= 1u64 << k;
                }
                IrInsn::Invoke {
                    dst: None,
                    kind: crate::ir::DexInvokeKind::Direct,
                    owner,
                    name,
                    descriptor,
                    args,
                } if name == "<init>"
                    && args.first().copied() == Some(tv)
                    && !args[1..].contains(&tv) =>
                {
                    if owner == "java/lang/Object" && descriptor == "()V" && args.len() == 1 {
                        continue;
                    }
                    let prev = prev_pure?;
                    if owner != &cls.name && cls.super_name.as_deref() != Some(owner.as_str()) {
                        return None;
                    }
                    let &callee_mask = prev.get(&(owner.as_str(), descriptor.as_str()))?;
                    for j in 1usize..64 {
                        if (callee_mask & (1u64 << j)) != 0 {
                            let &arg_v = args.get(j)?;
                            if !known_nn_local.contains(&arg_v) {
                                let &k = param_arg_idx.get(&arg_v)?;
                                req_nn_mask |= 1u64 << k;
                            }
                        }
                    }
                }
                _ => return None,
            }
        }
        Some(req_nn_mask)
    };

    use rayon::prelude::*;
    let mut pure_ctors: FxHashMap<(&str, &str), u64> = FxHashMap::default();
    for round in 0..4 {
        let prev = if round == 0 {
            None
        } else {
            Some(&pure_ctors)
        };
        let newly_found: Vec<((&str, &str), u64)> = program
            .classes
            .par_iter()
            .flat_map_iter(|cls| {
                let cname = cls.name.as_str();
                let pure_ref = &pure_ctors;
                cls.methods.iter().filter_map(move |m| {
                    if m.name != "<init>"
                        || pure_ref.contains_key(&(cname, m.descriptor.as_str()))
                    {
                        return None;
                    }
                    eval_pure_ctor_mask(cls, m, prev).map(|mask| ((cname, m.descriptor.as_str()), mask))
                })
            })
            .collect();
        if newly_found.is_empty() {
            break;
        }
        pure_ctors.extend(newly_found);
    }

    pure_ctors
        .into_iter()
        .map(|((c, d), mask)| ((c.to_owned(), d.to_owned()), mask))
        .collect()
}

/// Compute classes whose `<clinit>` is guaranteed side-effect-free (can be elided/reordered safely).
pub fn compute_pure_clinit_classes(
    program: &IrProgram,
    assumed_pure: &FxHashSet<String>,
) -> FxHashSet<String> {
    let cls_by_name = build_class_index(program);
    let pure_ctors = compute_pure_ctors(program);

    // 2. Identify 1-block pure constant getter methods `(cls, name, desc) -> is_static`.
    let mut pure_getters: FxHashMap<(&str, &str, &str), bool> = FxHashMap::default();
    for cls in &program.classes {
        let cls_final = (cls.access_flags & ACC_FINAL) != 0;
        for m in &cls.methods {
            if m.name == "<init>"
                || m.name == "<clinit>"
                || (m.access_flags & (ACC_ABSTRACT | ACC_NATIVE | ACC_SYNCHRONIZED)) != 0
                || ((m.access_flags & (ACC_STATIC | ACC_FINAL | ACC_PRIVATE)) == 0 && !cls_final)
                || m.blocks.len() != 1
                || !m.blocks[0].catch_handlers.is_empty()
                || !matches!(m.blocks[0].terminator, Terminator::Return(Some(_), _))
            {
                continue;
            }
            let ok = m.blocks[0].insns.iter().all(|s| {
                matches!(
                    s.insn,
                    IrInsn::Param { .. }
                        | IrInsn::ConstInt { .. }
                        | IrInsn::ConstLong { .. }
                        | IrInsn::ConstFloat { .. }
                        | IrInsn::ConstDouble { .. }
                        | IrInsn::ConstNull { .. }
                        | IrInsn::ConstString { .. }
                        | IrInsn::Copy { .. }
                )
            });
            if ok {
                pure_getters.insert(
                    (cls.name.as_str(), m.name.as_str(), m.descriptor.as_str()),
                    (m.access_flags & ACC_STATIC) != 0,
                );
            }
        }
    }

    // 3. Identify `static final` fields guaranteed initialized non-null in a 1-block `<clinit>`.
    let mut non_null_final_statics: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    for cls in &program.classes {
        let Some(clinit) = cls.methods.iter().find(|m| m.name == "<clinit>") else {
            continue;
        };
        if clinit.blocks.len() != 1 || !clinit.blocks[0].catch_handlers.is_empty() {
            continue;
        }
        let final_statics: FxHashSet<(&str, &str)> = cls
            .fields
            .iter()
            .filter(|f| (f.access_flags & (ACC_STATIC | ACC_FINAL)) == (ACC_STATIC | ACC_FINAL))
            .map(|f| (f.name.as_str(), f.descriptor.as_str()))
            .collect();
        if final_statics.is_empty() {
            continue;
        }
        let mut nn: FxHashSet<ValueId> = FxHashSet::default();
        for stmt in &clinit.blocks[0].insns {
            match &stmt.insn {
                IrInsn::NewInstance { dst, .. }
                | IrInsn::NewArray { dst, .. }
                | IrInsn::ConstString { dst, .. } => {
                    nn.insert(*dst);
                }
                IrInsn::Copy { dst, src, .. } => {
                    if nn.contains(src) {
                        nn.insert(*dst);
                    } else {
                        nn.remove(dst);
                    }
                }
                IrInsn::PutStatic {
                    src,
                    owner,
                    name,
                    descriptor,
                    ..
                } if owner == &cls.name
                    && final_statics.contains(&(name.as_str(), descriptor.as_str()))
                    && nn.contains(src) =>
                {
                    non_null_final_statics.insert((
                        cls.name.as_str(),
                        name.as_str(),
                        descriptor.as_str(),
                    ));
                }
                other => {
                    if let Some(d) = insn_def(other) {
                        nn.remove(&d);
                    }
                }
            }
        }
    }

    // 4. Seed & fixed-point over `<clinit>` methods (including superclass chain).
    let mut pure = assumed_pure.clone();

    for _round in 0..16 {
        let mut added = false;
        for cls in &program.classes {
            if pure.contains(&cls.name) {
                continue;
            }
            if let Some(sup) = &cls.super_name
                && cls_by_name.contains_key(sup.as_str())
                && !pure.contains(sup)
            {
                continue;
            }
            // JVMS §5.5: initializing a class also initializes any superinterface declaring
            // non-abstract, non-static methods.
            let mut iface_impure = false;
            for iface in &cls.interfaces {
                if let Some(&ii) = cls_by_name.get(iface.as_str()) {
                    let ic = &program.classes[ii];
                    let has_default = ic
                        .methods
                        .iter()
                        .any(|m| (m.access_flags & (ACC_ABSTRACT | ACC_STATIC)) == 0);
                    if has_default && !pure.contains(iface) {
                        iface_impure = true;
                        break;
                    }
                }
            }
            if iface_impure {
                continue;
            }
            let Some(clinit) = cls.methods.iter().find(|m| m.name == "<clinit>") else {
                pure.insert(cls.name.clone());
                added = true;
                continue;
            };
            if clinit.blocks.is_empty() {
                pure.insert(cls.name.clone());
                added = true;
                continue;
            }
            if clinit.blocks.len() != 1
                || !clinit.blocks[0].catch_handlers.is_empty()
                || !matches!(clinit.blocks[0].terminator, Terminator::Return(None, _))
                || (clinit.access_flags & (ACC_NATIVE | ACC_SYNCHRONIZED)) != 0
            {
                continue;
            }
            let mut nn: FxHashSet<ValueId> = FxHashSet::default();
            let mut const_ints: FxHashMap<ValueId, i32> = FxHashMap::default();
            let mut fresh_prim_arrays: FxHashMap<ValueId, i32> = FxHashMap::default();
            let mut fresh_obj_arrays: FxHashMap<ValueId, (&str, i32)> = FxHashMap::default();
            let mut known_str_or_null: FxHashSet<ValueId> = FxHashSet::default();
            let mut ok = true;
            for stmt in &clinit.blocks[0].insns {
                let clear_dst = |d: &ValueId,
                                 nn: &mut FxHashSet<ValueId>,
                                 ci: &mut FxHashMap<ValueId, i32>,
                                 fpa: &mut FxHashMap<ValueId, i32>,
                                 foa: &mut FxHashMap<ValueId, (&str, i32)>,
                                 ksn: &mut FxHashSet<ValueId>| {
                    nn.remove(d);
                    ci.remove(d);
                    fpa.remove(d);
                    foa.remove(d);
                    ksn.remove(d);
                };
                match &stmt.insn {
                    IrInsn::ConstInt { dst, value } => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        const_ints.insert(*dst, *value);
                    }
                    IrInsn::ConstLong { dst, .. }
                    | IrInsn::ConstFloat { dst, .. }
                    | IrInsn::ConstDouble { dst, .. }
                    | IrInsn::Unary { dst, .. }
                    | IrInsn::CmpLong { dst, .. }
                    | IrInsn::CmpFloat { dst, .. }
                    | IrInsn::CmpDouble { dst, .. } => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                    }
                    IrInsn::ConstNull { dst } => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        known_str_or_null.insert(*dst);
                    }
                    IrInsn::Binary { dst, op, .. }
                        if !matches!(op, crate::ir::BinOp::Div | crate::ir::BinOp::Rem) =>
                    {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                    }
                    IrInsn::ConstString { dst, .. } => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        nn.insert(*dst);
                        known_str_or_null.insert(*dst);
                    }
                    IrInsn::ConstClass { dst, .. } => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        nn.insert(*dst);
                    }
                    IrInsn::Copy { dst, src, .. } => {
                        let s_nn = nn.contains(src);
                        let s_ci = const_ints.get(src).copied();
                        let s_fpa = fresh_prim_arrays.get(src).copied();
                        let s_foa = fresh_obj_arrays.get(src).copied();
                        let s_ksn = known_str_or_null.contains(src);
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        if s_nn {
                            nn.insert(*dst);
                        }
                        if let Some(v) = s_ci {
                            const_ints.insert(*dst, v);
                        }
                        if let Some(v) = s_fpa {
                            fresh_prim_arrays.insert(*dst, v);
                        }
                        if let Some(v) = s_foa {
                            fresh_obj_arrays.insert(*dst, v);
                        }
                        if s_ksn {
                            known_str_or_null.insert(*dst);
                        }
                    }
                    IrInsn::PutStatic { owner, .. } if owner == &cls.name => {}
                    IrInsn::GetStatic {
                        dst,
                        owner,
                        name,
                        descriptor,
                        ..
                    } if owner == &cls.name || pure.contains(owner) => {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        if non_null_final_statics.contains(&(
                            owner.as_str(),
                            name.as_str(),
                            descriptor.as_str(),
                        )) {
                            nn.insert(*dst);
                        }
                    }
                    IrInsn::NewInstance { dst, class_desc }
                        if descriptor_to_internal_opt(class_desc)
                            .is_some_and(|c| {
                                c == cls.name || pure.contains(c) || is_pure_jdk_class(c)
                            }) =>
                    {
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        nn.insert(*dst);
                    }
                    IrInsn::NewArray {
                        dst,
                        len,
                        array_desc,
                    } if const_ints.get(len).is_some_and(|&arr_len| arr_len >= 0) => {
                        let arr_len = const_ints[len];
                        clear_dst(dst, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        nn.insert(*dst);
                        if array_desc.len() == 2 && array_desc.starts_with('[') {
                            fresh_prim_arrays.insert(*dst, arr_len);
                        } else if array_desc == "[Ljava/lang/Object;"
                            || array_desc == "[Ljava/lang/String;"
                        {
                            fresh_obj_arrays.insert(*dst, (array_desc.as_str(), arr_len));
                        }
                    }
                    IrInsn::ArrayPut {
                        src,
                        array,
                        index,
                        elem_kind,
                    } if const_ints.get(index).is_some_and(|&idx| {
                        idx >= 0
                            && ((*elem_kind != ArrayElemKind::Object
                                && fresh_prim_arrays.get(array).is_some_and(|&alen| idx < alen))
                                || (*elem_kind == ArrayElemKind::Object
                                    && fresh_obj_arrays.get(array).is_some_and(|&(desc, alen)| {
                                        idx < alen
                                            && (desc == "[Ljava/lang/Object;"
                                                || known_str_or_null.contains(src))
                                    })))
                    }) => {}
                    IrInsn::Invoke {
                        dst: None,
                        kind: crate::ir::DexInvokeKind::Direct,
                        owner,
                        name,
                        descriptor,
                        args,
                    } if name == "<init>"
                        && args.first().is_some_and(|v| nn.contains(v))
                        && (((owner == &cls.name || pure.contains(owner))
                            && pure_ctors
                                .get(&(owner.clone(), descriptor.clone()))
                                .is_some_and(|&req_mask| {
                                    (1usize..64).all(|k| {
                                        (req_mask & (1u64 << k)) == 0
                                            || args.get(k).is_some_and(|v| nn.contains(v))
                                    })
                                }))
                            || is_pure_jdk_ctor(owner, descriptor)) => {}
                    IrInsn::Invoke {
                        dst,
                        kind,
                        owner,
                        name,
                        descriptor,
                        args,
                    } if (owner == &cls.name || pure.contains(owner))
                        && pure_getters
                            .get(&(owner.as_str(), name.as_str(), descriptor.as_str()))
                            .is_some_and(|&is_static| {
                                if is_static {
                                    *kind == crate::ir::DexInvokeKind::Static
                                } else {
                                    *kind != crate::ir::DexInvokeKind::Static
                                        && args.first().is_some_and(|v| nn.contains(v))
                                }
                            }) =>
                    {
                        if let Some(d) = dst {
                            clear_dst(d, &mut nn, &mut const_ints, &mut fresh_prim_arrays, &mut fresh_obj_arrays, &mut known_str_or_null);
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && pure.insert(cls.name.clone()) {
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    pure
}

#[inline]
pub fn package_of(internal: &str) -> &str {
    internal.rsplit_once('/').map_or("", |(pkg, _)| pkg)
}

/// JVMS §5.4.5 method overriding check matching R8 `MethodResolutionResult.isOverriding`.
///
/// Assumes `candidate_holder` is a subclass of `resolved_holder` and both methods share the same
/// `(name, descriptor)`. `static` and `private` methods never override; `public`/`protected`
/// resolved methods are always overridden; package-private resolved methods are overridden only
/// when `candidate_holder` is in the same package as `resolved_holder`.
#[inline]
pub(crate) fn is_overriding(
    resolved_holder: &str,
    resolved_flags: u16,
    candidate_holder: &str,
    candidate_flags: u16,
) -> bool {
    if (candidate_flags & (ACC_STATIC | ACC_PRIVATE)) != 0 {
        return false;
    }
    if (resolved_flags & (ACC_PUBLIC | ACC_PROTECTED)) != 0 {
        return true;
    }
    package_of(resolved_holder) == package_of(candidate_holder)
}

#[inline]
pub fn is_class_accessible(target_cls_flags: u16, target_cls: &str, caller_cls: &str) -> bool {
    (target_cls_flags & ACC_PUBLIC) != 0 || package_of(target_cls) == package_of(caller_cls)
}

#[inline]
pub fn is_member_accessible(
    owner_cls_flags: u16,
    owner_cls: &str,
    member_flags: u16,
    caller_cls: &str,
) -> bool {
    if owner_cls == caller_cls {
        return true;
    }
    if !is_class_accessible(owner_cls_flags, owner_cls, caller_cls) {
        return false;
    }
    if (member_flags & ACC_PUBLIC) != 0 {
        return true;
    }
    if (member_flags & ACC_PRIVATE) != 0 {
        return false;
    }
    package_of(owner_cls) == package_of(caller_cls)
}

pub fn build_class_index(program: &IrProgram) -> FxHashMap<&str, usize> {
    let mut map = FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
    for (idx, cls) in program.classes.iter().enumerate() {
        map.insert(cls.name.as_str(), idx);
    }
    map
}

/// Returns `true` if `sub_internal` is equal to or inherits/implements `sup_internal` (best-effort;
/// `false` if unknown rather than assuming inheritance).
pub fn is_subtype_internal(
    sub_internal: &str,
    sup_internal: &str,
    program: &IrProgram,
    cls_map: &FxHashMap<&str, usize>,
    ext: &ExternalHierarchy,
) -> bool {
    if sub_internal == sup_internal || sup_internal == "java/lang/Object" {
        return true;
    }
    let mut queue = VecDeque::from([sub_internal]);
    let mut visited: FxHashSet<&str> = FxHashSet::default();
    while let Some(cur) = queue.pop_front() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == sup_internal {
            return true;
        }
        if let Some(&idx) = cls_map.get(cur) {
            let c = &program.classes[idx];
            if let Some(sup) = &c.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &c.interfaces {
                queue.push_back(iface.as_str());
            }
        } else if let Some(info) = ext.classes.get(cur) {
            if let Some(sup) = &info.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &info.interfaces {
                queue.push_back(iface.as_str());
            }
        }
    }
    false
}

pub fn descriptor_to_internal_opt(desc: &str) -> Option<&str> {
    desc.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
}

pub fn insn_def(insn: &IrInsn) -> Option<ValueId> {
    match insn {
        IrInsn::Param { dst, .. }
        | IrInsn::MoveException { dst, .. }
        | IrInsn::Copy { dst, .. }
        | IrInsn::ConstInt { dst, .. }
        | IrInsn::ConstLong { dst, .. }
        | IrInsn::ConstFloat { dst, .. }
        | IrInsn::ConstDouble { dst, .. }
        | IrInsn::ConstNull { dst }
        | IrInsn::ConstString { dst, .. }
        | IrInsn::ConstClass { dst, .. }
        | IrInsn::ConstMethodType { dst, .. }
        | IrInsn::ConstMethodHandle { dst, .. }
        | IrInsn::Unary { dst, .. }
        | IrInsn::Binary { dst, .. }
        | IrInsn::CmpLong { dst, .. }
        | IrInsn::CmpFloat { dst, .. }
        | IrInsn::CmpDouble { dst, .. }
        | IrInsn::GetStatic { dst, .. }
        | IrInsn::GetField { dst, .. }
        | IrInsn::ArrayGet { dst, .. }
        | IrInsn::ArrayLength { dst, .. }
        | IrInsn::NewInstance { dst, .. }
        | IrInsn::NewArray { dst, .. }
        | IrInsn::CheckCast { dst, .. }
        | IrInsn::InstanceOf { dst, .. } => Some(*dst),
        IrInsn::Invoke { dst, .. } | IrInsn::InvokeDynamic { dst, .. } => *dst,
        IrInsn::PutStatic { .. }
        | IrInsn::PutField { .. }
        | IrInsn::ArrayPut { .. }
        | IrInsn::MonitorEnter { .. }
        | IrInsn::MonitorExit { .. } => None,
    }
}

pub fn insn_def_mut_helper(insn: &mut IrInsn) -> Option<&mut ValueId> {
    match insn {
        IrInsn::Param { dst, .. }
        | IrInsn::MoveException { dst, .. }
        | IrInsn::Copy { dst, .. }
        | IrInsn::ConstInt { dst, .. }
        | IrInsn::ConstLong { dst, .. }
        | IrInsn::ConstFloat { dst, .. }
        | IrInsn::ConstDouble { dst, .. }
        | IrInsn::ConstNull { dst }
        | IrInsn::ConstString { dst, .. }
        | IrInsn::ConstClass { dst, .. }
        | IrInsn::ConstMethodType { dst, .. }
        | IrInsn::ConstMethodHandle { dst, .. }
        | IrInsn::Unary { dst, .. }
        | IrInsn::Binary { dst, .. }
        | IrInsn::CmpLong { dst, .. }
        | IrInsn::CmpFloat { dst, .. }
        | IrInsn::CmpDouble { dst, .. }
        | IrInsn::GetStatic { dst, .. }
        | IrInsn::GetField { dst, .. }
        | IrInsn::ArrayGet { dst, .. }
        | IrInsn::ArrayLength { dst, .. }
        | IrInsn::NewInstance { dst, .. }
        | IrInsn::NewArray { dst, .. }
        | IrInsn::CheckCast { dst, .. }
        | IrInsn::InstanceOf { dst, .. } => Some(dst),
        IrInsn::Invoke { dst, .. } | IrInsn::InvokeDynamic { dst, .. } => dst.as_mut(),
        IrInsn::PutStatic { .. }
        | IrInsn::PutField { .. }
        | IrInsn::ArrayPut { .. }
        | IrInsn::MonitorEnter { .. }
        | IrInsn::MonitorExit { .. } => None,
    }
}

pub fn visit_insn_uses<F: FnMut(ValueId)>(insn: &IrInsn, mut f: F) {
    match insn {
        IrInsn::Param { .. }
        | IrInsn::MoveException { .. }
        | IrInsn::ConstInt { .. }
        | IrInsn::ConstLong { .. }
        | IrInsn::ConstFloat { .. }
        | IrInsn::ConstDouble { .. }
        | IrInsn::ConstNull { .. }
        | IrInsn::ConstString { .. }
        | IrInsn::ConstClass { .. }
        | IrInsn::ConstMethodType { .. }
        | IrInsn::ConstMethodHandle { .. }
        | IrInsn::GetStatic { .. }
        | IrInsn::NewInstance { .. } => {}
        IrInsn::Copy { src, .. } | IrInsn::Unary { src, .. } | IrInsn::PutStatic { src, .. } => {
            f(*src)
        }
        IrInsn::Binary { lhs, rhs, .. }
        | IrInsn::CmpLong { lhs, rhs, .. }
        | IrInsn::CmpFloat { lhs, rhs, .. }
        | IrInsn::CmpDouble { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        IrInsn::GetField { object, .. }
        | IrInsn::MonitorEnter { object }
        | IrInsn::MonitorExit { object } => f(*object),
        IrInsn::PutField { src, object, .. } => {
            f(*src);
            f(*object);
        }
        IrInsn::ArrayGet { array, index, .. } => {
            f(*array);
            f(*index);
        }
        IrInsn::ArrayPut {
            src, array, index, ..
        } => {
            f(*src);
            f(*array);
            f(*index);
        }
        IrInsn::ArrayLength { array, .. } => f(*array),
        IrInsn::NewArray { len, .. } => f(*len),
        IrInsn::CheckCast { value, .. } | IrInsn::InstanceOf { value, .. } => f(*value),
        IrInsn::Invoke { args, .. } | IrInsn::InvokeDynamic { args, .. } => {
            for &a in args {
                f(a);
            }
        }
    }
}

pub fn visit_insn_uses_mut<F: FnMut(&mut ValueId)>(insn: &mut IrInsn, mut f: F) {
    match insn {
        IrInsn::Param { .. }
        | IrInsn::MoveException { .. }
        | IrInsn::ConstInt { .. }
        | IrInsn::ConstLong { .. }
        | IrInsn::ConstFloat { .. }
        | IrInsn::ConstDouble { .. }
        | IrInsn::ConstNull { .. }
        | IrInsn::ConstString { .. }
        | IrInsn::ConstClass { .. }
        | IrInsn::ConstMethodType { .. }
        | IrInsn::ConstMethodHandle { .. }
        | IrInsn::GetStatic { .. }
        | IrInsn::NewInstance { .. } => {}
        IrInsn::Copy { src, .. } | IrInsn::Unary { src, .. } | IrInsn::PutStatic { src, .. } => {
            f(src)
        }
        IrInsn::Binary { lhs, rhs, .. }
        | IrInsn::CmpLong { lhs, rhs, .. }
        | IrInsn::CmpFloat { lhs, rhs, .. }
        | IrInsn::CmpDouble { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        IrInsn::GetField { object, .. }
        | IrInsn::MonitorEnter { object }
        | IrInsn::MonitorExit { object } => f(object),
        IrInsn::PutField { src, object, .. } => {
            f(src);
            f(object);
        }
        IrInsn::ArrayGet { array, index, .. } => {
            f(array);
            f(index);
        }
        IrInsn::ArrayPut {
            src, array, index, ..
        } => {
            f(src);
            f(array);
            f(index);
        }
        IrInsn::ArrayLength { array, .. } => f(array),
        IrInsn::NewArray { len, .. } => f(len),
        IrInsn::CheckCast { value, .. } | IrInsn::InstanceOf { value, .. } => f(value),
        IrInsn::Invoke { args, .. } | IrInsn::InvokeDynamic { args, .. } => {
            for a in args {
                f(a);
            }
        }
    }
}

pub fn visit_term_uses<F: FnMut(ValueId)>(term: &Terminator, mut f: F) {
    match term {
        Terminator::Return(Some(v), _)
        | Terminator::Throw(v, _)
        | Terminator::IfZero { value: v, .. }
        | Terminator::Switch { value: v, .. } => f(*v),
        Terminator::IfCmp { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        Terminator::Return(None, _) | Terminator::Goto(_) => {}
    }
}

pub fn visit_term_uses_mut<F: FnMut(&mut ValueId)>(term: &mut Terminator, mut f: F) {
    match term {
        Terminator::Return(Some(v), _)
        | Terminator::Throw(v, _)
        | Terminator::IfZero { value: v, .. }
        | Terminator::Switch { value: v, .. } => f(v),
        Terminator::IfCmp { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        Terminator::Return(None, _) | Terminator::Goto(_) => {}
    }
}

pub fn insn_may_throw(insn: &IrInsn) -> bool {
    match insn {
        IrInsn::Binary {
            op: crate::ir::BinOp::Div | crate::ir::BinOp::Rem,
            kind: PrimKind::Int | PrimKind::Long,
            ..
        } => true,
        IrInsn::ConstString { .. }
        | IrInsn::ConstClass { .. }
        | IrInsn::ConstMethodType { .. }
        | IrInsn::ConstMethodHandle { .. }
        | IrInsn::GetStatic { .. }
        | IrInsn::PutStatic { .. }
        | IrInsn::GetField { .. }
        | IrInsn::PutField { .. }
        | IrInsn::ArrayGet { .. }
        | IrInsn::ArrayPut { .. }
        | IrInsn::ArrayLength { .. }
        | IrInsn::NewInstance { .. }
        | IrInsn::NewArray { .. }
        | IrInsn::CheckCast { .. }
        | IrInsn::InstanceOf { .. }
        | IrInsn::MonitorEnter { .. }
        | IrInsn::MonitorExit { .. }
        | IrInsn::Invoke { .. }
        | IrInsn::InvokeDynamic { .. } => true,
        _ => false,
    }
}

pub fn insn_is_pure_dce_removable(insn: &IrInsn) -> bool {
    matches!(
        insn,
        IrInsn::Copy { .. }
            | IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
            | IrInsn::ConstString { .. }
            | IrInsn::ConstClass { .. }
            | IrInsn::Unary { .. }
            | IrInsn::CmpLong { .. }
            | IrInsn::CmpFloat { .. }
            | IrInsn::CmpDouble { .. }
    ) || matches!(
        insn,
        IrInsn::Binary {
            op,
            kind,
            ..
        } if !matches!(
            (op, kind),
            (crate::ir::BinOp::Div | crate::ir::BinOp::Rem, PrimKind::Int | PrimKind::Long)
        )
    )
}

pub fn const_value_to_insn(dst: ValueId, cv: &ConstValue, desc: &str) -> Option<IrInsn> {
    match cv {
        ConstValue::Int(v) => {
            if desc == "J" {
                Some(IrInsn::ConstLong {
                    dst,
                    value: *v as i64,
                })
            } else {
                Some(IrInsn::ConstInt { dst, value: *v })
            }
        }
        ConstValue::Long(v) => Some(IrInsn::ConstLong { dst, value: *v }),
        ConstValue::Float(bits) => Some(IrInsn::ConstFloat { dst, bits: *bits }),
        ConstValue::Double(bits) => Some(IrInsn::ConstDouble { dst, bits: *bits }),
        ConstValue::String(s) => Some(IrInsn::ConstString {
            dst,
            value: s.clone(),
        }),
        _ => None,
    }
}

pub fn alloc_ir_val(ty: IrType, value_types: &mut Vec<IrType>) -> ValueId {
    let id = ValueId(value_types.len() as u32);
    value_types.push(ty);
    id
}

pub fn count_value_defs(m: &IrMethod) -> Vec<u32> {
    let mut defs = vec![0u32; m.value_types.len()];
    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let Some(d) = insn_def(&stmt.insn) {
                if let Some(slot) = defs.get_mut(d.0 as usize) {
                    *slot += 1;
                }
            }
        }
    }
    defs
}

pub fn count_value_uses(m: &IrMethod) -> Vec<u32> {
    let mut uses = vec![0u32; m.value_types.len()];
    for blk in &m.blocks {
        for stmt in &blk.insns {
            visit_insn_uses(&stmt.insn, |v| {
                if let Some(slot) = uses.get_mut(v.0 as usize) {
                    *slot += 1;
                }
            });
        }
        visit_term_uses(&blk.terminator, |v| {
            if let Some(slot) = uses.get_mut(v.0 as usize) {
                *slot += 1;
            }
        });
    }
    uses
}

pub fn rewrite_block_targets(term: &mut Terminator, map: &FxHashMap<BlockId, BlockId>) {
    match term {
        Terminator::Goto(bb) => {
            if let Some(&t) = map.get(bb) {
                *bb = t;
            }
        }
        Terminator::IfZero {
            true_bb, false_bb, ..
        }
        | Terminator::IfCmp {
            true_bb, false_bb, ..
        } => {
            if let Some(&t) = map.get(true_bb) {
                *true_bb = t;
            }
            if let Some(&f) = map.get(false_bb) {
                *false_bb = f;
            }
        }
        Terminator::Switch {
            cases, default_bb, ..
        } => {
            for (_, b) in cases {
                if let Some(&t) = map.get(b) {
                    *b = t;
                }
            }
            if let Some(&d) = map.get(default_bb) {
                *default_bb = d;
            }
        }
        Terminator::Return(_, _) | Terminator::Throw(_, _) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        BasicBlock, BinOp, CatchHandler, CmpCond, DexInvokeKind, IrClass, IrField, Stmt,
        parse_method_descriptor,
    };
    use r8x_proguard::parse_rules_str;
    use r8x_symbols::KeepFlags;

    fn mk_method(
        flags: u16,
        name: &str,
        desc: &str,
        keep_flags: KeepFlags,
        blocks: Vec<BasicBlock>,
        value_types: Vec<IrType>,
    ) -> IrMethod {
        let is_static = (flags & ACC_STATIC) != 0;
        let (params, _) = parse_method_descriptor(desc).unwrap();
        let mut ins_size = if is_static { 0 } else { 1 };
        for p in params {
            let ty = IrType::from_descriptor(p).unwrap();
            ins_size += if ty.is_wide() { 2 } else { 1 };
        }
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
            blocks,
            value_types,
            ins_size,
        }
    }

    fn mk_class(flags: u16, name: &str, methods: Vec<IrMethod>) -> IrClass {
        IrClass {
            access_flags: flags,
            name: name.to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: Some(format!("{name}.java")),
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods,
        }
    }

    #[test]
    fn folds_assume_values_and_no_side_effects_and_prunes_dead_branches() {
        let main = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "main",
            "()I",
            KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: Some(10),
                            insn: IrInsn::ConstString {
                                dst: ValueId(0),
                                value: "ignored".to_owned(),
                            },
                        },
                        Stmt {
                            line: Some(10),
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Static,
                                owner: "androidx/startup/StartupLogger".to_owned(),
                                name: "i".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                        Stmt {
                            line: Some(11),
                            insn: IrInsn::GetStatic {
                                dst: ValueId(1),
                                owner: "kotlinx/coroutines/DebugKt".to_owned(),
                                name: "DEBUG".to_owned(),
                                descriptor: "Z".to_owned(),
                                kind: crate::ir::RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: Some(11),
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: Some(12),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 999,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(2)), Some(12)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: Some(14),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(3),
                            value: 7,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(3)), Some(14)),
                    catch_handlers: Vec::new(),
                },
            ],
            vec![
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
        );
        let dead_helper = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "deadDebug",
            "()V",
            KeepFlags::REACHABLE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            Vec::new(),
        );
        let mut entry = mk_class(ACC_PUBLIC, "app/Entry", vec![main, dead_helper]);
        entry.keep_flags |= KeepFlags::KEPT_ROOT;

        let debug_cls = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "kotlinx/coroutines/DebugKt".to_owned(),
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
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "DEBUG".to_owned(),
                descriptor: "Z".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: Vec::new(),
        };

        let mut prog = IrProgram {
            classes: vec![entry, debug_cls],
        };
        let rules = parse_rules_str(
            r#"
            -assumenosideeffects class androidx.startup.StartupLogger { void i(...); }
            -assumevalues class kotlinx.coroutines.DebugKt { boolean DEBUG return false; }
            -keep class app.Entry { public static int main(); }
            "#,
        )
        .unwrap();

        optimize_program(&mut prog, &rules, &ExternalHierarchy::default());
        assert_eq!(prog.classes.len(), 1);
        let m = &prog.classes[0].methods[0];
        assert_eq!(m.blocks.len(), 1);
        assert!(matches!(
            m.blocks[0].terminator,
            Terminator::Return(Some(_), _)
        ));
        // Returned value must be constant 7, and StartupLogger call removed.
        assert!(m.blocks[0].insns.iter().any(|s| matches!(
            s.insn,
            IrInsn::ConstInt { value: 7, .. }
        )));
        assert!(!m.blocks[0].insns.iter().any(|s| matches!(
            s.insn,
            IrInsn::Invoke { .. }
        )));
    }

    #[test]
    fn inlines_nested_calls_records_mapped_lines_and_devirtualizes() {
        let leaf = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "leaf",
            "(II)I",
            KeepFlags::REACHABLE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: Some(10),
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: Some(10),
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: Some(12),
                        insn: IrInsn::Binary {
                            dst: ValueId(2),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), Some(12)),
                catch_handlers: Vec::new(),
            }],
            vec![IrType::Int, IrType::Int, IrType::Int],
        );

        let mid = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "mid",
            "(I)I",
            KeepFlags::REACHABLE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: Some(20),
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: Some(21),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 5,
                        },
                    },
                    Stmt {
                        line: Some(25),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Static,
                            owner: "test/Math".to_owned(),
                            name: "leaf".to_owned(),
                            descriptor: "(II)I".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), Some(26)),
                catch_handlers: Vec::new(),
            }],
            vec![IrType::Int, IrType::Int, IrType::Int],
        );

        let pinned = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "doNotInlineMe",
            "()I",
            KeepFlags::REACHABLE | KeepFlags::NO_INLINE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(30),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(0),
                        value: 1,
                    },
                }],
                terminator: Terminator::Return(Some(ValueId(0)), Some(30)),
                catch_handlers: Vec::new(),
            }],
            vec![IrType::Int],
        );

        let math_cls = mk_class(ACC_PUBLIC, "test/Math", vec![leaf, mid, pinned]);

        // Caller invokes mid(10) at line 40 + uninlined doNotInlineMe() + virtual Impl.calc().
        let impl_init = mk_method(
            ACC_PUBLIC,
            "<init>",
            "()V",
            KeepFlags::REACHABLE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(50),
                    insn: IrInsn::Param {
                        dst: ValueId(0),
                        slot_offset: 0,
                        ty: IrType::Ref("Ltest/Impl;".to_owned()),
                    },
                }],
                terminator: Terminator::Return(None, Some(50)),
                catch_handlers: Vec::new(),
            }],
            vec![IrType::Ref("Ltest/Impl;".to_owned())],
        );
        let impl_calc = mk_method(
            ACC_PUBLIC,
            "calc",
            "()I",
            KeepFlags::REACHABLE | KeepFlags::NO_INLINE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: Some(55),
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref("Ltest/Impl;".to_owned()),
                        },
                    },
                    Stmt {
                        line: Some(55),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 3,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), Some(55)),
                catch_handlers: Vec::new(),
            }],
            vec![IrType::Ref("Ltest/Impl;".to_owned()), IrType::Int],
        );
        let mut base_cls = mk_class(
            ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            "test/Api",
            vec![mk_method(
                ACC_PUBLIC | ACC_ABSTRACT,
                "calc",
                "()I",
                KeepFlags::REACHABLE,
                Vec::new(),
                Vec::new(),
            )],
        );
        base_cls.interfaces.clear();
        let mut impl_cls = mk_class(ACC_PUBLIC, "test/Impl", vec![impl_init, impl_calc]);
        impl_cls.interfaces.push("test/Api".to_owned());

        let main = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "main",
            "()I",
            KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: Some(38),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 10,
                        },
                    },
                    Stmt {
                        line: Some(40),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Static,
                            owner: "test/Math".to_owned(),
                            name: "mid".to_owned(),
                            descriptor: "(I)I".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: Some(41),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Static,
                            owner: "test/Math".to_owned(),
                            name: "doNotInlineMe".to_owned(),
                            descriptor: "()I".to_owned(),
                            args: Vec::new(),
                        },
                    },
                    Stmt {
                        line: Some(42),
                        insn: IrInsn::NewInstance {
                            dst: ValueId(3),
                            class_desc: "Ltest/Impl;".to_owned(),
                        },
                    },
                    Stmt {
                        line: Some(42),
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "test/Impl".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(3)],
                        },
                    },
                    Stmt {
                        line: Some(43),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(4)),
                            kind: DexInvokeKind::Interface,
                            owner: "test/Api".to_owned(),
                            name: "calc".to_owned(),
                            descriptor: "()I".to_owned(),
                            args: vec![ValueId(3)],
                        },
                    },
                    Stmt {
                        line: Some(44),
                        insn: IrInsn::Binary {
                            dst: ValueId(5),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(1),
                            rhs: ValueId(4),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(5)), Some(44)),
                catch_handlers: Vec::new(),
            }],
            vec![
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Ref("Ltest/Impl;".to_owned()),
                IrType::Int,
                IrType::Int,
            ],
        );
        let mut entry = mk_class(ACC_PUBLIC, "test/Main", vec![main]);
        entry.keep_flags |= KeepFlags::KEPT_ROOT;

        let mut prog = IrProgram {
            classes: vec![entry, math_cls, base_cls, impl_cls],
        };
        let rules = parse_rules_str(
            "-keep class test.Main { public static int main(); }\n-allowaccessmodification",
        )
        .unwrap();

        optimize_program(&mut prog, &rules, &ExternalHierarchy::default());

        let main_cls = prog.classes.iter().find(|c| c.name == "test/Main").unwrap();
        let main_m = &main_cls.methods[0];
        // Both `leaf` and `mid` were inlined; `doNotInlineMe` stayed as an Invoke.
        assert!(
            main_m
                .blocks
                .iter()
                .flat_map(|b| b.insns.iter())
                .any(|s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "doNotInlineMe"))
        );
        assert!(
            !main_m
                .blocks
                .iter()
                .flat_map(|b| b.insns.iter())
                .any(|s| matches!(&s.insn, IrInsn::Invoke { name, .. } if name == "mid" || name == "leaf"))
        );
        // `test/Api.calc` devirtualized to `test/Impl.calc` Virtual invoke!
        assert!(
            main_m.blocks.iter().flat_map(|b| b.insns.iter()).any(|s| {
                matches!(
                    &s.insn,
                    IrInsn::Invoke {
                        kind: DexInvokeKind::Virtual,
                        owner,
                        name,
                        ..
                    } if owner == "test/Impl" && name == "calc"
                )
            })
        );
        assert!(
            main_m
                .mapped_lines
                .iter()
                .any(|r| r.frames.iter().any(|f| f.orig_method == "leaf"))
        );
        let _ = CatchHandler {
            catch_type: None,
            target_bb: BlockId(0),
        };
    }

    #[test]
    fn deduplicates_and_merges_stateless_lambdas() {
        let make_lambda = |cls_name: &str, ret_val: i32, same_target: Option<&str>| {
            let sam_body = if let Some(target_cls) = same_target {
                vec![Stmt {
                    line: Some(1),
                    insn: IrInsn::Invoke {
                        dst: Some(ValueId(1)),
                        kind: DexInvokeKind::Static,
                        owner: target_cls.to_owned(),
                        name: "impl0".to_owned(),
                        descriptor: "()I".to_owned(),
                        args: Vec::new(),
                    },
                }]
            } else {
                vec![Stmt {
                    line: Some(1),
                    insn: IrInsn::ConstInt {
                        dst: ValueId(1),
                        value: ret_val,
                    },
                }]
            };
            IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
                name: cls_name.to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["test/Fn".to_owned()],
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
                    descriptor: format!("L{cls_name};"),
                    constant_value: None,
                    signature: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                }],
                methods: vec![
                    mk_method(
                        ACC_PUBLIC,
                        "<init>",
                        "()V",
                        KeepFlags::REACHABLE,
                        vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(format!("L{cls_name};")),
                                },
                            }],
                            terminator: Terminator::Return(None, None),
                            catch_handlers: Vec::new(),
                        }],
                        vec![IrType::Ref(format!("L{cls_name};"))],
                    ),
                    mk_method(
                        ACC_STATIC,
                        "<clinit>",
                        "()V",
                        KeepFlags::REACHABLE,
                        vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: None,
                                    insn: IrInsn::NewInstance {
                                        dst: ValueId(0),
                                        class_desc: format!("L{cls_name};"),
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::Invoke {
                                        dst: None,
                                        kind: DexInvokeKind::Direct,
                                        owner: cls_name.to_owned(),
                                        name: "<init>".to_owned(),
                                        descriptor: "()V".to_owned(),
                                        args: vec![ValueId(0)],
                                    },
                                },
                                Stmt {
                                    line: None,
                                    insn: IrInsn::PutStatic {
                                        src: ValueId(0),
                                        owner: cls_name.to_owned(),
                                        name: "INSTANCE".to_owned(),
                                        descriptor: format!("L{cls_name};"),
                                        kind: crate::ir::RegKind::Ref,
                                    },
                                },
                            ],
                            terminator: Terminator::Return(None, None),
                            catch_handlers: Vec::new(),
                        }],
                        vec![IrType::Ref(format!("L{cls_name};"))],
                    ),
                    mk_method(
                        ACC_PUBLIC,
                        "apply",
                        "()I",
                        KeepFlags::REACHABLE,
                        vec![BasicBlock {
                            id: BlockId(0),
                            insns: {
                                let mut v = vec![Stmt {
                                    line: None,
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: IrType::Ref(format!("L{cls_name};")),
                                    },
                                }];
                                v.extend(sam_body);
                                v
                            },
                            terminator: Terminator::Return(Some(ValueId(1)), Some(1)),
                            catch_handlers: Vec::new(),
                        }],
                        vec![IrType::Ref(format!("L{cls_name};")), IrType::Int],
                    ),
                ],
            }
        };

        let l1 = make_lambda("test/Main$$r8x$Lambda$0", 11, Some("test/Host"));
        let l2 = make_lambda("test/Main$$r8x$Lambda$1", 11, Some("test/Host")); // exact dup of l1
        let l3 = make_lambda("test/Main$$r8x$Lambda$2", 22, None);
        let l4 = make_lambda("test/Main$$r8x$Lambda$3", 33, None);

        let fn_iface = mk_class(
            ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
            "test/Fn",
            vec![mk_method(
                ACC_PUBLIC | ACC_ABSTRACT,
                "apply",
                "()I",
                KeepFlags::REACHABLE,
                Vec::new(),
                Vec::new(),
            )],
        );
        let mut host = mk_class(
            ACC_PUBLIC,
            "test/Host",
            vec![
                mk_method(
                    ACC_PUBLIC | ACC_STATIC,
                    "impl0",
                    "()I",
                    KeepFlags::REACHABLE | KeepFlags::NO_INLINE,
                    vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 11,
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    vec![IrType::Int],
                ),
                mk_method(
                    ACC_PUBLIC | ACC_STATIC,
                    "useAll",
                    "()V",
                    KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
                    vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: Some(1),
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(0),
                                    owner: "test/Main$$r8x$Lambda$0".to_owned(),
                                    name: "INSTANCE".to_owned(),
                                    descriptor: "Ltest/Main$$r8x$Lambda$0;".to_owned(),
                                    kind: crate::ir::RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: Some(2),
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(1),
                                    owner: "test/Main$$r8x$Lambda$1".to_owned(),
                                    name: "INSTANCE".to_owned(),
                                    descriptor: "Ltest/Main$$r8x$Lambda$1;".to_owned(),
                                    kind: crate::ir::RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: Some(3),
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(2),
                                    owner: "test/Main$$r8x$Lambda$2".to_owned(),
                                    name: "INSTANCE".to_owned(),
                                    descriptor: "Ltest/Main$$r8x$Lambda$2;".to_owned(),
                                    kind: crate::ir::RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: Some(4),
                                insn: IrInsn::GetStatic {
                                    dst: ValueId(3),
                                    owner: "test/Main$$r8x$Lambda$3".to_owned(),
                                    name: "INSTANCE".to_owned(),
                                    descriptor: "Ltest/Main$$r8x$Lambda$3;".to_owned(),
                                    kind: crate::ir::RegKind::Ref,
                                },
                            },
                            Stmt {
                                line: Some(5),
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(4)),
                                    kind: DexInvokeKind::Interface,
                                    owner: "test/Fn".to_owned(),
                                    name: "apply".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                            Stmt {
                                line: Some(6),
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(5)),
                                    kind: DexInvokeKind::Interface,
                                    owner: "test/Fn".to_owned(),
                                    name: "apply".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(1)],
                                },
                            },
                            Stmt {
                                line: Some(7),
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(6)),
                                    kind: DexInvokeKind::Interface,
                                    owner: "test/Fn".to_owned(),
                                    name: "apply".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(2)],
                                },
                            },
                            Stmt {
                                line: Some(8),
                                insn: IrInsn::Invoke {
                                    dst: Some(ValueId(7)),
                                    kind: DexInvokeKind::Interface,
                                    owner: "test/Fn".to_owned(),
                                    name: "apply".to_owned(),
                                    descriptor: "()I".to_owned(),
                                    args: vec![ValueId(3)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, Some(9)),
                        catch_handlers: Vec::new(),
                    }],
                    vec![
                        IrType::Ref("Ltest/Main$$r8x$Lambda$0;".to_owned()),
                        IrType::Ref("Ltest/Main$$r8x$Lambda$1;".to_owned()),
                        IrType::Ref("Ltest/Main$$r8x$Lambda$2;".to_owned()),
                        IrType::Ref("Ltest/Main$$r8x$Lambda$3;".to_owned()),
                        IrType::Int,
                        IrType::Int,
                        IrType::Int,
                        IrType::Int,
                    ],
                ),
            ],
        );
        host.keep_flags |= KeepFlags::KEPT_ROOT;

        let mut prog = IrProgram {
            classes: vec![fn_iface, host, l1, l2, l3, l4],
        };
        let rules = parse_rules_str("-keep class test.Host { public static void useAll(); }").unwrap();
        optimize_program(&mut prog, &rules, &ExternalHierarchy::default());

        // 4 lambdas deduplicated (l1==l2) and merged into 1 $r8x$LambdaGroup$0 class!
        assert!(prog.classes.iter().any(|c| c.name.contains("$r8x$LambdaGroup$")));
        assert_eq!(
            prog.classes
                .iter()
                .filter(|c| c.name.contains("$$r8x$Lambda$"))
                .count(),
            0
        );
    }

    #[test]
    fn inliner_blocks_external_protected_member_into_non_subclass_caller() {
        let mut ext_classes = FxHashMap::default();
        ext_classes.insert(
            "java/util/AbstractList".to_owned(),
            crate::ir::ExternalClassInfo {
                access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                virtual_methods: FxHashSet::default(),
                fields: [(("modCount".to_owned(), "I".to_owned()), ACC_PROTECTED)]
                    .into_iter()
                    .collect(),
                methods: FxHashMap::default(),
                abstract_methods: FxHashSet::default(),
            },
        );
        let ext = ExternalHierarchy {
            classes: ext_classes,
        };

        let mut list_sub = mk_class(
            ACC_PUBLIC,
            "pkg/a/MyList",
            vec![mk_method(
                ACC_PUBLIC | ACC_STATIC,
                "getMod",
                "(Lpkg/a/MyList;)I",
                KeepFlags::KEPT_ROOT,
                vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(10),
                        insn: IrInsn::GetField {
                            dst: ValueId(1),
                            object: ValueId(0),
                            owner: "pkg/a/MyList".to_owned(),
                            name: "modCount".to_owned(),
                            descriptor: "I".to_owned(),
                            kind: crate::ir::RegKind::Prim32,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(11)),
                    catch_handlers: Vec::new(),
                }],
                vec![IrType::Ref("Lpkg/a/MyList;".to_owned()), IrType::Int],
            )],
        );
        list_sub.super_name = Some("java/util/AbstractList".to_owned());

        let outer = mk_class(
            ACC_PUBLIC,
            "pkg/b/OuterCaller",
            vec![mk_method(
                ACC_PUBLIC | ACC_STATIC,
                "run",
                "(Lpkg/a/MyList;)I",
                KeepFlags::KEPT_ROOT,
                vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(20),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Static,
                            owner: "pkg/a/MyList".to_owned(),
                            name: "getMod".to_owned(),
                            descriptor: "(Lpkg/a/MyList;)I".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), Some(21)),
                    catch_handlers: Vec::new(),
                }],
                vec![IrType::Ref("Lpkg/a/MyList;".to_owned()), IrType::Int],
            )],
        );

        let mut prog = IrProgram {
            classes: vec![list_sub, outer],
        };
        let rules = parse_rules_str("-keep class pkg.b.OuterCaller { *; }").unwrap();
        optimize_program(&mut prog, &rules, &ext);

        let outer_insns = &prog.classes[1].methods[0].blocks[0].insns;
        assert!(
            outer_insns.iter().any(|s| matches!(s.insn, IrInsn::Invoke { .. })),
            "must NOT inline external protected AbstractList.modCount into non-subclass pkg/b/OuterCaller: {outer_insns:?}"
        );
    }

    #[test]
    fn full_mode_strips_build_and_unkept_metadata_after_assume_rules() {
        use crate::ir::RawAnnotation;

        let build_ann = |desc: &str| RawAnnotation {
            descriptor: desc.to_owned(),
            visibility: AnnotationVisibility::Build,
            elements: Vec::new(),
        };
        let rt_ann = |desc: &str| RawAnnotation {
            descriptor: desc.to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: Vec::new(),
        };

        let mut helper_log = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "log",
            "()V",
            KeepFlags::REACHABLE,
            vec![BasicBlock {
                id: BlockId(0),
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            Vec::new(),
        );
        helper_log.annotations.push(build_ann("Lapp/StripMe;"));
        helper_log.parameter_annotations = vec![vec![build_ann("Lorg/jetbrains/annotations/NotNull;")]];

        let mut helper = mk_class(ACC_PUBLIC | ACC_FINAL, "app/Helper", vec![helper_log]);
        helper.keep_flags = KeepFlags::REACHABLE;
        helper.annotations = vec![
            rt_ann("Lkotlin/Metadata;"),
            rt_ann("Lkotlin/coroutines/jvm/internal/DebugMetadata;"),
            build_ann("Lkotlin/jvm/internal/SourceDebugExtension;"),
        ];

        let mut entry_m = mk_method(
            ACC_PUBLIC | ACC_STATIC,
            "main",
            "()V",
            KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            vec![BasicBlock {
                id: BlockId(0),
                insns: vec![Stmt {
                    line: Some(1),
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: "app/Helper".to_owned(),
                        name: "log".to_owned(),
                        descriptor: "()V".to_owned(),
                        args: Vec::new(),
                    },
                }],
                terminator: Terminator::Return(None, Some(2)),
                catch_handlers: Vec::new(),
            }],
            Vec::new(),
        );
        entry_m.annotations.push(rt_ann("Lapp/KeepRuntimeAnn;"));
        entry_m.annotations.push(build_ann("Lorg/jetbrains/annotations/NotNull;"));

        let mut entry = mk_class(ACC_PUBLIC, "app/Entry", vec![entry_m]);
        entry.keep_flags = KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT;
        entry.annotations = vec![
            rt_ann("Lapp/KeepRuntimeAnn;"),
            rt_ann("Lkotlin/coroutines/jvm/internal/DebugMetadata;"),
            build_ann("Lkotlin/jvm/internal/SourceDebugExtension;"),
        ];

        let mut prog = IrProgram {
            classes: vec![entry, helper],
        };
        let rules = parse_rules_str(
            r#"
            -assumenosideeffects class app.Helper { @app.StripMe public static void log(); }
            -keep class app.Entry { public static void main(); }
            "#,
        )
        .unwrap();

        optimize_program_with_mode(&mut prog, &rules, &ExternalHierarchy::default(), true);
        // Helper.log invocation removed because @app.StripMe matched BEFORE stripping, then Helper pruned!
        assert_eq!(prog.classes.len(), 1);
        let entry_out = &prog.classes[0];
        assert!(
            entry_out
                .annotations
                .iter()
                .all(|a| a.visibility != AnnotationVisibility::Build)
        );
        assert!(
            entry_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lapp/KeepRuntimeAnn;")
        );
        assert!(
            entry_out
                .annotations
                .iter()
                .any(|a| a.descriptor == "Lkotlin/coroutines/jvm/internal/DebugMetadata;")
        );
        assert!(entry_out.methods[0].blocks[0].insns.is_empty());

        // Also check strip_non_semantic_annotations directly on unkept class `Helper`.
        let mut h_cls = mk_class(ACC_PUBLIC | ACC_FINAL, "app/UnkeptKt", Vec::new());
        h_cls.keep_flags = KeepFlags::REACHABLE;
        h_cls.annotations = vec![
            rt_ann("Lkotlin/Metadata;"),
            rt_ann("Lkotlin/coroutines/jvm/internal/DebugMetadata;"),
            build_ann("Lkotlin/jvm/internal/SourceDebugExtension;"),
            rt_ann("Lapp/LiveRuntimeAnn;"),
        ];
        let mut p2 = IrProgram {
            classes: vec![h_cls],
        };
        strip_non_semantic_annotations(&mut p2, &rules, true);
        assert_eq!(p2.classes[0].annotations.len(), 1);
        assert_eq!(p2.classes[0].annotations[0].descriptor, "Lapp/LiveRuntimeAnn;");
    }

    #[test]
    fn pure_clinit_recognizes_const_array_init_and_subclass_pure_ctor() {
        use crate::ir::RegKind;
        let mut base = mk_class(ACC_PUBLIC, "app/Base", Vec::new());
        base.fields.push(crate::ir::IrField {
            access_flags: ACC_PUBLIC,
            name: "f".to_owned(),
            descriptor: "I".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
        base.methods.push(IrMethod {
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
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref("Lapp/Base;".to_owned()),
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
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 5,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutField {
                            src: ValueId(1),
                            object: ValueId(0),
                            owner: "app/Base".to_owned(),
                            name: "f".to_owned(),
                            descriptor: "I".to_owned(),
                            kind: RegKind::Prim32,
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lapp/Base;".to_owned()), IrType::Int],
            ins_size: 1,
        });

        let mut sub = mk_class(ACC_PUBLIC, "app/Sub", Vec::new());
        sub.super_name = Some("app/Base".to_owned());
        sub.fields.push(crate::ir::IrField {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "INST".to_owned(),
            descriptor: "Lapp/Sub;".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
        sub.fields.push(crate::ir::IrField {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "ARR".to_owned(),
            descriptor: "[I".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
        sub.fields.push(crate::ir::IrField {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "MAP".to_owned(),
            descriptor: "Ljava/util/HashMap;".to_owned(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
        sub.methods.push(IrMethod {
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
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref("Lapp/Sub;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "app/Base".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Lapp/Sub;".to_owned())],
            ins_size: 1,
        });
        sub.methods.push(IrMethod {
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
                            class_desc: "Lapp/Sub;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "app/Sub".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ValueId(0),
                            owner: "app/Sub".to_owned(),
                            name: "INST".to_owned(),
                            descriptor: "Lapp/Sub;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 2,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewArray {
                            dst: ValueId(2),
                            len: ValueId(1),
                            array_desc: "[I".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(3),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(4),
                            value: 42,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ArrayPut {
                            src: ValueId(4),
                            array: ValueId(2),
                            index: ValueId(3),
                            elem_kind: ArrayElemKind::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ValueId(2),
                            owner: "app/Sub".to_owned(),
                            name: "ARR".to_owned(),
                            descriptor: "[I".to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(5),
                            class_desc: "Ljava/util/HashMap;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/util/HashMap".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(5)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ValueId(5),
                            owner: "app/Sub".to_owned(),
                            name: "MAP".to_owned(),
                            descriptor: "Ljava/util/HashMap;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Lapp/Sub;".to_owned()),
                IrType::Int,
                IrType::Ref("[I".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Ref("Ljava/util/HashMap;".to_owned()),
            ],
            ins_size: 0,
        });

        let mut neg_size = mk_class(ACC_PUBLIC, "app/NegSizeArr", Vec::new());
        neg_size.methods.push(IrMethod {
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
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: -1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewArray {
                            dst: ValueId(1),
                            len: ValueId(0),
                            array_desc: "[I".to_owned(),
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int, IrType::Ref("[I".to_owned())],
            ins_size: 0,
        });

        let mut oob_put = mk_class(ACC_PUBLIC, "app/OobArrPut", Vec::new());
        oob_put.methods.push(IrMethod {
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
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewArray {
                            dst: ValueId(1),
                            len: ValueId(0),
                            array_desc: "[I".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ArrayPut {
                            src: ValueId(0),
                            array: ValueId(1),
                            index: ValueId(0), // idx 1 == len 1 -> out of bounds!
                            elem_kind: ArrayElemKind::Int,
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int, IrType::Ref("[I".to_owned())],
            ins_size: 0,
        });

        let prog = IrProgram {
            classes: vec![base, sub, neg_size, oob_put],
        };
        let pure = compute_pure_clinit_classes(&prog, &FxHashSet::default());
        assert!(pure.contains("app/Sub"), "app/Sub <clinit> with subclass ctor, bounds-checked int[] and HashMap() must be pure");
        assert!(!pure.contains("app/NegSizeArr"), "NegativeArraySizeException risk must remain impure");
        assert!(!pure.contains("app/OobArrPut"), "ArrayIndexOutOfBoundsException risk must remain impure");
    }
}
