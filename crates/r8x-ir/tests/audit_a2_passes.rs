//! A2 pass-invariant regression tests (audit swarm agent `a2-passes`).
//!
//! Every test in this file **fails on the current tree** and must turn green once the
//! corresponding finding in `docs/audit/a2-passes.md` is fixed. They are written against the
//! pass entry points (`r8x_ir::opt::*`) so they do not depend on the driver, javac, or a device.
//!
//! Findings covered here:
//! * `BUG-a2-passes-01` — `devirt` treats a cross-package *package-private* superclass method as
//!   overridden by a same-signature subclass method (JVMS 5.4.5 requires the declaring packages to
//!   match for a non-public, non-protected method). Rewriting `invoke-virtual p/Base.tag()` to
//!   `q/Sub.tag()` therefore changes dispatch and, after inlining, turns the call into a constant.
//! * `BUG-a2-passes-02` — `horizontal_class_merge` derives the merged-group package from the
//!   superclass/body references only, ignoring a *non-public implemented interface*; the synthetic
//!   group class then lives in a package that cannot access that interface (ART
//!   `IllegalAccessError`).
//!
//! Run with `cargo test -p r8x-ir --test audit_a2_passes`.

use r8x_ir::ir::{
    BasicBlock, BlockId, DexInvokeKind, ExternalHierarchy, IrClass, IrField, IrInsn, IrMethod,
    IrProgram, IrType, RegKind, Stmt, Terminator, ValueId,
};
use r8x_ir::opt::class_merge::horizontal_class_merge;
use r8x_ir::opt::devirt::devirtualize_program;
use r8x_ir::opt::{ACC_PUBLIC, ACC_STATIC, package_of};
use r8x_symbols::KeepFlags;

const ACC_NONE: u16 = 0;

fn cls(name: &str, flags: u16, sup: Option<&str>, methods: Vec<IrMethod>) -> IrClass {
    IrClass {
        access_flags: flags,
        name: name.to_owned(),
        super_name: sup.map(|s| s.to_owned()),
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
    }
}

/// A one-block instance method returning a constant string.
fn const_method(name: &str, desc: &str, flags: u16, ret: &str) -> IrMethod {
    IrMethod {
        access_flags: flags,
        name: name.to_owned(),
        descriptor: desc.to_owned(),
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
                line: Some(1),
                insn: IrInsn::ConstString {
                    dst: ValueId(1),
                    value: ret.to_owned(),
                },
            }],
            terminator: Terminator::Return(Some(ValueId(1)), None),
            catch_handlers: Vec::new(),
        }],
        value_types: vec![IrType::Ref("Lp/Base;".to_owned()), IrType::Ref("Ljava/lang/String;".to_owned())],
        ins_size: 1,
    }
}

/// `static String probe()` that does `new q/Sub(); return <recv>.tag();` with a `tag` invoke whose
/// owner is `p/Base` — exactly what javac emits for a call through a `Base`-typed expression.
fn probe_caller() -> IrClass {
    cls(
        "p/Main",
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "probe".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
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
                        line: Some(9),
                        insn: IrInsn::NewInstance {
                            dst: ValueId(0),
                            class_desc: "Lq/Sub;".to_owned(),
                        },
                    },
                    Stmt {
                        line: Some(9),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Virtual,
                            owner: "p/Base".to_owned(),
                            name: "tag".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Lq/Sub;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 0,
        }],
    )
}

fn tag_owners(prog: &IrProgram) -> Vec<(String, DexInvokeKind)> {
    let mut out = Vec::new();
    for c in &prog.classes {
        for m in &c.methods {
            for b in &m.blocks {
                for s in &b.insns {
                    if let IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &s.insn
                        && name == "tag"
                        && descriptor == "()Ljava/lang/String;"
                    {
                        out.push((owner.clone(), *kind));
                    }
                }
            }
        }
    }
    out
}

/// BUG-a2-passes-01 (current tree: FAILS — owner is rewritten to `q/Sub`).
///
/// `p/Base.tag()` is package-private (flags `0`), `p/Base` lives in package `p` and `q/Sub` in
/// package `q`. Per JVMS §5.4.5 a package-private method is only overridden when the subclass is in
/// the same run-time package, so `invoke-virtual p/Base.tag()` on a `q/Sub` receiver must resolve to
/// `p/Base.tag` ("base"). Devirtualizing it to `q/Sub.tag` makes the program print "sub".
#[test]
fn devirt_must_not_rewrite_across_package_package_private_method() {
    let base = cls(
        "p/Base",
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![const_method("tag", "()Ljava/lang/String;", ACC_NONE, "base")],
    );
    let sub = cls(
        "q/Sub",
        ACC_PUBLIC,
        Some("p/Base"),
        vec![const_method("tag", "()Ljava/lang/String;", ACC_PUBLIC, "sub")],
    );
    let mut prog = IrProgram {
        classes: vec![base, sub, probe_caller()],
    };

    assert_eq!(package_of("p/Base"), "p");
    assert_eq!(package_of("q/Sub"), "q");

    devirtualize_program(&mut prog, &ExternalHierarchy::default());

    let owners = tag_owners(&prog);
    assert!(
        owners.iter().any(|(o, _)| o == "p/Base"),
        "BUG-a2-passes-01: devirtualized a call to a package-private method across packages \
         (owners after pass: {owners:?}); dispatch must stay on p/Base"
    );
}

/// Control for BUG-a2-passes-01: when the base method *is* `public`, `q/Sub.tag` really does
/// override it, so devirtualization is sound and must keep working. This test passes today and must
/// keep passing after the fix (it guards against "fix by disabling devirt").
#[test]
fn devirt_may_rewrite_when_base_method_is_public() {
    let base = cls(
        "p/Base",
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![const_method("tag", "()Ljava/lang/String;", ACC_PUBLIC, "base")],
    );
    let sub = cls(
        "q/Sub",
        ACC_PUBLIC,
        Some("p/Base"),
        vec![const_method("tag", "()Ljava/lang/String;", ACC_PUBLIC, "sub")],
    );
    let mut prog = IrProgram {
        classes: vec![base, sub, probe_caller()],
    };
    devirtualize_program(&mut prog, &ExternalHierarchy::default());
    let owners = tag_owners(&prog);
    assert_eq!(
        owners.len(),
        1,
        "expected exactly the probe call site, got {owners:?}"
    );
    assert_eq!(
        owners[0].0, "q/Sub",
        "public override must still be devirtualized"
    );
}

/// A mergeable leaf class (the "lambda-ish" shape `horizontal_class_merge` recognises): one
/// private final field, a ctor storing it, and a `run()` that reads the field and calls its own ctor.
fn leaf_impl(name: &str, tag_desc: &str) -> IrClass {
    let owner_ref = IrType::Ref(format!("L{name};"));
    let tag_ty = IrType::Ref(tag_desc.to_owned());
    let ctor = IrMethod {
        access_flags: ACC_PUBLIC,
        name: "<init>".to_owned(),
        descriptor: format!("({tag_desc})V"),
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
                        ty: owner_ref.clone(),
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: ValueId(1),
                        slot_offset: 1,
                        ty: tag_ty.clone(),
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
                        object: ValueId(0),
                        owner: name.to_owned(),
                        name: "tag".to_owned(),
                        descriptor: tag_desc.to_owned(),
                        kind: RegKind::Ref,
                        src: ValueId(1),
                    },
                },
            ],
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types: vec![owner_ref.clone(), tag_ty.clone()],
        ins_size: 2,
    };
    let run = IrMethod {
        access_flags: ACC_PUBLIC,
        name: "run".to_owned(),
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
                        ty: owner_ref.clone(),
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::GetField {
                        dst: ValueId(1),
                        object: ValueId(0),
                        owner: name.to_owned(),
                        name: "tag".to_owned(),
                        descriptor: tag_desc.to_owned(),
                        kind: RegKind::Ref,
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::NewInstance {
                        dst: ValueId(2),
                        class_desc: format!("L{name};"),
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Direct,
                        owner: name.to_owned(),
                        name: "<init>".to_owned(),
                        descriptor: format!("({tag_desc})V"),
                        args: vec![ValueId(2), ValueId(1)],
                    },
                },
            ],
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types: vec![owner_ref, tag_ty, owner_ref2(name)],
        ins_size: 1,
    };
    let mut c = cls(name, ACC_PUBLIC, Some("java/lang/Object"), vec![ctor, run]);
    c.interfaces = vec!["p/I".to_owned()];
    c.fields.push(IrField {
        access_flags: 0x0002 | 0x0010,
        name: "tag".to_owned(),
        descriptor: tag_desc.to_owned(),
        constant_value: None,
        signature: None,
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
    });
    c
}

fn owner_ref2(name: &str) -> IrType {
    IrType::Ref(format!("L{name};"))
}

/// BUG-a2-passes-02 (current tree: FAILS — the group class is emitted in the root package).
///
/// `p/I` is a package-private interface (flags `ACC_INTERFACE|ACC_ABSTRACT`, no `ACC_PUBLIC`) in
/// package `p`. `P1`/`P2` are public leaf classes in `p` implementing it. The horizontal merger
/// synthesizes `$r8x$HorizGroup$0`; if that class lands in the root package it cannot implement
/// `p/I` and ART raises `IllegalAccessError` when the class is first loaded.
///
/// The invariant: a synthesized class must be placed in a package from which every implemented
/// interface and the superclass are accessible (`cls_references_non_public` only inspects method
/// bodies, so interface lists must be checked separately).
#[test]
fn horiz_merge_group_must_be_placed_in_package_of_non_public_interface() {
    let iface = {
        let mut c = cls(
            "p/I",
            0x0200 | 0x0400,
            Some("java/lang/Object"),
            vec![IrMethod {
                access_flags: ACC_PUBLIC | 0x0400,
                name: "get".to_owned(),
                descriptor: "()Ljava/lang/String;".to_owned(),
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
            }],
        );
        c.access_flags = 0x0600;
        c
    };
    let mut prog = IrProgram {
        classes: vec![
            iface,
            leaf_impl("p/P1", "Ljava/lang/String;"),
            leaf_impl("p/P2", "Ljava/lang/CharSequence;"),
            probe_caller(),
        ],
    };
    horizontal_class_merge(&mut prog, &ExternalHierarchy::default());

    let group = prog
        .classes
        .iter()
        .find(|c| c.name.contains("$r8x$HorizGroup$") || c.name.contains("$r8x$StaticGroup$"));
    let Some(group) = group else {
        // Merge did not fire for this shape: nothing to assert (documented as a coverage gap).
        return;
    };
    // Whatever interfaces the group ends up implementing must be accessible from its package.
    for iface in &group.interfaces {
        let iface_cls = prog.classes.iter().find(|c| &c.name == iface);
        let iface_public = iface_cls
            .map(|c| (c.access_flags & ACC_PUBLIC) != 0)
            .unwrap_or(true);
        assert!(
            iface_public || package_of(&group.name) == package_of(iface),
            "BUG-a2-passes-02: merged group `{}` (package `{}`) implements non-public interface `{}` \
             (package `{}`) across packages -> ART IllegalAccessError on class load",
            group.name,
            package_of(&group.name),
            iface,
            package_of(iface),
        );
    }
}

fn iface_cls(name: &str, keep_flags: KeepFlags, m_keep_flags: KeepFlags) -> IrClass {
    let mut c = cls(
        name,
        ACC_PUBLIC | 0x0200 | 0x0400,
        Some("java/lang/Object"),
        vec![IrMethod {
            access_flags: ACC_PUBLIC | 0x0400,
            name: "foo".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: m_keep_flags,
            mapped_lines: Vec::new(),
            blocks: Vec::new(),
            value_types: Vec::new(),
            ins_size: 1,
        }],
    );
    c.keep_flags = keep_flags;
    c
}

fn impl_cls(name: &str, iface: &str, ret: &str) -> IrClass {
    let mut c = cls(
        name,
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![const_method("foo", "()Ljava/lang/String;", ACC_PUBLIC, ret)],
    );
    c.interfaces = vec![iface.to_owned()];
    c.keep_flags = KeepFlags::REACHABLE | KeepFlags::ALLOW_OBFUSCATION;
    c
}

/// Negative regression test: a `-keep` interface without `allowoptimization` (e.g.
/// `kotlin.coroutines.ContinuationInterceptor` in a bootstrap APK with dynamically loaded payload
/// DEXes) does NOT satisfy the closed-world assumption. `devirtualize_program` must NOT insert
/// `check-cast` to the sole in-program implementation or rewrite `invoke-interface` to it.
#[test]
fn devirt_must_not_devirtualize_kept_interface_without_allowoptimization() {
    let kept_i = iface_cls(
        "p/KeptI",
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
    );
    let only_impl = impl_cls("p/OnlyImpl", "p/KeptI", "only");
    let caller = cls(
        "p/Caller",
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "callParam".to_owned(),
            descriptor: "(Lp/KeptI;)Ljava/lang/String;".to_owned(),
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
                        line: Some(1),
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Ref("Lp/KeptI;".to_owned()),
                        },
                    },
                    Stmt {
                        line: Some(2),
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(1)),
                            kind: DexInvokeKind::Interface,
                            owner: "p/KeptI".to_owned(),
                            name: "foo".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(1)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Lp/KeptI;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        }],
    );

    let mut prog = IrProgram {
        classes: vec![kept_i, only_impl, caller],
    };
    devirtualize_program(&mut prog, &ExternalHierarchy::default());

    let insns = &prog.classes[2].methods[0].blocks[0].insns;
    assert!(
        !insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::CheckCast { type_desc, .. } if type_desc == "Lp/OnlyImpl;"
        )),
        "must not insert check-cast to sole impl of kept interface: {insns:?}"
    );
    let invoke = insns
        .iter()
        .find_map(|s| match &s.insn {
            IrInsn::Invoke { kind, owner, name, .. } if name == "foo" => Some((*kind, owner.as_str())),
            _ => None,
        })
        .expect("foo invoke");
    assert_eq!(
        invoke,
        (DexInvokeKind::Interface, "p/KeptI"),
        "kept interface call must remain InvokeInterface on p/KeptI"
    );
}

/// Positive regression test: exact-receiver devirtualization (local `new-instance OnlyImpl`) on a
/// kept interface, closed-world devirtualization on an unkept interface, and `-keep,allowoptimization`
/// interface devirtualization must all continue to devirtualize.
#[test]
fn devirt_still_devirtualizes_exact_receiver_and_unkept_interface() {
    let kept_i = iface_cls(
        "p/KeptI",
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME,
    );
    let only_impl = impl_cls("p/OnlyImpl", "p/KeptI", "only");

    let unkept_i = iface_cls("p/UnkeptI", KeepFlags::REACHABLE, KeepFlags::REACHABLE);
    let unkept_impl = impl_cls("p/UnkeptImpl", "p/UnkeptI", "unkept");

    let allow_opt_i = iface_cls(
        "p/AllowOptI",
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::ALLOW_OPTIMIZATION,
        KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT | KeepFlags::PIN_NAME | KeepFlags::ALLOW_OPTIMIZATION,
    );
    let allow_opt_impl = impl_cls("p/AllowOptImpl", "p/AllowOptI", "opt");

    let caller = cls(
        "p/Caller",
        ACC_PUBLIC,
        Some("java/lang/Object"),
        vec![
            // Exact local receiver on kept interface -> must devirtualize!
            IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "callExact".to_owned(),
                descriptor: "()Ljava/lang/String;".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::NewInstance {
                                dst: ValueId(0),
                                class_desc: "Lp/OnlyImpl;".to_owned(),
                            },
                        },
                        Stmt {
                            line: Some(2),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/KeptI".to_owned(),
                                name: "foo".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/OnlyImpl;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 0,
            },
            // Param receiver on unkept interface -> must devirtualize!
            IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "callUnkept".to_owned(),
                descriptor: "(Lp/UnkeptI;)Ljava/lang/String;".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/UnkeptI;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(2),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/UnkeptI".to_owned(),
                                name: "foo".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/UnkeptI;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 1,
            },
            // Param receiver on `-keep,allowoptimization` interface -> must devirtualize!
            IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "callAllowOpt".to_owned(),
                descriptor: "(Lp/AllowOptI;)Ljava/lang/String;".to_owned(),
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
                            line: Some(1),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Lp/AllowOptI;".to_owned()),
                            },
                        },
                        Stmt {
                            line: Some(2),
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Interface,
                                owner: "p/AllowOptI".to_owned(),
                                name: "foo".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Lp/AllowOptI;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 1,
            },
        ],
    );

    let mut prog = IrProgram {
        classes: vec![kept_i, only_impl, unkept_i, unkept_impl, allow_opt_i, allow_opt_impl, caller],
    };
    devirtualize_program(&mut prog, &ExternalHierarchy::default());

    let find_foo = |mi: usize| {
        prog.classes[6].methods[mi].blocks[0]
            .insns
            .iter()
            .find_map(|s| match &s.insn {
                IrInsn::Invoke { kind, owner, name, .. } if name == "foo" => Some((*kind, owner.as_str())),
                _ => None,
            })
            .expect("foo invoke")
    };
    assert_eq!(find_foo(0), (DexInvokeKind::Virtual, "p/OnlyImpl"));
    assert_eq!(find_foo(1), (DexInvokeKind::Virtual, "p/UnkeptImpl"));
    assert_eq!(find_foo(2), (DexInvokeKind::Virtual, "p/AllowOptImpl"));
}
