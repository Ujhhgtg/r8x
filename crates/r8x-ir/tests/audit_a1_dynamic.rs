//! A1 dynamic-audit regression tests (audit swarm agent `a1-dynamic`).
//!
//! Both tests **fail on the current tree** and must turn green once the corresponding finding in
//! `docs/audit/a1-dynamic.md` is fixed. They drive the pass entry points directly
//! (`r8x_ir::opt::lambda_merge`), so they need no javac / dex / device.
//!
//! Findings covered:
//! * `BUG-A1-01` — `lambda_merge` decides where the merged `$r8x$LambdaGroup$N` class lives by
//!   scanning only the *SAM body* for non-public references (`sam_references_non_public`,
//!   `crates/r8x-ir/src/opt/lambda_merge.rs:684`). It ignores (a) the implemented interface's own
//!   accessibility and (b) the SAM method *descriptor* types. A package-private functional
//!   interface (or a package-private type in the SAM signature) therefore yields a group class in
//!   the root package that cannot implement/reference it → ART `IllegalAccessError` (see
//!   `work/audit/a1/repro_case01.py`).
//!
//! Run with `cargo test -p r8x-ir --test audit_a1_dynamic`.

use r8x_ir::ir::{
    BasicBlock, BlockId, IrClass, IrField, IrInsn, IrMethod, IrProgram, IrType, Stmt, Terminator,
    ValueId,
};
use r8x_ir::opt::lambda_merge::dedup_and_merge_stateless_lambdas;
use r8x_ir::opt::{ACC_ABSTRACT, ACC_FINAL, ACC_INTERFACE, ACC_PRIVATE, ACC_PUBLIC, ACC_STATIC, ACC_SYNTHETIC};
use r8x_symbols::KeepFlags;

const ACC_PACKAGE_PRIVATE: u16 = 0;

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

/// An abstract / interface method with no body.
fn abstract_method(name: &str, desc: &str, flags: u16) -> IrMethod {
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
        blocks: Vec::new(),
        value_types: Vec::new(),
        ins_size: 1,
    }
}

/// `int <name>(<params>) { return <value>; }` — body references nothing non-public, so
/// `sam_references_non_public()` returns false for it.
fn const_int_method(name: &str, desc: &str, flags: u16, params: usize, value: i32) -> IrMethod {
    let self_v = ValueId(0);
    let mut value_types = vec![IrType::Ref("Lp/Main$$ExternalSyntheticLambda0;".to_owned())];
    let mut insns = Vec::new();
    for slot in 0..params {
        let v = ValueId((slot + 1) as u32);
        value_types.push(IrType::Int);
        insns.push(Stmt {
            line: Some(1),
            insn: IrInsn::Param {
                dst: v,
                slot_offset: (slot + 1) as u16,
                ty: IrType::Int,
            },
        });
    }
    let dst = ValueId((params + 1) as u32);
    value_types.push(IrType::Int);
    insns.push(Stmt {
        line: Some(1),
        insn: IrInsn::ConstInt {
            dst,
            value,
        },
    });
    let _ = self_v;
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
            insns,
            terminator: Terminator::Return(Some(dst), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: 1,
    }
}

/// A `d8`-shaped stateless lambda singleton: `final synthetic` class with a single
/// `static final INSTANCE` field and one SAM method.
fn lambda_singleton(name: &str, iface: &str, sam_name: &str, sam_desc: &str, value: i32) -> IrClass {
    let self_desc = format!("L{name};");
    let mut c = cls(
        name,
        ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        Some("java/lang/Object"),
        vec![
            const_int_method("<init>", "()V", ACC_PRIVATE, 0, 0),
            const_int_method(sam_name, sam_desc, ACC_PUBLIC, 1, value),
        ],
    );
    c.interfaces = vec![iface.to_owned()];
    c.fields = vec![IrField {
        access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
        name: "INSTANCE".to_owned(),
        descriptor: self_desc,
        constant_value: None,
        signature: None,
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
    }];
    c
}

fn group_class(prog: &IrProgram) -> &IrClass {
    prog.classes
        .iter()
        .find(|c| c.name.contains("$r8x$LambdaGroup$"))
        .expect("expected a merged $r8x$LambdaGroup$ class")
}

/// BUG-A1-01 (a): the merged group must live in a package from which the implemented
/// interface is accessible. A package-private interface in `p` forces the group into `p`.
#[test]
fn a1_01_lambda_group_must_respect_package_private_interface() {
    let mut prog = IrProgram {
        classes: vec![
            // package-private (no ACC_PUBLIC) functional interface
            cls(
                "p/Main$F",
                ACC_INTERFACE | ACC_ABSTRACT,
                Some("java/lang/Object"),
                vec![abstract_method("get", "()I", ACC_PUBLIC | ACC_ABSTRACT)],
            ),
            lambda_singleton(
                "p/Main$$ExternalSyntheticLambda0",
                "p/Main$F",
                "get",
                "()I",
                1,
            ),
            lambda_singleton(
                "p/Main$$ExternalSyntheticLambda1",
                "p/Main$F",
                "get",
                "()I",
                2,
            ),
        ],
    };

    dedup_and_merge_stateless_lambdas(&mut prog);

    let group = group_class(&prog);
    assert_eq!(
        r8x_ir::opt::package_of(&group.name),
        "p",
        "merged lambda group `{}` must stay in package `p` so it can implement the \
         package-private interface `p/Main$F` (otherwise ART throws IllegalAccessError)",
        group.name
    );
}

/// BUG-A1-01 (b): even with a *public* interface, a package-private type in the SAM method
/// descriptor forces the group into that type's package.
#[test]
fn a1_01_lambda_group_must_respect_package_private_sam_descriptor_type() {
    let mut prog = IrProgram {
        classes: vec![
            // package-private argument type used by the SAM descriptor
            cls(
                "p/Main$Secret",
                ACC_PACKAGE_PRIVATE,
                Some("java/lang/Object"),
                vec![],
            ),
            // public functional interface: int take(p.Main$Secret)
            {
                let mut iface = cls(
                    "p/Main$F2",
                    ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
                    Some("java/lang/Object"),
                    vec![abstract_method(
                        "take",
                        "(Lp/Main$Secret;)I",
                        ACC_PUBLIC | ACC_ABSTRACT,
                    )],
                );
                iface.interfaces = Vec::new();
                iface
            },
            lambda_singleton(
                "p/Main$$ExternalSyntheticLambda2",
                "p/Main$F2",
                "take",
                "(Lp/Main$Secret;)I",
                1,
            ),
            lambda_singleton(
                "p/Main$$ExternalSyntheticLambda3",
                "p/Main$F2",
                "take",
                "(Lp/Main$Secret;)I",
                2,
            ),
        ],
    };

    dedup_and_merge_stateless_lambdas(&mut prog);

    let group = group_class(&prog);
    assert_eq!(
        r8x_ir::opt::package_of(&group.name),
        "p",
        "merged lambda group `{}` must stay in package `p`: its SAM descriptor \
         `(Lp/Main$Secret;)I` references the package-private type `p/Main$Secret`",
        group.name
    );
}
