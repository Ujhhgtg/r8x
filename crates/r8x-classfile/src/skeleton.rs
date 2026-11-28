//! Fast classfile skeleton parser and phase-1 raw `Code` reference scanner.

use crate::constant_pool::{
    ConstValue, ConstantPool, InvokeDynamicRef, MemberRef, MethodHandleKind, MethodHandleRef,
    Reader,
};
use anyhow::{Context, Result, bail};
use std::ops::Range;

/// Invocation opcode kind recorded during phase-1 reference scanning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InvokeKind {
    Virtual,
    Special,
    Static,
    Interface,
}

/// DEX annotation visibility level matching the `VISIBILITY_*` constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AnnotationVisibility {
    Build = 0,
    Runtime = 1,
    System = 2,
}

/// Raw JVM annotation value parsed from `RuntimeVisibleAnnotations` / `RuntimeInvisibleAnnotations`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnnotationValue {
    Byte(i32),
    Char(i32),
    Double(u64),
    Float(u32),
    Int(i32),
    Long(i64),
    Short(i32),
    Boolean(bool),
    String(String),
    Enum { type_desc: String, const_name: String },
    Class(String),
    Annotation(RawAnnotation),
    Array(Vec<AnnotationValue>),
    Null,
    Method {
        owner: String,
        name: String,
        descriptor: String,
    },
}

/// Name/value pair inside an annotation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnotationElement {
    pub name: String,
    pub value: AnnotationValue,
}

/// Parsed annotation attached to a class, field, or method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawAnnotation {
    pub descriptor: String,
    pub visibility: AnnotationVisibility,
    pub elements: Vec<AnnotationElement>,
}

/// `BootstrapMethods` attribute entry (JVMS §4.7.23).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapMethod {
    pub handle: MethodHandleRef,
    pub args: Vec<BootstrapArg>,
}

pub type BootstrapArg = ConstValue;

/// `EnclosingMethod` attribute (JVMS §4.7.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnclosingMethod {
    pub class_name: String,
    pub method_name: Option<String>,
    pub method_descriptor: Option<String>,
}

/// `InnerClasses` attribute entry (JVMS §4.7.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InnerClassInfo {
    pub inner_class: String,
    pub outer_class: Option<String>,
    pub inner_name: Option<String>,
    pub access_flags: u16,
}

/// Compact edge references extracted from a method's raw `Code` bytes without building IR.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MethodRefs {
    pub referenced_classes: Vec<String>,
    pub const_classes: Vec<String>,
    pub instantiated_classes: Vec<String>,
    pub field_refs: Vec<MemberRef>,
    pub method_refs: Vec<(InvokeKind, MemberRef)>,
    pub indy_calls: Vec<InvokeDynamicRef>,
    pub string_constants: Vec<String>,
}

/// Parsed JVM field metadata.
#[derive(Clone, Debug)]
pub struct FieldSkeleton {
    pub access_flags: u16,
    pub name: String,
    pub descriptor: String,
    pub constant_value: Option<ConstValue>,
    pub signature: Option<String>,
    pub annotations: Vec<RawAnnotation>,
}

/// Parsed JVM method metadata plus byte range of its `Code` attribute payload.
#[derive(Clone, Debug)]
pub struct MethodSkeleton {
    pub access_flags: u16,
    pub name: String,
    pub descriptor: String,
    /// Byte slice range inside the owning classfile covering the `Code` attribute payload
    /// (starting at `max_stack`).
    pub code_range: Option<Range<usize>>,
    pub exceptions: Vec<String>,
    pub signature: Option<String>,
    pub annotations: Vec<RawAnnotation>,
    pub annotation_default: Option<AnnotationValue>,
    pub parameter_annotations: Vec<Vec<RawAnnotation>>,
    pub refs: MethodRefs,
}

/// Complete classfile skeleton parsed in Phase 1.
#[derive(Clone, Debug)]
pub struct ClassSkeleton {
    pub minor_version: u16,
    pub major_version: u16,
    pub access_flags: u16,
    pub this_class: String,
    pub super_class: Option<String>,
    pub interfaces: Vec<String>,
    pub fields: Vec<FieldSkeleton>,
    pub methods: Vec<MethodSkeleton>,
    pub source_file: Option<String>,
    pub signature: Option<String>,
    pub bootstrap_methods: Vec<BootstrapMethod>,
    pub nest_host: Option<String>,
    pub nest_members: Vec<String>,
    pub enclosing_method: Option<EnclosingMethod>,
    pub inner_classes: Vec<InnerClassInfo>,
    pub annotations: Vec<RawAnnotation>,
}

/// Parse a classfile skeleton including Phase-1 bytecode reference scanning on methods.
pub fn parse_class_skeleton(bytes: &[u8]) -> Result<ClassSkeleton> {
    parse_class_skeleton_with_options(bytes, true)
}

/// Parse a classfile skeleton; when `scan_code` is `false` (e.g., boot/referenced stubs),
/// `Code` attribute bytes are indexed without scanning method bodies.
pub fn parse_class_skeleton_with_options(bytes: &[u8], scan_code: bool) -> Result<ClassSkeleton> {
    let cp = ConstantPool::parse(bytes)?;
    let mut r = Reader::with_pos(bytes, cp.after_offset);

    let access_flags = r.read_u16()?;
    let this_class_idx = r.read_u16()?;
    let this_class = cp
        .class_name(this_class_idx)
        .with_context(|| "invalid this_class")?;
    let super_idx = r.read_u16()?;
    let super_class = cp
        .optional_class_name(super_idx)
        .with_context(|| format!("invalid super_class in {this_class}"))?;

    let interfaces_count = r.read_u16()? as usize;
    let mut interfaces = Vec::with_capacity(interfaces_count);
    for _ in 0..interfaces_count {
        let iface_idx = r.read_u16()?;
        interfaces.push(cp.class_name(iface_idx)?);
    }

    let fields_count = r.read_u16()? as usize;
    let mut fields = Vec::with_capacity(fields_count);
    for _ in 0..fields_count {
        fields.push(parse_field(&mut r, &cp)?);
    }

    let methods_count = r.read_u16()? as usize;
    let mut methods = Vec::with_capacity(methods_count);
    for _ in 0..methods_count {
        methods.push(parse_method(&mut r, &cp, bytes, scan_code)?);
    }

    let mut source_file = None;
    let mut signature = None;
    let mut bootstrap_methods = Vec::new();
    let mut nest_host = None;
    let mut nest_members = Vec::new();
    let mut enclosing_method = None;
    let mut inner_classes = Vec::new();
    let mut annotations = Vec::new();

    let attrs_count = r.read_u16()? as usize;
    for _ in 0..attrs_count {
        let attr_name = cp.utf8(r.read_u16()?)?;
        let attr_len = r.read_u32()? as usize;
        let payload_start = r.pos;
        let payload = r.read_bytes(attr_len)?;
        let mut ar = Reader::new(payload);

        match attr_name.as_str() {
            "SourceFile" => {
                source_file = Some(cp.utf8(ar.read_u16()?)?);
            }
            "Signature" => {
                signature = Some(cp.utf8(ar.read_u16()?)?);
            }
            "BootstrapMethods" => {
                let count = ar.read_u16()? as usize;
                bootstrap_methods.reserve(count);
                for _ in 0..count {
                    let bsm_ref = ar.read_u16()?;
                    let handle = cp.method_handle(bsm_ref)?;
                    let num_args = ar.read_u16()? as usize;
                    let mut args = Vec::with_capacity(num_args);
                    for _ in 0..num_args {
                        args.push(cp.const_value(ar.read_u16()?)?);
                    }
                    bootstrap_methods.push(BootstrapMethod { handle, args });
                }
                resolve_enum_desc_bsm_args(&mut bootstrap_methods);
            }
            "NestHost" => {
                nest_host = Some(cp.class_name(ar.read_u16()?)?);
            }
            "NestMembers" => {
                let count = ar.read_u16()? as usize;
                nest_members.reserve(count);
                for _ in 0..count {
                    nest_members.push(cp.class_name(ar.read_u16()?)?);
                }
            }
            "EnclosingMethod" => {
                let class_name = cp.class_name(ar.read_u16()?)?;
                let method_idx = ar.read_u16()?;
                let (method_name, method_descriptor) = if method_idx == 0 {
                    (None, None)
                } else {
                    let (n, d) = cp.name_and_type(method_idx)?;
                    (Some(n), Some(d))
                };
                enclosing_method = Some(EnclosingMethod {
                    class_name,
                    method_name,
                    method_descriptor,
                });
            }
            "InnerClasses" => {
                let count = ar.read_u16()? as usize;
                inner_classes.reserve(count);
                for _ in 0..count {
                    let inner_idx = ar.read_u16()?;
                    let outer_idx = ar.read_u16()?;
                    let name_idx = ar.read_u16()?;
                    let inner_access = ar.read_u16()?;
                    inner_classes.push(InnerClassInfo {
                        inner_class: cp.class_name(inner_idx)?,
                        outer_class: cp.optional_class_name(outer_idx)?,
                        inner_name: if name_idx == 0 {
                            None
                        } else {
                            Some(cp.utf8(name_idx)?)
                        },
                        access_flags: inner_access,
                    });
                }
            }
            "PermittedSubclasses" => {
                let count = ar.read_u16()? as usize;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    let sub_internal = cp.class_name(ar.read_u16()?)?;
                    let sub_desc = if sub_internal.starts_with('[') {
                        sub_internal
                    } else {
                        format!("L{sub_internal};")
                    };
                    items.push(AnnotationValue::Class(sub_desc));
                }
                if !items.is_empty() {
                    annotations.push(RawAnnotation {
                        descriptor: "Ldalvik/annotation/PermittedSubclasses;".to_owned(),
                        visibility: AnnotationVisibility::System,
                        elements: vec![AnnotationElement {
                            name: "value".to_owned(),
                            value: AnnotationValue::Array(items),
                        }],
                    });
                }
            }
            "RuntimeVisibleAnnotations" => {
                parse_annotations(&mut ar, &cp, AnnotationVisibility::Runtime, &mut annotations)?;
            }
            "RuntimeInvisibleAnnotations" => {
                parse_annotations(&mut ar, &cp, AnnotationVisibility::Build, &mut annotations)?;
            }
            _ => {
                let _ = payload_start;
            }
        }
    }

    Ok(ClassSkeleton {
        minor_version: cp.minor_version,
        major_version: cp.major_version,
        access_flags,
        this_class,
        super_class,
        interfaces,
        fields,
        methods,
        source_file,
        signature,
        bootstrap_methods,
        nest_host,
        nest_members,
        enclosing_method,
        inner_classes,
        annotations,
    })
}

/// Resolve `ConstValue::Dynamic` entries of type `Ljava/lang/Enum$EnumDesc;` referenced as
/// `SwitchBootstraps.typeSwitch` bootstrap arguments into `ConstValue::EnumDesc`.
fn resolve_enum_desc_bsm_args(bsms: &mut [BootstrapMethod]) {
    fn resolve_class_desc(arg: &ConstValue, bsms: &[BootstrapMethod]) -> Option<String> {
        let ConstValue::Dynamic {
            bsm_index,
            descriptor,
            ..
        } = arg
        else {
            return None;
        };
        if descriptor != "Ljava/lang/constant/ClassDesc;" {
            return None;
        }
        let cd_bsm = bsms.get(*bsm_index as usize)?;
        if cd_bsm.handle.owner != "java/lang/invoke/ConstantBootstraps"
            || cd_bsm.handle.name != "invoke"
        {
            return None;
        }
        let Some(ConstValue::MethodHandle(mh)) = cd_bsm.args.first() else {
            return None;
        };
        if mh.owner != "java/lang/constant/ClassDesc" {
            return None;
        }
        match (mh.name.as_str(), cd_bsm.args.get(1), cd_bsm.args.get(2)) {
            ("of", Some(ConstValue::String(name)), None) => Some(name.replace('.', "/")),
            ("of", Some(ConstValue::String(pkg)), Some(ConstValue::String(name))) => {
                if pkg.is_empty() {
                    Some(name.clone())
                } else {
                    Some(format!("{}/{name}", pkg.replace('.', "/")))
                }
            }
            ("ofDescriptor", Some(ConstValue::String(desc)), None) => {
                if desc.starts_with('L') && desc.ends_with(';') && desc.len() > 2 {
                    Some(desc[1..desc.len() - 1].to_owned())
                } else {
                    Some(desc.clone())
                }
            }
            ("ofInternalName", Some(ConstValue::String(name)), None) => Some(name.clone()),
            _ => None,
        }
    }

    let snapshot = bsms.to_vec();
    for bsm in bsms.iter_mut() {
        for arg in &mut bsm.args {
            let ConstValue::Dynamic {
                bsm_index,
                descriptor,
                ..
            } = arg
            else {
                continue;
            };
            if descriptor != "Ljava/lang/Enum$EnumDesc;" {
                continue;
            }
            let Some(ed_bsm) = snapshot.get(*bsm_index as usize) else {
                continue;
            };
            if ed_bsm.handle.owner != "java/lang/invoke/ConstantBootstraps"
                || ed_bsm.handle.name != "invoke"
            {
                continue;
            }
            let Some(ConstValue::MethodHandle(mh)) = ed_bsm.args.first() else {
                continue;
            };
            if mh.owner != "java/lang/Enum$EnumDesc" || mh.name != "of" {
                continue;
            }
            let Some(enum_class) = ed_bsm
                .args
                .get(1)
                .and_then(|a| resolve_class_desc(a, &snapshot))
            else {
                continue;
            };
            let Some(ConstValue::String(const_name)) = ed_bsm.args.get(2) else {
                continue;
            };
            *arg = ConstValue::EnumDesc {
                enum_class,
                const_name: const_name.clone(),
            };
        }
    }
}

fn parse_field(r: &mut Reader<'_>, cp: &ConstantPool<'_>) -> Result<FieldSkeleton> {
    let access_flags = r.read_u16()?;
    let name = cp.utf8(r.read_u16()?)?;
    let descriptor = cp.utf8(r.read_u16()?)?;
    let attrs_count = r.read_u16()? as usize;

    let mut constant_value = None;
    let mut signature = None;
    let mut annotations = Vec::new();

    for _ in 0..attrs_count {
        let attr_name = cp.utf8(r.read_u16()?)?;
        let attr_len = r.read_u32()? as usize;
        let payload = r.read_bytes(attr_len)?;
        let mut ar = Reader::new(payload);
        match attr_name.as_str() {
            "ConstantValue" => {
                constant_value = Some(cp.const_value(ar.read_u16()?)?);
            }
            "Signature" => {
                signature = Some(cp.utf8(ar.read_u16()?)?);
            }
            "RuntimeVisibleAnnotations" => {
                parse_annotations(&mut ar, cp, AnnotationVisibility::Runtime, &mut annotations)?;
            }
            "RuntimeInvisibleAnnotations" => {
                parse_annotations(&mut ar, cp, AnnotationVisibility::Build, &mut annotations)?;
            }
            _ => {}
        }
    }

    Ok(FieldSkeleton {
        access_flags,
        name,
        descriptor,
        constant_value,
        signature,
        annotations,
    })
}

fn parse_method(
    r: &mut Reader<'_>,
    cp: &ConstantPool<'_>,
    class_bytes: &[u8],
    scan_code: bool,
) -> Result<MethodSkeleton> {
    let access_flags = r.read_u16()?;
    let name = cp.utf8(r.read_u16()?)?;
    let descriptor = cp.utf8(r.read_u16()?)?;
    let attrs_count = r.read_u16()? as usize;

    let mut code_range = None;
    let mut exceptions = Vec::new();
    let mut signature = None;
    let mut annotations = Vec::new();
    let mut annotation_default = None;
    let mut parameter_annotations: Vec<Vec<RawAnnotation>> = Vec::new();
    let mut refs = MethodRefs::default();

    for _ in 0..attrs_count {
        let attr_name = cp.utf8(r.read_u16()?)?;
        let attr_len = r.read_u32()? as usize;
        let payload_start = r.pos;
        let payload = r.read_bytes(attr_len)?;
        let payload_end = r.pos;
        let mut ar = Reader::new(payload);

        match attr_name.as_str() {
            "Code" => {
                code_range = Some(payload_start..payload_end);
                if scan_code {
                    refs = scan_code_refs(&class_bytes[payload_start..payload_end], cp)?;
                }
            }
            "Exceptions" => {
                let count = ar.read_u16()? as usize;
                exceptions.reserve(count);
                for _ in 0..count {
                    exceptions.push(cp.class_name(ar.read_u16()?)?);
                }
            }
            "Signature" => {
                signature = Some(cp.utf8(ar.read_u16()?)?);
            }
            "RuntimeVisibleAnnotations" => {
                parse_annotations(&mut ar, cp, AnnotationVisibility::Runtime, &mut annotations)?;
            }
            "RuntimeInvisibleAnnotations" => {
                parse_annotations(&mut ar, cp, AnnotationVisibility::Build, &mut annotations)?;
            }
            "AnnotationDefault" => {
                annotation_default = Some(parse_element_value(
                    &mut ar,
                    cp,
                    AnnotationVisibility::Runtime,
                )?);
            }
            "RuntimeVisibleParameterAnnotations" => {
                parse_parameter_annotations(
                    &mut ar,
                    cp,
                    AnnotationVisibility::Runtime,
                    &mut parameter_annotations,
                )?;
            }
            "RuntimeInvisibleParameterAnnotations" => {
                parse_parameter_annotations(
                    &mut ar,
                    cp,
                    AnnotationVisibility::Build,
                    &mut parameter_annotations,
                )?;
            }
            "MethodParameters" => {
                let count = ar.read_u8()? as usize;
                let mut access_flags_vals = Vec::with_capacity(count);
                let mut name_vals = Vec::with_capacity(count);
                for _ in 0..count {
                    let name_idx = ar.read_u16()?;
                    let acc = ar.read_u16()?;
                    access_flags_vals.push(AnnotationValue::Int(acc as i32));
                    let name_val = if name_idx == 0 {
                        AnnotationValue::Null
                    } else {
                        AnnotationValue::String(cp.utf8(name_idx)?)
                    };
                    name_vals.push(name_val);
                }
                annotations.push(RawAnnotation {
                    descriptor: "Ldalvik/annotation/MethodParameters;".to_owned(),
                    visibility: AnnotationVisibility::System,
                    elements: vec![
                        AnnotationElement {
                            name: "accessFlags".to_owned(),
                            value: AnnotationValue::Array(access_flags_vals),
                        },
                        AnnotationElement {
                            name: "names".to_owned(),
                            value: AnnotationValue::Array(name_vals),
                        },
                    ],
                });
            }
            _ => {}
        }
    }

    Ok(MethodSkeleton {
        access_flags,
        name,
        descriptor,
        code_range,
        exceptions,
        signature,
        annotations,
        annotation_default,
        parameter_annotations,
        refs,
    })
}

fn parse_parameter_annotations(
    r: &mut Reader<'_>,
    cp: &ConstantPool<'_>,
    visibility: AnnotationVisibility,
    out: &mut Vec<Vec<RawAnnotation>>,
) -> Result<()> {
    let num_params = r.read_u8()? as usize;
    if out.len() < num_params {
        out.resize_with(num_params, Vec::new);
    }
    for slot in &mut out[..num_params] {
        parse_annotations(r, cp, visibility, slot)?;
    }
    Ok(())
}

fn parse_annotations(
    r: &mut Reader<'_>,
    cp: &ConstantPool<'_>,
    visibility: AnnotationVisibility,
    out: &mut Vec<RawAnnotation>,
) -> Result<()> {
    let count = r.read_u16()? as usize;
    out.reserve(count);
    for _ in 0..count {
        out.push(parse_annotation(r, cp, visibility)?);
    }
    Ok(())
}

fn parse_annotation(
    r: &mut Reader<'_>,
    cp: &ConstantPool<'_>,
    visibility: AnnotationVisibility,
) -> Result<RawAnnotation> {
    let type_desc = cp.utf8(r.read_u16()?)?;
    let num_pairs = r.read_u16()? as usize;
    let mut elements = Vec::with_capacity(num_pairs);
    for _ in 0..num_pairs {
        let name = cp.utf8(r.read_u16()?)?;
        let value = parse_element_value(r, cp, visibility)?;
        elements.push(AnnotationElement { name, value });
    }
    Ok(RawAnnotation {
        descriptor: type_desc,
        visibility,
        elements,
    })
}

fn parse_element_value(
    r: &mut Reader<'_>,
    cp: &ConstantPool<'_>,
    visibility: AnnotationVisibility,
) -> Result<AnnotationValue> {
    let tag = r.read_u8()?;
    match tag {
        b'B' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Int(v) => Ok(AnnotationValue::Byte(v)),
            other => bail!("invalid Byte annotation const {other:?}"),
        },
        b'C' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Int(v) => Ok(AnnotationValue::Char(v)),
            other => bail!("invalid Char annotation const {other:?}"),
        },
        b'S' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Int(v) => Ok(AnnotationValue::Short(v)),
            other => bail!("invalid Short annotation const {other:?}"),
        },
        b'I' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Int(v) => Ok(AnnotationValue::Int(v)),
            other => bail!("invalid Int annotation const {other:?}"),
        },
        b'Z' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Int(v) => Ok(AnnotationValue::Boolean(v != 0)),
            other => bail!("invalid Boolean annotation const {other:?}"),
        },
        b'F' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Float(bits) => Ok(AnnotationValue::Float(bits)),
            other => bail!("invalid Float annotation const {other:?}"),
        },
        b'D' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Double(bits) => Ok(AnnotationValue::Double(bits)),
            other => bail!("invalid Double annotation const {other:?}"),
        },
        b'J' => match cp.const_value(r.read_u16()?)? {
            ConstValue::Long(v) => Ok(AnnotationValue::Long(v)),
            other => bail!("invalid Long annotation const {other:?}"),
        },
        b's' => Ok(AnnotationValue::String(cp.utf8(r.read_u16()?)?)),
        b'e' => {
            let type_desc = cp.utf8(r.read_u16()?)?;
            let const_name = cp.utf8(r.read_u16()?)?;
            Ok(AnnotationValue::Enum {
                type_desc,
                const_name,
            })
        }
        b'c' => Ok(AnnotationValue::Class(cp.utf8(r.read_u16()?)?)),
        b'@' => Ok(AnnotationValue::Annotation(parse_annotation(r, cp, visibility)?)),
        b'[' => {
            let count = r.read_u16()? as usize;
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(parse_element_value(r, cp, visibility)?);
            }
            Ok(AnnotationValue::Array(items))
        }
        other => bail!("unknown annotation element_value tag 0x{other:02x}"),
    }
}

/// Phase-1 linear scan of raw JVM `Code` attribute bytes without constructing CFG/IR.
pub fn scan_code_refs(code_payload: &[u8], cp: &ConstantPool<'_>) -> Result<MethodRefs> {
    let mut r = Reader::new(code_payload);
    let _max_stack = r.read_u16()?;
    let _max_locals = r.read_u16()?;
    let code_len = r.read_u32()? as usize;
    let code = r.read_bytes(code_len)?;

    let mut refs = MethodRefs::default();
    let mut pc = 0usize;
    while pc < code.len() {
        let op = code[pc];
        match op {
            // 1-byte opcodes
            0x00..=0x0f
            | 0x1a..=0x35
            | 0x3b..=0x83
            | 0x85..=0x98
            | 0xac..=0xb1
            | 0xbe
            | 0xbf
            | 0xc2
            | 0xc3
            | 0xca
            | 0xfe
            | 0xff => pc += 1,

            // 2-byte opcodes with no CP reference
            0x10 | 0x15..=0x19 | 0x36..=0x3a | 0xa9 | 0xbc => pc += 2,

            // ldc (u8 CP index)
            0x12 => {
                let idx = *code
                    .get(pc + 1)
                    .ok_or_else(|| anyhow::anyhow!("truncated ldc at pc {pc}"))?
                    as u16;
                record_ldc_ref(cp, idx, &mut refs)?;
                pc += 2;
            }

            // ldc_w / ldc2_w (u16 CP index)
            0x13 | 0x14 => {
                let idx = read_u16_at(code, pc + 1)?;
                if op == 0x13 {
                    record_ldc_ref(cp, idx, &mut refs)?;
                }
                pc += 3;
            }

            // 3-byte opcodes with no CP reference
            0x11 | 0x84 | 0x99..=0xa8 | 0xc6 | 0xc7 => pc += 3,

            // field access
            0xb2..=0xb5 => {
                let idx = read_u16_at(code, pc + 1)?;
                let m = cp.member_ref(idx)?;
                push_class_ref(&m.owner, &mut refs.referenced_classes);
                refs.field_refs.push(m);
                pc += 3;
            }

            // invokevirtual / invokespecial / invokestatic
            0xb6..=0xb8 => {
                let idx = read_u16_at(code, pc + 1)?;
                let kind = match op {
                    0xb6 => InvokeKind::Virtual,
                    0xb7 => InvokeKind::Special,
                    0xb8 => InvokeKind::Static,
                    _ => unreachable!(),
                };
                let m = cp.member_ref(idx)?;
                push_class_ref(&m.owner, &mut refs.referenced_classes);
                refs.method_refs.push((kind, m));
                pc += 3;
            }

            // invokeinterface (5 bytes)
            0xb9 => {
                let idx = read_u16_at(code, pc + 1)?;
                let m = cp.member_ref(idx)?;
                push_class_ref(&m.owner, &mut refs.referenced_classes);
                refs.method_refs.push((InvokeKind::Interface, m));
                pc += 5;
            }

            // invokedynamic (5 bytes)
            0xba => {
                let idx = read_u16_at(code, pc + 1)?;
                refs.indy_calls.push(cp.invoke_dynamic(idx)?);
                pc += 5;
            }

            // new
            0xbb => {
                let idx = read_u16_at(code, pc + 1)?;
                let cls = cp.class_name(idx)?;
                push_class_ref(&cls, &mut refs.instantiated_classes);
                push_class_ref(&cls, &mut refs.referenced_classes);
                pc += 3;
            }

            // anewarray / checkcast / instanceof
            0xbd | 0xc0 | 0xc1 => {
                let idx = read_u16_at(code, pc + 1)?;
                let cls = cp.class_name(idx)?;
                push_class_ref(&cls, &mut refs.referenced_classes);
                pc += 3;
            }

            // multianewarray (4 bytes)
            0xc5 => {
                let idx = read_u16_at(code, pc + 1)?;
                let cls = cp.class_name(idx)?;
                push_class_ref(&cls, &mut refs.referenced_classes);
                pc += 4;
            }

            // tableswitch
            0xaa => {
                let aligned = (pc + 4) & !3;
                let low = read_i32_at(code, aligned + 4)? as i64;
                let high = read_i32_at(code, aligned + 8)? as i64;
                if high < low {
                    bail!("invalid tableswitch bounds low={low} high={high} at pc {pc}");
                }
                let count = usize::try_from(high - low + 1)?;
                pc = aligned + 12 + count * 4;
            }

            // lookupswitch
            0xab => {
                let aligned = (pc + 4) & !3;
                let npairs = read_u32_at(code, aligned + 4)? as usize;
                pc = aligned + 8 + npairs * 8;
            }

            // wide
            0xc4 => {
                let sub = *code
                    .get(pc + 1)
                    .ok_or_else(|| anyhow::anyhow!("truncated wide opcode at pc {pc}"))?;
                if sub == 0x84 {
                    pc += 6;
                } else {
                    pc += 4;
                }
            }

            // goto_w / jsr_w
            0xc8 | 0xc9 => pc += 5,

            other => bail!("unknown JVM opcode 0x{other:02x} at pc {pc}"),
        }
    }

    let exc_count = r.read_u16()? as usize;
    for _ in 0..exc_count {
        let _start_pc = r.read_u16()?;
        let _end_pc = r.read_u16()?;
        let _handler_pc = r.read_u16()?;
        let catch_type = r.read_u16()?;
        if catch_type != 0 {
            push_class_ref(&cp.class_name(catch_type)?, &mut refs.referenced_classes);
        }
    }

    Ok(refs)
}

fn record_ldc_ref(cp: &ConstantPool<'_>, idx: u16, refs: &mut MethodRefs) -> Result<()> {
    match cp.const_value(idx)? {
        ConstValue::Class(cls) => {
            push_class_ref(&cls, &mut refs.referenced_classes);
            push_class_ref(&cls, &mut refs.const_classes);
        }
        ConstValue::String(s) => {
            refs.string_constants.push(s);
        }
        ConstValue::MethodType(desc) => {
            push_descriptor_class_refs(&desc, &mut refs.referenced_classes);
        }
        ConstValue::MethodHandle(mh) => {
            push_class_ref(&mh.owner, &mut refs.referenced_classes);
            push_descriptor_class_refs(&mh.descriptor, &mut refs.referenced_classes);
            let member = MemberRef {
                owner: mh.owner.clone(),
                name: mh.name.clone(),
                descriptor: mh.descriptor.clone(),
                is_interface: mh.is_interface,
            };
            match mh.kind {
                MethodHandleKind::GetField
                | MethodHandleKind::GetStatic
                | MethodHandleKind::PutField
                | MethodHandleKind::PutStatic => {
                    refs.field_refs.push(member);
                }
                MethodHandleKind::InvokeVirtual => {
                    refs.method_refs.push((InvokeKind::Virtual, member));
                }
                MethodHandleKind::InvokeStatic => {
                    refs.method_refs.push((InvokeKind::Static, member));
                }
                MethodHandleKind::InvokeSpecial | MethodHandleKind::NewInvokeSpecial => {
                    if mh.kind == MethodHandleKind::NewInvokeSpecial {
                        push_class_ref(&mh.owner, &mut refs.instantiated_classes);
                    }
                    refs.method_refs.push((InvokeKind::Special, member));
                }
                MethodHandleKind::InvokeInterface => {
                    refs.method_refs.push((InvokeKind::Interface, member));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn push_descriptor_class_refs(desc: &str, out: &mut Vec<String>) {
    let bytes = desc.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'L' {
            let start = i + 1;
            if let Some(semi) = desc[start..].find(';') {
                out.push(desc[start..start + semi].to_owned());
                i = start + semi + 1;
                continue;
            }
        }
        i += 1;
    }
}

/// Strip leading `[` array dimensions and `L...;` wrappers to extract referenced class internal name.
pub fn unwrap_array_internal_name(raw: &str) -> Option<&str> {
    let trimmed = raw.trim_start_matches('[');
    if trimmed.len() == raw.len() {
        Some(raw)
    } else if trimmed.starts_with('L') && trimmed.ends_with(';') && trimmed.len() > 2 {
        Some(&trimmed[1..trimmed.len() - 1])
    } else {
        None
    }
}

fn push_class_ref(raw: &str, out: &mut Vec<String>) {
    if let Some(name) = unwrap_array_internal_name(raw) {
        out.push(name.to_owned());
    }
}

#[inline]
pub(crate) fn read_u16_at(code: &[u8], off: usize) -> Result<u16> {
    let s = code
        .get(off..off + 2)
        .ok_or_else(|| anyhow::anyhow!("truncated u16 operand at bytecode offset {off}"))?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

#[inline]
pub(crate) fn read_u32_at(code: &[u8], off: usize) -> Result<u32> {
    let s = code
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("truncated u32 operand at bytecode offset {off}"))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub(crate) fn read_i32_at(code: &[u8], off: usize) -> Result<i32> {
    Ok(read_u32_at(code, off)? as i32)
}
