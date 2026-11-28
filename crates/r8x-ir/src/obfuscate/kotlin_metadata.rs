//! Schema-directed edits of Kotlin JVM metadata; unrelated protobuf fields and string indices stay intact.

mod strings;

use super::{ClassMapping, rewrite_method_desc, rewrite_type_desc};
use crate::ir::{AnnotationElement, AnnotationValue, IrProgram, RawAnnotation};
use r8x_symbols::proto::{Message, Wire, read_varint, write_varint};
use rustc_hash::{FxHashMap, FxHashSet};
use strings::{Names, decode_data, default_descriptor, encode_data, unpack};

pub(super) const ANNOTATION: &str = "Lkotlin/Metadata;";

pub(super) struct Nesting {
    pub root: Vec<usize>,
    groups: FxHashMap<usize, Vec<usize>>,
    pub object_fields: FxHashSet<(usize, usize)>,
}

impl Nesting {
    pub fn new(program: &IrProgram, indices: &FxHashMap<String, usize>, sorted: &[usize]) -> Self {
        let classes = &program.classes;
        let annotated: Vec<_> = classes.iter().map(|class| {
            class.annotations.iter().any(|ann| ann.descriptor == ANNOTATION)
        }).collect();
        let mut root: Vec<_> = (0..classes.len()).collect();
        let mut groups = FxHashMap::<_, Vec<_>>::default();
        let mut object_fields = FxHashSet::default();
        for &child in sorted {
            let class = &classes[child];
            let Some((outer, short)) = class.inner_classes.iter().find_map(|entry| {
                let outer = entry.outer_class.as_ref()?;
                let short = entry.inner_name.as_ref()?;
                (entry.inner_class == class.name && class.name.strip_prefix(outer)?.strip_prefix('$')? == short)
                    .then(|| (indices.get(outer).copied(), short.as_str()))
            }).and_then(|(outer, short)| Some((outer?, short))) else { continue };
            if !(annotated[child] && annotated[outer]) { continue; }
            root[child] = root[outer];
            groups.entry(root[child]).or_insert_with(|| vec![root[child]]).push(child);
            let descriptor = format!("L{};", class.name);
            if let Some(field) = classes[outer].fields.iter().position(|field| {
                field.name == short && field.descriptor == descriptor && field.access_flags & super::ACC_STATIC != 0
            }) {
                object_fields.insert((outer, field));
            }
        }
        Self { root, groups, object_fields }
    }

    pub fn group(&self, root: usize) -> &[usize] {
        self.groups.get(&root).map_or_else(|| std::slice::from_ref(&self.root[root]), Vec::as_slice)
    }
}

fn is_kotlin_builtin_type(name: &str) -> bool {
    matches!(
        name,
        "kotlin/Unit"
            | "kotlin/Any"
            | "kotlin/Nothing"
            | "kotlin/Boolean"
            | "kotlin/Byte"
            | "kotlin/Short"
            | "kotlin/Char"
            | "kotlin/Int"
            | "kotlin/Long"
            | "kotlin/Float"
            | "kotlin/Double"
            | "kotlin/String"
            | "kotlin/Array"
    )
}

pub(super) struct Index<'a> {
    classes: FxHashMap<&'a str, &'a ClassMapping>,
    renames: &'a FxHashMap<String, String>,
    inputs: &'a FxHashSet<String>,
}

impl<'a> Index<'a> {
    pub fn new(
        classes: &'a [ClassMapping],
        renames: &'a FxHashMap<String, String>,
        inputs: &'a FxHashSet<String>,
    ) -> Self {
        Self {
            classes: classes.iter().map(|class| (class.orig_name.as_str(), class)).collect(),
            renames,
            inputs,
        }
    }

    fn removed(&self, name: &str) -> bool {
        self.inputs.contains(name) && !self.classes.contains_key(name)
    }

    fn rename(&self, name: &str) -> String {
        self.renames.get(name).cloned().unwrap_or_else(|| name.to_owned())
    }

    pub fn rewrite(&self, ann: &mut RawAnnotation, owner: &ClassMapping) -> Option<()> {
        let kind = match value(ann, "k") {
            Some(AnnotationValue::Int(kind)) => *kind,
            None => 1,
            _ => return None,
        };
        if let Some(version) = value(ann, "mv") {
            let AnnotationValue::Array(version) = version else { return None };
            if !matches!(version.first(), Some(AnnotationValue::Int(1 | 2))) {
                return None;
            }
        }
        let original = string_array(ann, "d1")?;
        if kind == 4 {
            let parts = original.iter().filter(|part| !self.removed(part)).map(|part| self.rename(part)).collect::<Vec<_>>();
            if parts != original {
                set_value(ann, "d1", array(parts));
            }
            return Some(());
        }
        if kind == 3 && original.is_empty() {
            return Some(());
        }
        let root = match kind {
            1 => Node::Class,
            2 | 5 => Node::Package,
            3 => Node::Lambda,
            _ => return None,
        };
        let bytes = decode_data(&original)?;
        let mut input = bytes.as_slice();
        let table_len = usize::try_from(read_varint(&mut input)?).ok()?;
        let (table, body) = input.split_at_checked(table_len)?;
        let mut message = Message::decode(body)?;
        let mut names = Names::read(Message::decode(table)?, string_array(ann, "d2")?)?;
        let facet = match value(ann, "xs") {
            Some(AnnotationValue::String(facade)) if kind == 5 && !facade.is_empty() => {
                if self.removed(facade) {
                    return None;
                }
                Some(self.rename(facade))
            }
            None if kind != 5 => None,
            Some(AnnotationValue::String(_)) if kind != 5 => None,
            _ => return None,
        };
        let mut rewrite = Rewriter { index: self, owner, names: &mut names, class_kind: (message.var(1).unwrap_or(6) >> 6) & 7 };
        if !rewrite.visit(root, &mut message, &[], 0)? {
            return None;
        }
        if !names.retired.is_empty() {
            let mut still_referenced = FxHashSet::default();
            collect_referenced_string_indices(root, &message, &mut still_referenced);
            names.scrub_unreferenced(&still_referenced);
        }
        names.finish();
        let new_table = names.table.encode();
        let new_body = message.encode();
        if new_table != table || new_body != body || names.scrubbed {
            let mut encoded = Vec::new();
            write_varint(&mut encoded, new_table.len() as u64);
            encoded.extend(new_table);
            encoded.extend(new_body);
            set_value(ann, "d1", array(encode_data(&encoded)));
            if !names.raw.is_empty() {
                set_value(ann, "d2", array(names.raw));
            }
        }
        if let Some(facade) = facet {
            set_value(ann, "xs", AnnotationValue::String(facade));
        }
        Some(())
    }
}

fn value<'a>(ann: &'a RawAnnotation, name: &str) -> Option<&'a AnnotationValue> {
    ann.elements.iter().find(|elem| elem.name == name).map(|elem| &elem.value)
}

fn set_value(ann: &mut RawAnnotation, name: &str, new_value: AnnotationValue) {
    if let Some(elem) = ann.elements.iter_mut().find(|elem| elem.name == name) {
        elem.value = new_value;
    } else {
        ann.elements.push(AnnotationElement { name: name.to_owned(), value: new_value });
    }
}

fn string_array(ann: &RawAnnotation, name: &str) -> Option<Vec<String>> {
    match value(ann, name) {
        None => Some(Vec::new()),
        Some(AnnotationValue::Array(items)) => items.iter().map(|item| match item {
            AnnotationValue::String(text) => Some(text.clone()),
            _ => None,
        }).collect(),
        _ => None,
    }
}

fn array(strings: Vec<String>) -> AnnotationValue {
    AnnotationValue::Array(strings.into_iter().map(AnnotationValue::String).collect())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Node {
    Class, Package, Constructor, Function, Lambda, Property, LocalProperty, EnumEntry, Type,
    Argument, TypeTable, TypeParameter, ValueParameter, TypeAlias, Annotation, AnnotationArgument,
    AnnotationValue, Contract, Effect, Expression,
}

impl Node {
    fn child(self, number: u32) -> Option<Self> {
        use Node::*;
        Some(match (self, number) {
            (Class, 5) | (Function | Lambda | Property | LocalProperty, 4) | (TypeAlias, 3) => TypeParameter,
            (Class, 6 | 18 | 20 | 23) | (Function | Lambda, 3 | 5 | 10 | 14)
            | (Property | LocalProperty, 3 | 5 | 12 | 18) | (TypeAlias, 4 | 6)
            | (ValueParameter, 3 | 4 | 9) | (TypeParameter, 5) | (Type, 5 | 10 | 13 | 15 | 18)
            | (Argument, 2) | (TypeTable, 1) | (Expression, 4) => Type,
            (Class, 8) => Constructor,
            (Class, 9) | (Package, 3) => Function,
            (Class, 10) | (Package, 4) => Property,
            (Class | Package, 102) => LocalProperty,
            (Class, 11) | (Package, 5) => TypeAlias,
            (Class, 13) => EnumEntry,
            (Class | Package | Function | Lambda, 30) => TypeTable,
            (Constructor, 2) | (Function | Lambda, 6 | 13) | (Property | LocalProperty, 6 | 17) => ValueParameter,
            (Type, 2) => Argument,
            (Class, 25) | (Constructor, 3) | (Function | Lambda, 12 | 34) | (Property | LocalProperty, 14..=16 | 33..=35)
            | (EnumEntry, 2) | (Type, 17 | 100) | (TypeParameter, 100) | (ValueParameter, 7)
            | (TypeAlias, 8) | (AnnotationValue, 8) => Annotation,
            (Annotation, 2) => AnnotationArgument,
            (AnnotationArgument, 2) | (AnnotationValue, 9) | (ValueParameter, 8) => AnnotationValue,
            (Function | Lambda, 32) => Contract,
            (Contract, 1) => Effect,
            (Effect, 2 | 3) | (Expression, 6 | 7) => Expression,
            _ => return None,
        })
    }
}

struct Rewriter<'a, 'index> {
    index: &'a Index<'index>,
    owner: &'a ClassMapping,
    names: &'a mut Names,
    class_kind: u64,
}

impl Rewriter<'_, '_> {
    fn visit(&mut self, node: Node, msg: &mut Message, inherited: &[Message], depth: u8) -> Option<bool> {
        use Node::*;
        if depth > 96 {
            return None;
        }
        let table = if matches!(node, Class | Package | Function | Lambda) {
            match msg.bytes(30) {
                Some(bytes) => Some(submessages(&Message::decode(bytes)?, 1)?),
                None => None,
            }
        } else {
            None
        };
        let types = table.as_deref().unwrap_or(inherited);
        match node {
            Class => {
                msg.var(3)?;
            }
            Function | Constructor | Lambda => {
                if !self.callable(msg, types, node)? {
                    return Some(false);
                }
            }
            Property | LocalProperty => {
                if !self.property(msg, types, node == LocalProperty)? {
                    return Some(false);
                }
            }
            EnumEntry => {
                let index = msg.var(1)?;
                let name = self.names.get(index)?;
                let descriptor = format!("L{};", self.owner.orig_name);
                let Some(field) = self.owner.fields.iter().find(|field| field.orig_name == name && field.orig_descriptor == descriptor) else {
                    return Some(false);
                };
                msg.set_var(1, self.names.remap(index, field.obf_name.clone())?);
            }
            Type if let Some(index) = msg.var(6)
                && !is_kotlin_builtin_type(self.names.get(index)?)
                && self.index.removed(&self.names.get(index)?.replace('.', "$")) =>
            {
                self.names.retire(index);
                for (tag, wire) in &msg.fields {
                    if let Some(child) = node.child(*tag)
                        && matches!(tag, 2 | 10 | 13)
                        && let Wire::Bytes(bytes) = wire
                        && let Some(sub) = Message::decode(bytes)
                    {
                        collect_referenced_string_indices(child, &sub, &mut self.names.retired);
                    }
                }
                msg.set_var(6, self.names.intern("kotlin/Any".into(), false));
                msg.fields.retain(|(tag, _)| !matches!(tag, 2 | 10 | 11 | 13 | 14));
            }
            Annotation if self.index.removed(&self.names.get(msg.var(1)?)?.replace('.', "$")) => {
                return Some(false);
            }
            AnnotationValue if let (Some(class), Some(index)) = (msg.var(6), msg.var(7)) => {
                let owner = self.names.get(class)?.replace('.', "$");
                let name = self.names.get(index)?;
                if let Some(class) = self.index.classes.get(owner.as_str())
                    && let Some(field) = class.fields.iter().find(|field| field.orig_name == name && field.orig_descriptor == format!("L{owner};"))
                {
                    msg.set_var(7, self.names.remap(index, field.obf_name.clone())?);
                }
            }
            _ => {}
        }
        let inline_prop_name = (node == Class
            && msg.bytes(18).is_none()
            && msg.var(24).is_none())
            .then(|| msg.var(17))
            .flatten();
        let mut synth_inline_type: Option<(u32, Wire)> = None;
        for (number, mut wire) in std::mem::take(&mut msg.fields) {
            if let Some(child) = node.child(number) {
                let Wire::Bytes(bytes) = &mut wire else { return None };
                let mut nested = Message::decode(bytes)?;
                if !self.visit(child, &mut nested, types, depth + 1)? {
                    if node == Class
                        && number == 10
                        && synth_inline_type.is_none()
                        && let Some(prop_name_idx) = inline_prop_name
                        && nested.var(2) == Some(prop_name_idx)
                    {
                        if let Some(tbytes) = nested.bytes(3)
                            && let Some(mut tmsg) = Message::decode(tbytes)
                            && self.visit(Type, &mut tmsg, types, depth + 1)?
                        {
                            synth_inline_type = Some((18, Wire::Bytes(tmsg.encode())));
                            // Retire property fields other than the preserved return type (tag 3).
                            nested.fields.retain(|(t, _)| *t != 3);
                        } else if let Some(tid) = nested.var(9) {
                            synth_inline_type = Some((24, Wire::Var(tid)));
                        }
                    }
                    collect_referenced_string_indices(child, &nested, &mut self.names.retired);
                    continue;
                }
                *bytes = nested.encode();
            } else if matches!((node, number), (Class, 3 | 4 | 7 | 16 | 17 | 103) | (Type, 6) | (Annotation, 1) | (AnnotationValue, 6) | (Function | Lambda, 101)) {
                let mut changed = Vec::new();
                for index in unpack(&wire)? {
                    let old = self.names.get(index)?;
                    let mapped = match (node, number) {
                        (Class, 3) => {
                            let is_local = old.starts_with('.');
                            let dotted = self.owner.obf_name.replace('$', ".");
                            if is_local {
                                format!(".{dotted}")
                            } else {
                                dotted
                            }
                        }
                        (Class, 4) => {
                            let descriptor = format!("L{}${old};", self.owner.orig_name);
                            let Some(field) = self.owner.fields.iter().find(|field| field.orig_name == old && field.orig_descriptor == descriptor) else {
                                self.names.retire(index);
                                continue;
                            };
                            field.obf_name.clone()
                        }
                        (Class, 7) => {
                            let nested = format!("{}${old}", self.owner.orig_name);
                            if self.index.removed(&nested) {
                                self.names.retire(index);
                                continue;
                            }
                            let mapped = self.index.rename(&nested);
                            let prefix = format!("{}$", self.owner.obf_name);
                            let Some(short) = mapped.strip_prefix(&prefix) else {
                                self.names.retire(index);
                                continue;
                            };
                            short.to_owned()
                        }
                        (Class, 17) => {
                            // `inline_class_underlying_property_name` must keep matching `KmProperty.name`
                            // so `kotlin-metadata-jvm` can resolve `inlineClassUnderlyingType`.
                            old.to_owned()
                        }
                        (Class, 103) | (Function | Lambda, 101) => self.index.rename(old),
                        _ => {
                            if node == Type && number == 6 && is_kotlin_builtin_type(old) {
                                old.to_owned()
                            } else {
                                let (is_local, body) = match old.strip_prefix('.') {
                                    Some(rest) => (true, rest),
                                    None => (false, old),
                                };
                                let internal = body.replace('.', "$");
                                if node == Class && number == 16 && self.index.removed(&internal) {
                                    self.names.retire(index);
                                    continue;
                                }
                                self.index.renames.get(&internal).filter(|name| *name != &internal)
                                    .map_or_else(|| old.to_owned(), |name| {
                                        let dotted = name.replace('$', ".");
                                        if is_local { format!(".{dotted}") } else { dotted }
                                    })
                            }
                        }
                    };
                    changed.push(self.names.remap(index, mapped)?);
                }
                if changed.is_empty() { continue; }
                wire = if matches!(wire, Wire::Var(_)) { Wire::Var(changed[0]) } else {
                    let mut bytes = Vec::new();
                    for index in changed { write_varint(&mut bytes, index); }
                    Wire::Bytes(bytes)
                };
            }
            msg.fields.push((number, wire));
        }
        if let Some(inline_field) = synth_inline_type {
            msg.fields.push(inline_field);
        }
        Some(true)
    }

    fn type_desc(&self, msg: &Message, inline: u32, indexed: u32, types: &[Message]) -> Option<String> {
        let index = if let Some(bytes) = msg.bytes(inline) {
            Message::decode(bytes)?.var(6)?
        } else {
            types.get(usize::try_from(msg.var(indexed)?).ok()?)?.var(6)?
        };
        Some(default_descriptor(self.names.get(index)?))
    }

    fn inferred_method(&self, msg: &Message, types: &[Message], ctor: bool) -> Option<String> {
        let mut desc = String::from("(");
        if !ctor && (msg.bytes(5).is_some() || msg.var(8).is_some()) {
            desc.push_str(&self.type_desc(msg, 5, 8, types)?);
        }
        for param in submessages(msg, if ctor { 2 } else { 6 })? {
            desc.push_str(&self.type_desc(&param, 3, 5, types)?);
        }
        desc.push(')');
        if ctor {
            desc.push('V');
        } else {
            desc.push_str(&self.type_desc(msg, 3, 7, types)?);
        }
        Some(desc)
    }

    fn callable(&mut self, msg: &mut Message, types: &[Message], node: Node) -> Option<bool> {
        let ctor = node == Node::Constructor;
        let logical = if ctor { "<init>" } else { self.names.get(msg.var(2)?)? }.to_owned();
        let mut signature = Message::decode(msg.bytes(100).unwrap_or_default())?;
        let name = match signature.var(1) {
            Some(index) => self.names.get(index)?,
            None => &logical,
        }.to_owned();
        let desc = match signature.var(2) {
            Some(index) => self.names.get(index)?.to_owned(),
            None => match self.inferred_method(msg, types, ctor) {
                Some(desc) => desc,
                None => {
                    return Some(node == Node::Lambda || (ctor && self.class_kind == 4));
                }
            },
        };
        let backing = self.owner.methods.iter().find(|method| method.orig_name == name && method.orig_descriptor == desc);
        if backing.is_none() && node != Node::Lambda && !(ctor && self.class_kind == 4) {
            return Some(false);
        }
        let renamed = backing.map_or(name.as_str(), |method| &method.obf_name);
        let rename_logical = !ctor && renamed != name;
        if rename_logical {
            let index = msg.var(2)?;
            msg.set_var(2, self.names.remap(index, renamed.to_owned())?);
        }
        if name != renamed && (signature.var(1).is_some() || !rename_logical) {
            let new_idx = match signature.var(1) {
                Some(old_idx) => self.names.remap(old_idx, renamed.to_owned())?,
                None => self.names.intern(renamed.to_owned(), false),
            };
            signature.set_var(1, new_idx);
        }
        let rewritten = rewrite_method_desc(&desc, self.index.renames);
        if rewritten != desc {
            let new_idx = match signature.var(2) {
                Some(old_idx) => self.names.remap(old_idx, rewritten)?,
                None => self.names.intern(rewritten, false),
            };
            signature.set_var(2, new_idx);
        }
        if !signature.fields.is_empty() {
            set_bytes(msg, 100, signature.encode());
        }
        Some(true)
    }

    fn property(&mut self, msg: &mut Message, types: &[Message], local: bool) -> Option<bool> {
        let property = self.names.get(msg.var(2)?)?.to_owned();
        let Some(bytes) = msg.bytes(100) else { return Some(true) };
        let mut signatures = Message::decode(bytes)?;
        let prop_type = self.type_desc(msg, 3, 9, types);
        let outer = (self.class_kind == 6).then(|| self.owner.orig_name.rsplit_once('$'))
            .flatten().and_then(|(outer, _)| self.index.classes.get(outer));
        let mut had_backing = false;
        let mut alive = false;
        for (tag, mut wire) in std::mem::take(&mut signatures.fields) {
            if (1..=5).contains(&tag) {
                let Wire::Bytes(bytes) = &mut wire else { return None };
                let mut sig = Message::decode(bytes)?;
                let name = match sig.var(1) {
                    Some(index) => self.names.get(index)?.to_owned(),
                    None if tag == 1 => property.clone(),
                    None => continue,
                };
                let desc = match sig.var(2) {
                    Some(index) => self.names.get(index)?.to_owned(),
                    None if tag == 1 => match prop_type.clone() {
                        Some(desc) => desc,
                        None => continue,
                    },
                    None => continue,
                };
                let backing = if tag == 1 {
                    std::iter::once(self.owner).chain(outer.copied()).find_map(|class| {
                        class.fields.iter().find(|field| field.orig_name == name && field.orig_descriptor == desc).map(|field| &field.obf_name)
                    })
                } else {
                    self.owner.methods.iter().find(|method| method.orig_name == name && method.orig_descriptor == desc).map(|method| &method.obf_name)
                };
                had_backing |= matches!(tag, 1 | 3 | 4);
                if backing.is_none() && !local {
                    for &(sig_tag, ref sig_wire) in &sig.fields {
                        if matches!(sig_tag, 1 | 2)
                            && let Wire::Var(idx) = sig_wire
                        {
                            self.names.retire(*idx);
                        }
                    }
                    continue;
                }
                alive |= matches!(tag, 1 | 3 | 4);
                if let Some(renamed) = backing && *renamed != name {
                    let new_idx = match sig.var(1) {
                        Some(old_idx) => self.names.remap(old_idx, renamed.clone())?,
                        None => self.names.intern(renamed.clone(), false),
                    };
                    sig.set_var(1, new_idx);
                }
                let rewritten = if tag == 1 {
                    rewrite_type_desc(&desc, self.index.renames)
                } else {
                    rewrite_method_desc(&desc, self.index.renames)
                };
                if rewritten != desc {
                    let new_idx = match sig.var(2) {
                        Some(old_idx) => self.names.remap(old_idx, rewritten)?,
                        None => self.names.intern(rewritten, false),
                    };
                    sig.set_var(2, new_idx);
                }
                *bytes = sig.encode();
            }
            signatures.fields.push((tag, wire));
        }
        set_bytes(msg, 100, signatures.encode());
        Some(!had_backing || alive || local)
    }
}

fn submessages(msg: &Message, number: u32) -> Option<Vec<Message>> {
    msg.fields.iter().filter(|(tag, _)| *tag == number).map(|(_, wire)| match wire {
        Wire::Bytes(bytes) => Message::decode(bytes),
        _ => None,
    }).collect()
}

fn set_bytes(msg: &mut Message, number: u32, bytes: Vec<u8>) {
    if let Some((_, wire)) = msg.fields.iter_mut().rev().find(|(tag, wire)| *tag == number && matches!(wire, Wire::Bytes(_))) {
        *wire = Wire::Bytes(bytes);
    } else {
        msg.fields.push((number, Wire::Bytes(bytes)));
    }
}

fn collect_referenced_string_indices(node: Node, msg: &Message, out: &mut FxHashSet<u64>) {
    use Node::*;
    for (number, wire) in &msg.fields {
        if let Some(child) = node.child(*number) {
            if let Wire::Bytes(bytes) = wire
                && let Some(sub) = Message::decode(bytes)
            {
                collect_referenced_string_indices(child, &sub, out);
            }
            continue;
        }
        let is_str_tag = matches!(
            (node, *number),
            (Class, 3 | 4 | 7 | 16 | 17 | 101 | 103)
                | (Package, 101)
                | (Function | Lambda, 2 | 101)
                | (Property | LocalProperty, 2)
                | (TypeParameter | ValueParameter | TypeAlias, 2)
                | (EnumEntry, 1)
                | (Type, 4 | 6 | 9 | 12)
                | (Annotation | AnnotationArgument, 1)
                | (AnnotationValue, 5 | 6 | 7)
        );
        if is_str_tag {
            if let Some(vals) = unpack(wire) {
                out.extend(vals);
            }
            continue;
        }
        if *number == 100 && let Wire::Bytes(bytes) = wire && let Some(ext) = Message::decode(bytes) {
            match node {
                Constructor | Function | Lambda => {
                    for (et, ew) in &ext.fields {
                        if matches!(*et, 1 | 2)
                            && let Wire::Var(idx) = ew
                        {
                            out.insert(*idx);
                        }
                    }
                }
                Property | LocalProperty => {
                    for (et, ew) in &ext.fields {
                        if (1..=5).contains(et)
                            && let Wire::Bytes(sb) = ew
                            && let Some(sub) = Message::decode(sb)
                        {
                            for (st, sw) in &sub.fields {
                                if matches!(*st, 1 | 2)
                                    && let Wire::Var(idx) = sw
                                {
                                    out.insert(*idx);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::AnnotationVisibility;
    use crate::obfuscate::{FieldMapping, MethodMapping};

    fn encode_7to8(bytes: &[u8]) -> Vec<String> {
        let mut packed = Vec::new();
        let mut acc: u16 = 0;
        let mut bits = 0u32;
        for &b in bytes {
            acc |= u16::from(b) << bits;
            bits += 8;
            while bits >= 7 {
                let septet = (acc & 0x7f) as u8;
                let ch = ((septet.wrapping_add(1)) & 0x7f) as u8;
                packed.push(char::from(ch));
                acc >>= 7;
                bits -= 7;
            }
        }
        if bits > 0 {
            let septet = (acc & 0x7f) as u8;
            let ch = ((septet.wrapping_add(1)) & 0x7f) as u8;
            packed.push(char::from(ch));
        }
        vec![packed.into_iter().collect()]
    }

    fn str_record(range: Option<u64>, pred: Option<u64>, op: Option<u64>, literal: Option<&str>, substr: Option<[u64; 2]>, replace: Option<[u64; 2]>) -> Wire {
        let mut rec = Message::default();
        if let Some(r) = range { rec.fields.push((1, Wire::Var(r))); }
        if let Some(p) = pred { rec.fields.push((2, Wire::Var(p))); }
        if let Some(o) = op { rec.fields.push((3, Wire::Var(o))); }
        if let Some([a, b]) = substr {
            let mut bytes = Vec::new();
            write_varint(&mut bytes, a);
            write_varint(&mut bytes, b);
            rec.fields.push((4, Wire::Bytes(bytes)));
        }
        if let Some([f, t]) = replace {
            let mut bytes = Vec::new();
            write_varint(&mut bytes, f);
            write_varint(&mut bytes, t);
            rec.fields.push((5, Wire::Bytes(bytes)));
        }
        if let Some(lit) = literal { rec.fields.push((6, Wire::Bytes(lit.as_bytes().to_vec()))); }
        Wire::Bytes(rec.encode())
    }

    fn pack_d1_d2(table: &Message, body: &Message, d2: &[&str], use_7to8: bool) -> RawAnnotation {
        let mut blob = Vec::new();
        let table_bytes = table.encode();
        write_varint(&mut blob, table_bytes.len() as u64);
        blob.extend(table_bytes);
        blob.extend(body.encode());
        let d1 = if use_7to8 { encode_7to8(&blob) } else { encode_data(&blob) };
        RawAnnotation {
            descriptor: ANNOTATION.to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: vec![
                AnnotationElement { name: "k".to_owned(), value: AnnotationValue::Int(1) },
                AnnotationElement { name: "mv".to_owned(), value: AnnotationValue::Array(vec![AnnotationValue::Int(2), AnnotationValue::Int(0), AnnotationValue::Int(0)]) },
                AnnotationElement { name: "d1".to_owned(), value: array(d1) },
                AnnotationElement { name: "d2".to_owned(), value: array(d2.iter().map(|s| (*s).to_owned()).collect()) },
            ],
        }
    }

    #[test]
    fn decodes_7to8_string_table_predefined_substring_replace_and_desc_to_class_id() {
        let table = Message {
            fields: vec![
                (1, str_record(None, Some(14), None, None, None, None)), // 0: predefined "kotlin/String"
                (1, str_record(None, None, Some(2), None, None, None)),     // 1: DESC_TO_CLASS_ID "Lpkg/Outer$Inner;" -> "pkg/Outer.Inner"
                (1, str_record(None, None, None, Some("ab_hello_yz"), Some([3, 8]), Some([b'l' as u64, b'x' as u64]))), // 2: "hexxo"
                (5, Wire::Var(1)), // local index 1
            ],
        };
        let names = Names::read(table, vec![String::new(), "Lpkg/Outer$Inner;".to_owned()]).unwrap();
        assert_eq!(names.get(0), Some("kotlin/String"));
        assert_eq!(names.get(1), Some("pkg/Outer.Inner"));
        assert_eq!(names.get(2), Some("hexxo"));

        assert_eq!(default_descriptor("kotlin/Int"), "I");
        assert_eq!(default_descriptor("kotlin/LongArray"), "[J");
        assert_eq!(default_descriptor("kotlin/Unit"), "V");
        assert_eq!(default_descriptor("kotlin/collections/MutableMap.MutableEntry"), "Ljava/util/Map$Entry;");
        assert_eq!(default_descriptor("kotlin/Function2"), "Lkotlin/jvm/functions/Function2;");
        assert_eq!(default_descriptor("kotlin/Enum.Companion"), "Lkotlin/jvm/internal/EnumCompanionObject;");

        let sample = vec![0u8, 1, 127, 128, 255, 42];
        let seven = encode_7to8(&sample);
        assert_eq!(decode_data(&seven).as_deref(), Some(sample.as_slice()));
        let exact = vec![0u8, 1, 2, 127, 128, 254, 255];
        assert_eq!(decode_data(&encode_7to8(&exact)), Some(exact.clone()));
        assert_eq!(decode_data(&encode_data(&exact)), Some(exact));
    }

    #[test]
    fn rewrites_class_members_properties_companion_nested_sealed_enum_and_prunes_removed() {
        // String indices:
        // 0: "pkg/Api" (local)
        // 1: "pkg/DeadSealed"
        // 2: "Companion"
        // 3: "NestedLive"
        // 4: "NestedDead"
        // 5: "VAL_A"
        // 6: "VAL_DEAD"
        // 7: "liveFun"
        // 8: "kotlin/String" (predef 14)
        // 9: "deadFun"
        // 10: "prop"
        // 11: "getProp"
        // 12: "()Ljava/lang/String;"
        // 13: "deadProp"
        // 14: "Lpkg/DeadAnno;"
        // 15: "Lpkg/LiveParam;"
        // 16: "Lpkg/DeadParam;"
        // 17: "pkg/RemovedSup"
        // 18: "pkg/EnumRef"
        // 19: "ENUM_X"
        let table = Message {
            fields: vec![
                (1, str_record(Some(8), None, None, None, None, None)),   // 0..7
                (1, str_record(None, Some(14), None, None, None, None)),  // 8: kotlin/String
                (1, str_record(Some(11), None, None, None, None, None)),  // 9..19
                (5, Wire::Var(0)),
            ],
        };
        let d2 = [
            "pkg/Api", "pkg/DeadSealed", "Companion", "NestedLive", "NestedDead",
            "VAL_A", "VAL_DEAD", "liveFun", "",
            "deadFun", "prop", "getProp", "()Ljava/lang/String;", "deadProp",
            "pkg/DeadAnno", "pkg/LiveParam", "pkg/DeadParam", "pkg/RemovedSup",
            "pkg/EnumRef", "ENUM_X",
        ];

        let mut type_str = Message::default();
        type_str.fields.push((6, Wire::Var(8))); // kotlin/String
        let mut type_dead = Message::default();
        type_dead.fields.push((6, Wire::Var(16))); // pkg/DeadParam -> should become kotlin/Any
        let mut type_live = Message::default();
        type_live.fields.push((6, Wire::Var(15))); // pkg/LiveParam -> obfuscated
        let mut type_sup_dead = Message::default();
        type_sup_dead.fields.push((6, Wire::Var(17))); // pkg/RemovedSup -> kotlin/Any

        let ctor_msg = Message::default(); // ()V inferred

        // liveFun(Lpkg/LiveParam;)Ljava/lang/String; with inferred desc (no tag 2 in JvmMethodSignature!)
        let vp_live = Message { fields: vec![(3, Wire::Bytes(type_live.encode()))] };
        let live_fun = Message {
            fields: vec![
                (2, Wire::Var(7)),
                (3, Wire::Bytes(type_str.encode())),
                (6, Wire::Bytes(vp_live.encode())),
            ],
        };
        let vp_dead = Message { fields: vec![(3, Wire::Bytes(type_dead.encode()))] };
        let dead_fun = Message {
            fields: vec![
                (2, Wire::Var(9)),
                (3, Wire::Bytes(type_str.encode())),
                (6, Wire::Bytes(vp_dead.encode())),
            ],
        };

        // live property with backing field (inferred desc) + getter
        let field_sig = Message { fields: vec![] }; // infers prop name & kotlin/String -> Ljava/lang/String;
        let getter_sig = Message { fields: vec![(1, Wire::Var(11)), (2, Wire::Var(12))] };
        let prop_sigs = Message {
            fields: vec![(1, Wire::Bytes(field_sig.encode())), (3, Wire::Bytes(getter_sig.encode()))],
        };
        let live_prop = Message {
            fields: vec![
                (2, Wire::Var(10)),
                (3, Wire::Bytes(type_str.encode())),
                (100, Wire::Bytes(prop_sigs.encode())),
            ],
        };
        let dead_field_sig = Message { fields: vec![] };
        let dead_prop_sigs = Message { fields: vec![(1, Wire::Bytes(dead_field_sig.encode()))] };
        let dead_prop = Message {
            fields: vec![
                (2, Wire::Var(13)),
                (3, Wire::Bytes(type_str.encode())),
                (100, Wire::Bytes(dead_prop_sigs.encode())),
            ],
        };

        let dead_ann = Message { fields: vec![(1, Wire::Var(14))] };
        let enum_arg_val = Message { fields: vec![(6, Wire::Var(18)), (7, Wire::Var(19))] };
        let enum_arg = Message { fields: vec![(2, Wire::Bytes(enum_arg_val.encode()))] };
        let live_ann = Message {
            fields: vec![(1, Wire::Var(15)), (2, Wire::Bytes(enum_arg.encode()))],
        };

        let body = Message {
            fields: vec![
                (3, Wire::Var(0)),                                // fq_name = pkg/Api
                (4, Wire::Var(2)),                                // companion = Companion
                (6, Wire::Bytes(type_sup_dead.encode())),         // removed supertype -> kotlin/Any
                (7, Wire::Var(3)),                                // nested Live
                (7, Wire::Var(4)),                                // nested Dead (removed)
                (8, Wire::Bytes(ctor_msg.encode())),              // <init>()V
                (9, Wire::Bytes(live_fun.encode())),
                (9, Wire::Bytes(dead_fun.encode())),
                (10, Wire::Bytes(live_prop.encode())),
                (10, Wire::Bytes(dead_prop.encode())),
                (13, Wire::Bytes(Message { fields: vec![(1, Wire::Var(5))] }.encode())), // VAL_A
                (13, Wire::Bytes(Message { fields: vec![(1, Wire::Var(6))] }.encode())), // VAL_DEAD
                (16, Wire::Var(1)),                               // dead sealed subclass
                (25, Wire::Bytes(dead_ann.encode())),             // dead annotation
                (25, Wire::Bytes(live_ann.encode())),             // live annotation w/ EnumRef.ENUM_X
            ],
        };
        let mut ann = pack_d1_d2(&table, &body, &d2, true);

        let api_map = ClassMapping {
            synthesized: false,
            orig_name: "pkg/Api".to_owned(),
            obf_name: "o/a".to_owned(),
            orig_source_file: None,
            fields: vec![
                FieldMapping { synthesized: false, orig_name: "Companion".to_owned(), obf_name: "c0".to_owned(), orig_descriptor: "Lpkg/Api$Companion;".to_owned() },
                FieldMapping { synthesized: false, orig_name: "VAL_A".to_owned(), obf_name: "e0".to_owned(), orig_descriptor: "Lpkg/Api;".to_owned() },
                FieldMapping { synthesized: false, orig_name: "prop".to_owned(), obf_name: "f0".to_owned(), orig_descriptor: "Ljava/lang/String;".to_owned() },
            ],
            methods: vec![
                MethodMapping { synthesized: false, outline: false, orig_name: "<init>".to_owned(), obf_name: "<init>".to_owned(), orig_descriptor: "()V".to_owned(), non_inlined_line_ranges: vec![], mapped_lines: vec![], pc_line_ranges: vec![] },
                MethodMapping { synthesized: false, outline: false, orig_name: "liveFun".to_owned(), obf_name: "m0".to_owned(), orig_descriptor: "(Lpkg/LiveParam;)Ljava/lang/String;".to_owned(), non_inlined_line_ranges: vec![], mapped_lines: vec![], pc_line_ranges: vec![] },
                MethodMapping { synthesized: false, outline: false, orig_name: "getProp".to_owned(), obf_name: "g0".to_owned(), orig_descriptor: "()Ljava/lang/String;".to_owned(), non_inlined_line_ranges: vec![], mapped_lines: vec![], pc_line_ranges: vec![] },
            ],
        };
        let nested_map = ClassMapping {
            synthesized: false, orig_name: "pkg/Api$NestedLive".to_owned(), obf_name: "o/a$NL".to_owned(),
            orig_source_file: None, fields: vec![], methods: vec![],
        };
        let live_param_map = ClassMapping {
            synthesized: false, orig_name: "pkg/LiveParam".to_owned(), obf_name: "o/b".to_owned(),
            orig_source_file: None, fields: vec![], methods: vec![],
        };
        let enum_ref_map = ClassMapping {
            synthesized: false, orig_name: "pkg/EnumRef".to_owned(), obf_name: "o/c".to_owned(),
            orig_source_file: None,
            fields: vec![FieldMapping { synthesized: false, orig_name: "ENUM_X".to_owned(), obf_name: "x0".to_owned(), orig_descriptor: "Lpkg/EnumRef;".to_owned() }],
            methods: vec![],
        };
        let mappings = [api_map, nested_map, live_param_map, enum_ref_map];
        let mut renames = FxHashMap::default();
        for c in &mappings { renames.insert(c.orig_name.clone(), c.obf_name.clone()); }
        let inputs: FxHashSet<String> = [
            "pkg/Api", "pkg/Api$NestedLive", "pkg/Api$NestedDead", "pkg/DeadSealed",
            "pkg/DeadAnno", "pkg/LiveParam", "pkg/DeadParam", "pkg/RemovedSup", "pkg/EnumRef",
        ].into_iter().map(str::to_owned).collect();

        let index = Index::new(&mappings, &renames, &inputs);
        index.rewrite(&mut ann, &mappings[0]).expect("rewrite succeeds");

        // Decode rewritten d1/d2 and check all updates.
        let bytes = decode_data(&string_array(&ann, "d1").unwrap()).unwrap();
        let mut slice = bytes.as_slice();
        let tlen = usize::try_from(read_varint(&mut slice).unwrap()).unwrap();
        let (tbl, body_bytes) = slice.split_at_checked(tlen).unwrap();
        let out_names = Names::read(Message::decode(tbl).unwrap(), string_array(&ann, "d2").unwrap()).unwrap();
        let out_msg = Message::decode(body_bytes).unwrap();

        assert_eq!(out_names.get(out_msg.var(3).unwrap()), Some("o/a"));
        assert_eq!(out_names.get(out_msg.var(4).unwrap()), Some("c0"));
        assert_eq!(out_names.get(out_msg.var(7).unwrap()), Some("NL"));
        assert!(out_msg.fields.iter().all(|(t, _)| *t != 16), "dead sealed subclass pruned");
        assert_eq!(submessages(&out_msg, 6).unwrap().len(), 1);
        assert_eq!(out_names.get(submessages(&out_msg, 6).unwrap()[0].var(6).unwrap()), Some("kotlin/Any"));

        let funs = submessages(&out_msg, 9).unwrap();
        assert_eq!(funs.len(), 1, "deadFun pruned");
        assert_eq!(out_names.get(funs[0].var(2).unwrap()), Some("m0"));
        let fun_sig = Message::decode(funs[0].bytes(100).unwrap()).unwrap();
        assert_eq!(out_names.get(fun_sig.var(2).unwrap()), Some("(Lo/b;)Ljava/lang/String;"));

        let props = submessages(&out_msg, 10).unwrap();
        assert_eq!(props.len(), 1, "deadProp pruned");
        let ps = Message::decode(props[0].bytes(100).unwrap()).unwrap();
        let fsig = Message::decode(ps.bytes(1).unwrap()).unwrap();
        assert_eq!(out_names.get(fsig.var(1).unwrap()), Some("f0"));
        let gsig = Message::decode(ps.bytes(3).unwrap()).unwrap();
        assert_eq!(out_names.get(gsig.var(1).unwrap()), Some("g0"));

        let enums = submessages(&out_msg, 13).unwrap();
        assert_eq!(enums.len(), 1);
        assert_eq!(out_names.get(enums[0].var(1).unwrap()), Some("e0"));

        let anns = submessages(&out_msg, 25).unwrap();
        assert_eq!(anns.len(), 1, "DeadAnno pruned");
        let aarg = submessages(&anns[0], 2).unwrap();
        let aval = Message::decode(aarg[0].bytes(2).unwrap()).unwrap();
        assert_eq!(out_names.get(aval.var(6).unwrap()), Some("o/c"));
        assert_eq!(out_names.get(aval.var(7).unwrap()), Some("x0"));

        let out_d2 = string_array(&ann, "d2").unwrap();
        for leaked in [
            "pkg/Api", "pkg/DeadSealed", "Companion", "NestedDead", "VAL_A", "VAL_DEAD",
            "liveFun", "deadFun", "getProp", "deadProp", "pkg/DeadAnno", "pkg/LiveParam",
            "pkg/DeadParam", "pkg/RemovedSup", "pkg/EnumRef", "ENUM_X",
        ] {
            assert!(!out_d2.iter().any(|s| s == leaked), "scrubbed name `{leaked}` leaked in d2: {out_d2:?}");
        }
    }

    #[test]
    fn rewrites_package_lambda_multifile_facade_and_part_metadata() {
        let m_dummy = ClassMapping {
            synthesized: false, orig_name: "pkg/FacadeKt__Part1Kt".to_owned(), obf_name: "o/p1".to_owned(),
            orig_source_file: None, fields: vec![], methods: vec![],
        };
        let facade_map = ClassMapping {
            synthesized: false, orig_name: "pkg/FacadeKt".to_owned(), obf_name: "o/f".to_owned(),
            orig_source_file: None, fields: vec![], methods: vec![],
        };
        let mappings = [m_dummy, facade_map];
        let mut renames = FxHashMap::default();
        renames.insert("pkg/FacadeKt__Part1Kt".to_owned(), "o/p1".to_owned());
        renames.insert("pkg/FacadeKt".to_owned(), "o/f".to_owned());
        let inputs: FxHashSet<String> = [
            "pkg/FacadeKt__Part1Kt", "pkg/FacadeKt__DeadPartKt", "pkg/FacadeKt",
        ].into_iter().map(str::to_owned).collect();
        let index = Index::new(&mappings, &renames, &inputs);

        // k=4 MultiFileClassFacade
        let mut k4 = RawAnnotation {
            descriptor: ANNOTATION.to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: vec![
                AnnotationElement { name: "k".to_owned(), value: AnnotationValue::Int(4) },
                AnnotationElement { name: "d1".to_owned(), value: array(vec!["pkg/FacadeKt__Part1Kt".into(), "pkg/FacadeKt__DeadPartKt".into()]) },
            ],
        };
        index.rewrite(&mut k4, &mappings[1]).unwrap();
        assert_eq!(string_array(&k4, "d1").unwrap(), vec!["o/p1"]);

        // k=5 MultiFileClassPart
        let table = Message { fields: vec![(1, str_record(None, None, None, None, None, None))] };
        let mut blob = Vec::new();
        let tb = table.encode();
        write_varint(&mut blob, tb.len() as u64);
        blob.extend(tb);
        let mut k5 = RawAnnotation {
            descriptor: ANNOTATION.to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: vec![
                AnnotationElement { name: "k".to_owned(), value: AnnotationValue::Int(5) },
                AnnotationElement { name: "xs".to_owned(), value: AnnotationValue::String("pkg/FacadeKt".into()) },
                AnnotationElement { name: "d1".to_owned(), value: array(encode_data(&blob)) },
                AnnotationElement { name: "d2".to_owned(), value: array(vec!["pkg".into()]) },
            ],
        };
        index.rewrite(&mut k5, &mappings[0]).unwrap();
        assert_eq!(value(&k5, "xs"), Some(&AnnotationValue::String("o/f".into())));

        // k=3 Lambda empty d1
        let mut k3 = RawAnnotation {
            descriptor: ANNOTATION.to_owned(),
            visibility: AnnotationVisibility::Runtime,
            elements: vec![
                AnnotationElement { name: "k".to_owned(), value: AnnotationValue::Int(3) },
            ],
        };
        index.rewrite(&mut k3, &mappings[0]).unwrap();

        // Missing inferred desc falls back safely without dropping class metadata on annotation ctors
        let mut table2 = Message::default();
        table2.fields.push((1, str_record(Some(1), None, None, None, None, None)));
        let ctor_missing_type = Message::default();
        let mut body2 = Message::default();
        body2.fields.push((1, Wire::Var(4 << 6))); // ANNOTATION_CLASS
        body2.fields.push((3, Wire::Var(0)));
        body2.fields.push((8, Wire::Bytes(ctor_missing_type.encode())));
        let mut k1_ann = pack_d1_d2(&table2, &body2, &["pkg/FacadeKt"], false);
        assert!(index.rewrite(&mut k1_ann, &mappings[1]).is_some());
    }
}
