use r8x_artifacts::AndroidResourceRoots;
use r8x_ir::{
    AnnotationValue, ConstValue, IrInsn, IrMethod, IrProgram, RawAnnotation, Terminator, ValueId,
    opt::{count_value_defs, insn_def},
};

fn resource_type(owner: &str) -> Option<&str> {
    let owner = owner.trim_start_matches('L').trim_end_matches(';');
    if owner.starts_with("android/R$") || owner.starts_with("android.R$") {
        return None;
    }
    owner.rsplit(['/', '.']).next()?.strip_prefix("R$")
}

fn add_id(roots: &mut AndroidResourceRoots, value: i32) {
    let id = value as u32;
    if id >> 24 != 0 && id & 0x00ff_0000 != 0 {
        roots.ids.insert(id);
    }
}

fn add_name(roots: &mut AndroidResourceRoots, kind: &str, name: &str) {
    if kind == "styleable" {
        roots.names.insert(("attr".to_owned(), "*".to_owned()));
    } else {
        roots.names.insert((kind.to_owned(), name.to_owned()));
    }
}

fn add_static_reference(roots: &mut AndroidResourceRoots, insn: &IrInsn) {
    if let IrInsn::GetStatic { owner, name, descriptor, .. } = insn
        && matches!(descriptor.as_str(), "I" | "[I")
        && let Some(kind) = resource_type(owner)
        && kind != "styleable"
    {
        add_name(roots, kind, name);
    }
}

pub(super) fn symbolic_resource_roots(program: &IrProgram) -> AndroidResourceRoots {
    let mut roots = AndroidResourceRoots::default();
    for class in &program.classes {
        for method in &class.methods {
            for block in &method.blocks {
                for stmt in &block.insns {
                    add_static_reference(&mut roots, &stmt.insn);
                }
            }
        }
    }
    roots
}

fn add_dynamic_string(roots: &mut AndroidResourceRoots, value: &str) {
    if value.is_empty() || value.len() > 80 {
        return;
    }
    let mut has_ident = false;
    for ch in value.bytes() {
        if ch.is_ascii_alphanumeric() || ch == b'_' {
            has_ident = true;
        } else if !matches!(ch, b'.' | b':' | b'/' | b'%' | b'-') {
            return;
        }
    }
    if has_ident {
        roots.dynamic_strings.insert(value.to_owned());
    }
}

fn add_resource_url(roots: &mut AndroidResourceRoots, value: &str) {
    if let Some(suffix) = value.strip_prefix("file:///android_res/") {
        if let Some((kind, file)) = suffix.split_once('/')
            && let Some((name, _)) = file.split_once('.')
            && !name.is_empty()
        {
            add_name(roots, kind.split('-').next().unwrap_or(kind), name);
        } else {
            roots.has_dynamic_lookup = true;
        }
    }
    if let Some(path) = value.strip_prefix("android.resource://")
        && let Some((package, entry)) = path.split_once('/')
        && package != "android"
    {
        if let Ok(id) = entry.parse::<u32>() {
            add_id(roots, id as i32);
        } else if let Some((kind, name)) = entry.split_once('/') {
            add_name(roots, kind, name);
        } else {
            roots.has_dynamic_lookup = true;
        }
    } else if value == "android.resource://" {
        roots.has_dynamic_lookup = true;
    }
}

fn add_lookup(roots: &mut AndroidResourceRoots, name: Option<&str>, kind: Option<&str>, package: Option<&str>) {
    let (package, entry) = match name.and_then(|name| name.split_once(':')) {
        Some((package, entry)) => (Some(package), Some(entry)),
        None => (package, name),
    };
    if package == Some("android") && name.is_some() {
        return;
    }
    let (kind, entry) = match entry.and_then(|entry| entry.split_once('/')) {
        Some((kind, name)) => (Some(kind), Some(name)),
        None => (kind, entry),
    };
    match (kind.filter(|kind| !kind.is_empty()), entry) {
        (_, Some(name)) if name.parse::<u32>().is_ok() => {
            add_id(roots, name.parse::<u32>().unwrap() as i32);
        }
        (Some(kind), name) => add_name(roots, kind, name.unwrap_or("*")),
        (None, Some(name)) => add_name(roots, "*", name),
        (None, None) => roots.has_dynamic_lookup = true,
    }
}

fn add_annotations(roots: &mut AndroidResourceRoots, annotations: &[RawAnnotation]) {
    for annotation in annotations {
        for element in &annotation.elements {
            add_annotation_value(roots, &element.value);
        }
    }
}

fn add_annotation_value(roots: &mut AndroidResourceRoots, value: &AnnotationValue) {
    match value {
        AnnotationValue::Int(id) => add_id(roots, *id),
        AnnotationValue::String(value) => add_resource_url(roots, value),
        AnnotationValue::Array(values) => {
            for value in values {
                add_annotation_value(roots, value);
            }
        }
        AnnotationValue::Annotation(nested) => add_annotations(roots, std::slice::from_ref(nested)),
        _ => {}
    }
}

fn unique_definitions(method: &IrMethod) -> Vec<Option<&IrInsn>> {
    let counts = count_value_defs(method);
    let mut defs = vec![None; counts.len()];
    for stmt in method.blocks.iter().flat_map(|block| &block.insns) {
        if let Some(value) = insn_def(&stmt.insn)
            && counts[value.0 as usize] == 1
        {
            defs[value.0 as usize] = Some(&stmt.insn);
        }
    }
    defs
}

fn string_literal<'a>(mut value: ValueId, definitions: &[Option<&'a IrInsn>]) -> Option<&'a str> {
    for _ in 0..definitions.len() {
        match definitions.get(value.0 as usize).copied().flatten()? {
            IrInsn::ConstString { value, .. } => return Some(value),
            IrInsn::Copy { src, .. } => value = *src,
            _ => return None,
        }
    }
    None
}

pub(super) fn add_code_roots(roots: &mut AndroidResourceRoots, program: &IrProgram) {
    for class in &program.classes {
        let is_r_class = resource_type(&class.name).is_some();
        add_annotations(roots, &class.annotations);
        for field in &class.fields {
            add_annotations(roots, &field.annotations);
            if is_r_class {
                continue;
            }
            match &field.constant_value {
                Some(ConstValue::Int(value)) => add_id(roots, *value),
                Some(ConstValue::String(value)) => {
                    add_resource_url(roots, value);
                    add_dynamic_string(roots, value);
                }
                _ => {}
            }
        }
        for method in &class.methods {
            add_annotations(roots, &method.annotations);
            for annotations in &method.parameter_annotations {
                add_annotations(roots, annotations);
            }
            if let Some(default) = &method.annotation_default {
                add_annotation_value(roots, default);
            }
            if is_r_class && (method.name == "<clinit>" || method.name == "<init>") {
                continue;
            }
            let mut definitions = None;
            for block in &method.blocks {
                if let Terminator::Switch { cases, .. } = &block.terminator {
                    for (key, _) in cases {
                        add_id(roots, *key);
                    }
                }
                for stmt in &block.insns {
                    match &stmt.insn {
                        IrInsn::ConstInt { value, .. } => add_id(roots, *value),
                        IrInsn::ConstLong { value, .. } if (i32::MIN as i64..=u32::MAX as i64).contains(value) => {
                            add_id(roots, *value as i32);
                        }
                        IrInsn::GetStatic { .. } => add_static_reference(roots, &stmt.insn),
                        IrInsn::ConstString { value, .. } => {
                            add_resource_url(roots, value);
                            add_dynamic_string(roots, value);
                            if let Some(kind) = resource_type(value) {
                                add_name(roots, kind, "*");
                            }
                        }
                        IrInsn::ConstClass { descriptor, .. } => {
                            if let Some(kind) = resource_type(descriptor) {
                                add_name(roots, kind, "*");
                            }
                        }
                        IrInsn::Invoke { name, descriptor, args, .. }
                            if name == "getIdentifier"
                                && descriptor == "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)I"
                                && args.len() == 4 =>
                        {
                            let defs = definitions.get_or_insert_with(|| unique_definitions(method));
                            add_lookup(roots, string_literal(args[1], defs), string_literal(args[2], defs),
                                string_literal(args[3], defs));
                        }
                        IrInsn::Invoke { owner, name, args, .. }
                            if owner == "android/webkit/WebView" && name.starts_with("load") && args.len() > 1 =>
                        {
                            let defs = definitions.get_or_insert_with(|| unique_definitions(method));
                            if name != "loadUrl" || string_literal(args[1], defs).is_none() {
                                roots.has_dynamic_lookup = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_lookup_and_nonstandard_package_ids() {
        let mut roots = AndroidResourceRoots::default();
        add_id(&mut roots, 0x6901_002a);
        add_id(&mut roots, 42);
        add_lookup(&mut roots, Some("app:layout/main"), None, Some("android"));
        add_lookup(&mut roots, None, Some("drawable"), None);
        add_lookup(&mut roots, Some("android:string/ok"), None, None);
        add_resource_url(&mut roots, "file:///android_res/raw/intro.html");
        add_resource_url(&mut roots, "android.resource://");
        add_dynamic_string(&mut roots, "ic_%s");
        add_lookup(&mut roots, None, None, None);
        assert_eq!(roots.ids.into_iter().collect::<Vec<_>>(), [0x6901_002a]);
        assert_eq!(roots.names.len(), 3);
        for (kind, name) in [("layout", "main"), ("drawable", "*"), ("raw", "intro")] {
            assert!(roots.names.contains(&(kind.to_owned(), name.to_owned())));
        }
        assert!(!roots.keep_all);
        assert!(roots.has_dynamic_lookup);
        assert!(roots.dynamic_strings.contains("ic_%s"));
    }
}
