//! Parallel JVM archive reader, constant pool parser, classfile skeleton, and bytecode decoder.

pub mod archive;
pub mod bytecode;
pub mod constant_pool;
pub mod skeleton;

pub use archive::{
    ArchiveStats, ClasspathRole, LoadedClassBytes, inspect_classpath, load_classpath_classes,
    should_ignore_class_entry,
};
pub use bytecode::{DecodedCode, ExceptionHandler, JvmInsn, LineNumberEntry, PrimitiveArrayType, decode_code_attribute};
pub use constant_pool::{
    ConstValue, ConstantPool, InvokeDynamicRef, MemberRef, MethodHandleKind, MethodHandleRef,
};
pub use skeleton::{
    AnnotationElement, AnnotationValue, AnnotationVisibility, BootstrapArg, BootstrapMethod,
    ClassSkeleton, EnclosingMethod, FieldSkeleton, InnerClassInfo, InvokeKind, MethodRefs,
    MethodSkeleton, RawAnnotation, parse_class_skeleton, scan_code_refs,
    unwrap_array_internal_name,
};
