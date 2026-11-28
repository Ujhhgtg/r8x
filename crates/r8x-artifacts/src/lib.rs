//! Java resource (`base.jar`), `META-INF/services/*` rewriter, `.kotlin_module` synthesizer,
//! ProGuard Retrace `mapping.txt` v2.2 emitter, and auxiliary outputs.

pub mod android_resources;
pub mod mapping;
pub mod outputs;
pub mod resources;
pub(crate) mod sha256;

pub use android_resources::{AndroidResourceRoots, shrink_android_resources};
pub use mapping::{
    format_proguard_mapping, write_proguard_mapping, write_proguard_mapping_and_partition,
    write_proguard_mapping_with_min_api,
};
pub use outputs::{
    write_lines_file, write_mapping_partition_zip, write_r8_metadata,
};
pub use resources::{
    extract_service_providers, write_shrunk_resources_jar, write_shrunk_resources_jar_with_adapt,
};
