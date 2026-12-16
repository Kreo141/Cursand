fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rerun-if-changed=src/camera/v4l2_shim.c");
        cc::Build::new()
            .file("src/camera/v4l2_shim.c")
            .warnings(true)
            .compile("v4l2_shim");
    }
}
