fn main() {
    napi_build::setup();
    // libonnxruntime.so.1 ships next to the addon.
    println!("cargo:rustc-link-arg-cdylib=-Wl,-rpath,$ORIGIN");
}
