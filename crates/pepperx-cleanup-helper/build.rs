use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PEPPERX_LLAMA_DIR");
    println!("cargo:rerun-if-changed=src/llama_shim.c");

    if env::var("CARGO_FEATURE_SYSTEM_LLAMA").is_err() {
        return;
    }

    let root =
        env::var("PEPPERX_LLAMA_DIR").unwrap_or_else(|_| "/home/erwan/llama.cpp".to_string());
    let lib_dir = PathBuf::from(&root).join("build-cuda/bin");
    let include = PathBuf::from(&root).join("include");
    let ggml_include = PathBuf::from(&root).join("ggml/include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let object = out_dir.join("llama_shim.o");
    let source = PathBuf::from("src/llama_shim.c");

    let status = Command::new("cc")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&object)
        .arg(format!("-I{}", include.display()))
        .arg(format!("-I{}", ggml_include.display()))
        .status()
        .expect("cc failed to start");
    if !status.success() {
        panic!("failed to compile llama_shim.c against {root}");
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-arg={}", object.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}
