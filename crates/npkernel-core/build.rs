use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/cv.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        if env::var_os("CARGO_FEATURE_CV_HOST_TEST").is_some() {
            let object = out.join("cv.o");
            assert!(
                Command::new("clang++")
                    .args([
                        "-std=c++17",
                        "-O3",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-DNP_HOST_TEST",
                        "-x",
                        "c++",
                        "-c",
                        "src/cv.cu",
                        "-o"
                    ])
                    .arg(&object)
                    .status()
                    .unwrap()
                    .success()
            );
            assert!(
                Command::new("ar")
                    .arg("rcs")
                    .arg(out.join("libnp_cv.a"))
                    .arg(object)
                    .status()
                    .unwrap()
                    .success()
            );
            println!("cargo:rustc-link-search=native={}", out.display());
            println!("cargo:rustc-link-lib=static=np_cv");
        }
        return;
    }
    let root = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let status = Command::new(root.join("bin/nvcc"))
        .args([
            "-O3",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            "--lib",
            "src/cv.cu",
            "-o",
        ])
        .arg(out.join("libnp_cv.a"))
        .status()
        .expect("set CUDA_HOME to the CUDA toolkit directory");
    assert!(status.success(), "CUDA kernel build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=np_cv");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
