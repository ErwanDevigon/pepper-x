use pepperx_platform::gpu::get_gpu_info;

#[test]
fn test_gpu_detection() {
    let info = get_gpu_info();
    println!(
        "GPU detected: {:?} -> {} layers",
        info.vendor, info.recommended_layers
    );
    let _ = info.recommended_layers;
}
