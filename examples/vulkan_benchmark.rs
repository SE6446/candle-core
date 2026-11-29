//! Vulkan backend micro-benchmark: measures native kernel throughput on a
//! Vulkan device (bring-up target: AMD Renoir iGPU / RADV).
//!
//! Requires the `vulkan` feature. Native kernels run only when
//! `JOSHUA_VULKAN_NATIVE=1`; without it the ops fall back to CPU, which this
//! benchmark then measures for comparison. Run on the Vulkan host with:
//!
//!   JOSHUA_VULKAN_NATIVE=1 cargo run --release --features vulkan \
//!       --example vulkan_benchmark -- <m> <k> <n> <iters>
//!
//! Defaults to a 1024x1024x1024 matmul (a size that runs reliably on iGPUs;
//! very large single-dispatches such as 4096^3 can trip a compute-shader
//! watchdog / device-lost), a 1M-element affine, a grouped-size conv1d, and
//! a conv2d, each over 50 iters.

use candle_core::{Device, Tensor};

fn main() -> anyhow::Result<()> {
    let args = std::env::args().collect::<Vec<String>>();
    let m: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
    // `iters` of 0 would make every timing/throughput figure a divide-by-zero,
    // so clamp it to a usable minimum.
    let iters: usize = args
        .get(4)
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.max(1))
        .unwrap_or(50);

    let native = std::env::var("JOSHUA_VULKAN_NATIVE")
        .map(|v| v.trim() == "1")
        .unwrap_or(true);
    let dev = match candle_core::VulkanDevice::new(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping vulkan benchmark: {e}");
            return Ok(());
        }
    };
    let dev = Device::Vulkan(dev);
    println!(
        "device: {:?}{}",
        dev,
        if native {
            " (native kernels ON)"
        } else {
            " (CPU fallback)"
        }
    );

    // ---- Matmul: (m,k) @ (k,n) ----
    let a_v: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.5).collect();
    let b_v: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let a = Tensor::from_vec(a_v, (m, k), &dev)?;
    let b = Tensor::from_vec(b_v, (k, n), &dev)?;
    // Warm up once (first dispatch also builds the pipeline).
    let _ = a.matmul(&b)?;

    let start = std::time::Instant::now();
    for _ in 0..iters {
        let c = a.matmul(&b)?;
        candle_core::Device::synchronize(&dev)?;
        drop(c);
    }
    let el = start.elapsed().as_secs_f64() / iters as f64;
    let mm_flops = 2.0 * m as f64 * n as f64 * k as f64 / el;
    println!(
        "matmul {m}x{k}@{k}x{n}: {:.3} ms/iter, {:.2} GFLOPS",
        el * 1e3,
        mm_flops / 1e9
    );

    // ---- Affine (elementwise read-modify-write) ----
    let x_v: Vec<f32> = (0..1_048_576).map(|i| i as f32 * 0.5).collect();
    let x = Tensor::from_vec(x_v, (1_048_576,), &dev)?;
    let _ = x.affine(1.5, -0.25)?;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let y = x.affine(1.5, -0.25)?;
        candle_core::Device::synchronize(&dev)?;
        drop(y);
    }
    let el = start.elapsed().as_secs_f64() / iters as f64;
    println!(
        "affine 1M: {:.3} ms/iter, {:.2} G elem/s",
        el * 1e3,
        (1_048_576.0 / el) / 1e9
    );

    // ---- Conv1d: (b, c_in, l) * (c_out, c_in, k), padding=1, stride=1 ----
    // Modest spatial size so a single dispatch stays inside iGPU watchdog limits.
    let (b1, c_in1, l_in, c_out1, k1) = (1usize, 32, 1024, 32, 3);
    let inp1_v: Vec<f32> = (0..b1 * c_in1 * l_in)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let w1_v: Vec<f32> = (0..c_out1 * c_in1 * k1)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let inp1 = Tensor::from_vec(inp1_v, (b1, c_in1, l_in), &dev)?;
    let w1 = Tensor::from_vec(w1_v, (c_out1, c_in1, k1), &dev)?;
    let _ = inp1.conv1d(&w1, 1, 1, 1, 1)?;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let y = inp1.conv1d(&w1, 1, 1, 1, 1)?;
        candle_core::Device::synchronize(&dev)?;
        drop(y);
    }
    let el = start.elapsed().as_secs_f64() / iters as f64;
    // padding=1, stride=1, dilation=1, k=3 => l_out == l_in.
    let l_out = l_in;
    let conv1_flops = 2.0 * b1 as f64 * c_out1 as f64 * l_out as f64 * c_in1 as f64 * k1 as f64;
    println!(
        "conv1d {b1}x{c_in1}x{l_in} k={k1} -> {c_out1}: {:.3} ms/iter, {:.2} GFLOPS",
        el * 1e3,
        conv1_flops / el / 1e9
    );

    let (b1, c_in1, l_in, c_out1, k1) = (1usize, 32, 1024, 32, 3);
    let inp1_v: Vec<f32> = (0..b1 * c_in1 * l_in)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let w1_v: Vec<f32> = (0..c_out1 * c_in1 * k1)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let inp1 = Tensor::from_vec(inp1_v, (b1, c_in1, l_in), &dev)?;
    let w1 = Tensor::from_vec(w1_v, (c_out1, c_in1, k1), &dev)?;
    //println!("Checkpoint");
    let _ = inp1.conv_transpose1d(&w1, 1, 1, 1, 1, 1)?;
    //println!("asiehdas");
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let y = inp1.conv_transpose1d(&w1, 1, 1, 1, 1, 1)?;
        candle_core::Device::synchronize(&dev)?;
        drop(y);
    }
    //println!("iasdubsaidu");
    let el = start.elapsed().as_secs_f64() / iters as f64;
    let l_out = l_in;
    let conv1_flops = 2.0 * b1 as f64 * c_out1 as f64 * l_out as f64 * c_in1 as f64 * k1 as f64;
    println!(
        "convtransposed1d {b1}x{c_in1}x{l_in} k={k1} -> {c_out1}: {:.3} ms/iter, {:.2} GFLOPS",
        el * 1e3,
        conv1_flops / el / 1e9
    );

    // ---- Conv2d: (b, c_in, h, w) * (c_out, c_in, kh, kw) ----
    let (b2, c_in2, h, w, c_out2, kh, kw) = (1usize, 16, 64, 64, 16, 3, 3);
    let inp2_v: Vec<f32> = (0..b2 * c_in2 * h * w)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
        .collect();
    let w2_v: Vec<f32> = (0..c_out2 * c_in2 * kh * kw)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let inp2 = Tensor::from_vec(inp2_v, (b2, c_in2, h, w), &dev)?;
    let w2 = Tensor::from_vec(w2_v, (c_out2, c_in2, kh, kw), &dev)?;
    let _ = inp2.conv2d(&w2, 1, 1, 1, 1)?;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let y = inp2.conv2d(&w2, 1, 1, 1, 1)?;
        candle_core::Device::synchronize(&dev)?;
        drop(y);
    }
    let el = start.elapsed().as_secs_f64() / iters as f64;
    let conv2_flops = 2.0
        * b2 as f64
        * c_out2 as f64
        * h as f64
        * w as f64
        * c_in2 as f64
        * kh as f64
        * kw as f64;
    println!(
        "conv2d {b2}x{c_in2}x{h}x{w} k={kh}x{kw} -> {c_out2}: {:.3} ms/iter, {:.2} GFLOPS",
        el * 1e3,
        conv2_flops / el / 1e9
    );

    // ---- ConvTranspose2d: (b, c_in, h, w) * (c_out, c_in, kh, kw) ----
    let (b2, c_in2, h, w, c_out2, kh, kw) = (1usize, 16, 64, 64, 16, 3, 3);
    let inp2_v: Vec<f32> = (0..b2 * c_in2 * h * w)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
        .collect();
    let w2_v: Vec<f32> = (0..c_out2 * c_in2 * kh * kw)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let inp2 = Tensor::from_vec(inp2_v, (b2, c_in2, h, w), &dev)?;
    let w2 = Tensor::from_vec(w2_v, (c_out2, c_in2, kh, kw), &dev)?;
    let _ = inp2.conv_transpose2d(&w2, 1, 1, 1, 1)?;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        let y = inp2.conv_transpose2d(&w2, 1, 1, 1, 1)?;
        candle_core::Device::synchronize(&dev)?;
        drop(y);
    }
    let el = start.elapsed().as_secs_f64() / iters as f64;
    let conv2_flops = 2.0
        * b2 as f64
        * c_out2 as f64
        * h as f64
        * w as f64
        * c_in2 as f64
        * kh as f64
        * kw as f64;
    println!(
        "convtranspose2d {b2}x{c_in2}x{h}x{w} k={kh}x{kw} -> {c_out2}: {:.3} ms/iter, {:.2} GFLOPS",
        el * 1e3,
        conv2_flops / el / 1e9
    );

    Ok(())
}
