//! NVIDIA GPU execution through the CUDA driver API, plus a CPU reference for the same kernel.
//!
//! The workload is a Metropolis–Hastings sampler for a Normal target, one chain per GPU thread
//! (`kernels/mh_normal.cu`). It is a fixed kernel, not code generated from an arbitrary Augur model.
//! Lowering general Augur IR to PTX is the next step and is not done here.
//!
//! The driver library (`nvcuda.dll` or `libcuda.so.1`) is loaded at run time, so this crate builds
//! and tests run on machines without a GPU. There [`Gpu::open`] returns [`GpuError::Unavailable`].
//! The kernel ships as PTX, which the driver JIT-compiles for the installed device.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::time::Instant;

use libloading::{Library, Symbol};
use thiserror::Error;

use crate::{HardwareTarget, ThroughputReport};

const PTX: &str = include_str!("../kernels/mh_normal.ptx");
const BLOCK_SIZE: u32 = 256;
const CUDA_SUCCESS: c_int = 0;

/// Per-chain sums, sums of squares, accepted counts, and launch time, as read back from the device.
type RawOutputs = (Vec<f32>, Vec<f32>, Vec<u32>, f64);

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = u64;

type CuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type CuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type CuCtxCreate = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type CuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type CuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type CuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type CuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type CuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type CuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type CuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;

/// Why a GPU operation failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GpuError {
    /// No usable driver or device on this machine.
    #[error("CUDA unavailable: {0}")]
    Unavailable(String),
    /// A driver call returned an error code.
    #[error("CUDA call `{call}` failed with code {code}")]
    Driver { call: &'static str, code: i32 },
    /// The requested run has invalid parameters.
    #[error("invalid run: {0}")]
    Invalid(String),
}

/// Parameters of one Metropolis–Hastings run on a Normal(`mu`, `sigma`) target.
#[derive(Debug, Clone, PartialEq)]
pub struct McmcConfig {
    pub mu: f32,
    pub sigma: f32,
    /// Standard deviation of the random-walk proposal.
    pub step: f32,
    pub seed: u64,
    /// Proposals discarded before samples are kept.
    pub warmup: u32,
    /// Proposals kept per chain.
    pub steps: u32,
    pub chains: u32,
}

impl McmcConfig {
    fn validate(&self) -> Result<(), GpuError> {
        if self.chains == 0 || self.steps == 0 {
            return Err(GpuError::Invalid(
                "chains and steps must be positive".into(),
            ));
        }
        if !(self.sigma.is_finite() && self.sigma > 0.0 && self.step.is_finite() && self.step > 0.0)
        {
            return Err(GpuError::Invalid(
                "sigma and step must be positive and finite".into(),
            ));
        }
        if !self.mu.is_finite() {
            return Err(GpuError::Invalid("mu must be finite".into()));
        }
        Ok(())
    }
}

/// Summary of one run. Moments are over all kept samples across all chains.
#[derive(Debug, Clone, PartialEq)]
pub struct MhRun {
    pub sample_mean: f64,
    pub sample_sd: f64,
    /// Accepted proposals divided by proposals kept.
    pub acceptance_rate: f64,
    /// Kept samples across all chains.
    pub samples: u64,
    /// Mean of each chain's kept samples.
    pub chain_means: Vec<f64>,
    /// Time for the sampling work, excluding PTX compilation and host/device allocation.
    pub elapsed_secs: f64,
}

fn check(call: &'static str, code: CUresult) -> Result<(), GpuError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::Driver { call, code })
    }
}

/// Load a driver symbol. The caller keeps the library alive for as long as the copied pointer is used.
unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, GpuError> {
    let sym: Symbol<T> = library
        .get(name)
        .map_err(|e| GpuError::Unavailable(format!("{}: {e}", String::from_utf8_lossy(name))))?;
    Ok(*sym)
}

struct Driver {
    _library: Library,
    mem_alloc: CuMemAlloc,
    mem_free: CuMemFree,
    memcpy_dtoh: CuMemcpyDtoH,
    module_unload: CuModuleUnload,
    module_get_function: CuModuleGetFunction,
    module_load_data: CuModuleLoadData,
    launch: CuLaunchKernel,
    ctx_destroy: CuCtxDestroy,
    ctx_synchronize: CuCtxSynchronize,
}

impl Driver {
    fn load() -> Result<(Self, CuCtxCreate, CuDeviceGet, CuDeviceGetName, CuInit), GpuError> {
        let name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        // SAFETY: each symbol is looked up by its documented driver-API name and has the matching
        // C signature. The library is stored in the returned struct so the pointers stay valid.
        unsafe {
            let library = Library::new(name).map_err(|e| GpuError::Unavailable(e.to_string()))?;
            let driver = Driver {
                mem_alloc: symbol(&library, b"cuMemAlloc_v2\0")?,
                mem_free: symbol(&library, b"cuMemFree_v2\0")?,
                memcpy_dtoh: symbol(&library, b"cuMemcpyDtoH_v2\0")?,
                module_unload: symbol(&library, b"cuModuleUnload\0")?,
                module_get_function: symbol(&library, b"cuModuleGetFunction\0")?,
                module_load_data: symbol(&library, b"cuModuleLoadData\0")?,
                launch: symbol(&library, b"cuLaunchKernel\0")?,
                ctx_destroy: symbol(&library, b"cuCtxDestroy_v2\0")?,
                ctx_synchronize: symbol(&library, b"cuCtxSynchronize\0")?,
                _library: library,
            };
            let ctx_create: CuCtxCreate = symbol(&driver._library, b"cuCtxCreate_v2\0")?;
            let device_get: CuDeviceGet = symbol(&driver._library, b"cuDeviceGet\0")?;
            let device_name: CuDeviceGetName = symbol(&driver._library, b"cuDeviceGetName\0")?;
            let init: CuInit = symbol(&driver._library, b"cuInit\0")?;
            Ok((driver, ctx_create, device_get, device_name, init))
        }
    }
}

/// An open CUDA context with the MH kernel loaded.
pub struct Gpu {
    driver: Driver,
    context: CUcontext,
    module: CUmodule,
    function: CUfunction,
    name: String,
}

impl Gpu {
    /// Open device `ordinal` and load the MH kernel. Fails with [`GpuError::Unavailable`] when there
    /// is no driver or no such device.
    pub fn open(ordinal: i32) -> Result<Self, GpuError> {
        let (driver, ctx_create, device_get, device_name, init) = Driver::load()?;
        // SAFETY: every pointer passed points to valid, correctly sized storage that lives for the call.
        unsafe {
            check_unavailable("cuInit", init(0))?;
            let mut device: CUdevice = 0;
            check_unavailable("cuDeviceGet", device_get(&mut device, ordinal))?;
            let mut buf = [0 as c_char; 256];
            check(
                "cuDeviceGetName",
                device_name(buf.as_mut_ptr(), buf.len() as c_int, device),
            )?;
            let name = std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut context: CUcontext = ptr::null_mut();
            check("cuCtxCreate", ctx_create(&mut context, 0, device))?;

            let ptx = CString::new(PTX).expect("PTX contains no interior NUL");
            let mut module: CUmodule = ptr::null_mut();
            if let Err(e) = check(
                "cuModuleLoadData",
                (driver.module_load_data)(&mut module, ptx.as_ptr().cast()),
            ) {
                let _ = (driver.ctx_destroy)(context);
                return Err(e);
            }
            let mut function: CUfunction = ptr::null_mut();
            let entry = c"mh_normal";
            if let Err(e) = check(
                "cuModuleGetFunction",
                (driver.module_get_function)(&mut function, module, entry.as_ptr()),
            ) {
                let _ = (driver.module_unload)(module);
                let _ = (driver.ctx_destroy)(context);
                return Err(e);
            }
            Ok(Self {
                driver,
                context,
                module,
                function,
                name,
            })
        }
    }

    /// The device's name as the driver reports it.
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// Run the MH kernel on the device.
    pub fn run(&self, cfg: &McmcConfig) -> Result<MhRun, GpuError> {
        cfg.validate()?;
        let n = cfg.chains as usize;
        let float_bytes = n * std::mem::size_of::<f32>();
        let count_bytes = n * std::mem::size_of::<u32>();

        let mut buffers: Vec<CUdeviceptr> = Vec::with_capacity(3);
        let outcome = self.run_with_buffers(cfg, float_bytes, count_bytes, &mut buffers);
        // Free every allocation, even when the run failed part way.
        let mut free_error = None;
        for &ptr in &buffers {
            // SAFETY: `ptr` came from a successful cuMemAlloc and is freed exactly once here.
            let code = unsafe { (self.driver.mem_free)(ptr) };
            if code != CUDA_SUCCESS && free_error.is_none() {
                free_error = Some(GpuError::Driver {
                    call: "cuMemFree",
                    code,
                });
            }
        }
        let (sums, sum_sqs, accepts, elapsed_secs) = outcome?;
        if let Some(e) = free_error {
            return Err(e);
        }
        Ok(aggregate(cfg, &sums, &sum_sqs, &accepts, elapsed_secs))
    }

    fn run_with_buffers(
        &self,
        cfg: &McmcConfig,
        float_bytes: usize,
        count_bytes: usize,
        buffers: &mut Vec<CUdeviceptr>,
    ) -> Result<RawOutputs, GpuError> {
        let mut alloc = |bytes: usize| -> Result<CUdeviceptr, GpuError> {
            let mut ptr: CUdeviceptr = 0;
            // SAFETY: cuMemAlloc writes one device pointer to `ptr`.
            check("cuMemAlloc", unsafe {
                (self.driver.mem_alloc)(&mut ptr, bytes)
            })?;
            buffers.push(ptr);
            Ok(ptr)
        };
        let d_sum = alloc(float_bytes)?;
        let d_sum_sq = alloc(float_bytes)?;
        let d_accepted = alloc(count_bytes)?;

        let mut mu = cfg.mu;
        let mut sigma = cfg.sigma;
        let mut step = cfg.step;
        let mut seed = cfg.seed;
        let mut warmup = cfg.warmup;
        let mut steps = cfg.steps;
        let mut chains = cfg.chains;
        let mut sum = d_sum;
        let mut sum_sq = d_sum_sq;
        let mut accepted = d_accepted;
        let mut args: [*mut c_void; 10] = [
            ptr::addr_of_mut!(mu).cast(),
            ptr::addr_of_mut!(sigma).cast(),
            ptr::addr_of_mut!(step).cast(),
            ptr::addr_of_mut!(seed).cast(),
            ptr::addr_of_mut!(warmup).cast(),
            ptr::addr_of_mut!(steps).cast(),
            ptr::addr_of_mut!(chains).cast(),
            ptr::addr_of_mut!(sum).cast(),
            ptr::addr_of_mut!(sum_sq).cast(),
            ptr::addr_of_mut!(accepted).cast(),
        ];
        let grid = chains.div_ceil(BLOCK_SIZE);

        let started = Instant::now();
        // SAFETY: the argument array matches the kernel signature in mh_normal.cu, and each value
        // lives until the synchronise below.
        check("cuLaunchKernel", unsafe {
            (self.driver.launch)(
                self.function,
                grid,
                1,
                1,
                BLOCK_SIZE,
                1,
                1,
                0,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        // SAFETY: waits for the kernel launched above.
        check("cuCtxSynchronize", unsafe {
            (self.driver.ctx_synchronize)()
        })?;
        let elapsed_secs = started.elapsed().as_secs_f64().max(f64::EPSILON);

        let n = cfg.chains as usize;
        let mut sums = vec![0f32; n];
        let mut sum_sqs = vec![0f32; n];
        let mut accepts = vec![0u32; n];
        // SAFETY: each destination vector holds exactly the number of bytes copied.
        unsafe {
            check(
                "cuMemcpyDtoH",
                (self.driver.memcpy_dtoh)(sums.as_mut_ptr().cast(), d_sum, float_bytes),
            )?;
            check(
                "cuMemcpyDtoH",
                (self.driver.memcpy_dtoh)(sum_sqs.as_mut_ptr().cast(), d_sum_sq, float_bytes),
            )?;
            check(
                "cuMemcpyDtoH",
                (self.driver.memcpy_dtoh)(accepts.as_mut_ptr().cast(), d_accepted, count_bytes),
            )?;
        }
        Ok((sums, sum_sqs, accepts, elapsed_secs))
    }
}

fn check_unavailable(call: &'static str, code: CUresult) -> Result<(), GpuError> {
    check(call, code).map_err(|e| GpuError::Unavailable(e.to_string()))
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the module and context were created in `open` and are released once, here.
        unsafe {
            let _ = (self.driver.module_unload)(self.module);
            let _ = (self.driver.ctx_destroy)(self.context);
        }
    }
}

/// Combine per-chain sums into the run summary. Accumulates in f64.
fn aggregate(
    cfg: &McmcConfig,
    sums: &[f32],
    sum_sqs: &[f32],
    accepts: &[u32],
    elapsed_secs: f64,
) -> MhRun {
    let steps = f64::from(cfg.steps);
    let samples = u64::from(cfg.chains) * u64::from(cfg.steps);
    let total: f64 = sums.iter().map(|&s| f64::from(s)).sum();
    let total_sq: f64 = sum_sqs.iter().map(|&s| f64::from(s)).sum();
    let accepted: u64 = accepts.iter().map(|&a| u64::from(a)).sum();
    let n = samples as f64;
    let mean = total / n;
    MhRun {
        sample_mean: mean,
        sample_sd: (total_sq / n - mean * mean).max(0.0).sqrt(),
        acceptance_rate: accepted as f64 / n,
        samples,
        chain_means: sums.iter().map(|&s| f64::from(s) / steps).collect(),
        elapsed_secs,
    }
}

/// splitmix64, the same generator the kernel uses.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform01(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 1.0) * (1.0 / 9_007_199_254_740_992.0)
}

fn standard_normal(state: &mut u64) -> f64 {
    let u1 = uniform01(state);
    let u2 = uniform01(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// The same Metropolis–Hastings algorithm on the CPU, in f64, split across `threads` threads.
///
/// Its random stream is not the GPU's, so runs are statistically equivalent and not bit-identical.
pub fn cpu_run(cfg: &McmcConfig, threads: usize) -> Result<MhRun, GpuError> {
    cfg.validate()?;
    let n = cfg.chains as usize;
    let mut sums = vec![0f32; n];
    let mut sum_sqs = vec![0f32; n];
    let mut accepts = vec![0u32; n];
    let threads = threads.clamp(1, n);
    let chunk = n.div_ceil(threads);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let parts = sums
            .chunks_mut(chunk)
            .zip(sum_sqs.chunks_mut(chunk))
            .zip(accepts.chunks_mut(chunk))
            .enumerate();
        for (part, ((s, s2), a)) in parts {
            scope.spawn(move || {
                for i in 0..s.len() {
                    let chain = (part * chunk + i) as u64;
                    let (sum, sum_sq, accepted) = run_chain(cfg, chain);
                    s[i] = sum as f32;
                    s2[i] = sum_sq as f32;
                    a[i] = accepted;
                }
            });
        }
    });
    let elapsed_secs = started.elapsed().as_secs_f64().max(f64::EPSILON);
    Ok(aggregate(cfg, &sums, &sum_sqs, &accepts, elapsed_secs))
}

fn run_chain(cfg: &McmcConfig, chain: u64) -> (f64, f64, u32) {
    let mu = f64::from(cfg.mu);
    let sigma = f64::from(cfg.sigma);
    let step = f64::from(cfg.step);
    let mut rng = cfg.seed ^ 0xD1B5_4A32_D192_ED03u64.wrapping_mul(chain + 1);
    let mut x = mu + sigma * standard_normal(&mut rng);
    let inv_var = 0.5 / (sigma * sigma);
    let (mut sum, mut sum_sq, mut accepts) = (0.0, 0.0, 0u32);
    for t in 0..(u64::from(cfg.warmup) + u64::from(cfg.steps)) {
        let proposal = x + step * standard_normal(&mut rng);
        let log_ratio = ((x - mu).powi(2) - (proposal - mu).powi(2)) * inv_var;
        if uniform01(&mut rng).ln() < log_ratio {
            x = proposal;
            if t >= u64::from(cfg.warmup) {
                accepts += 1;
            }
        }
        if t >= u64::from(cfg.warmup) {
            sum += x;
            sum_sq += x * x;
        }
    }
    (sum, sum_sq, accepts)
}

/// Measure the GPU and CPU on the same workload. Returns `(nvidia, cpu)` reports, each marked as
/// measured. Returns [`GpuError::Unavailable`] when there is no GPU.
pub fn benchmark_normal_mh(
    cfg: &McmcConfig,
    device: i32,
    cpu_threads: usize,
) -> Result<(ThroughputReport, ThroughputReport), GpuError> {
    let gpu = Gpu::open(device)?;
    // One untimed launch first, so the first measured run does not include lazy device setup.
    gpu.run(&McmcConfig {
        steps: cfg.steps.min(10),
        ..cfg.clone()
    })?;
    let gpu_run = gpu.run(cfg)?;
    let cpu = cpu_run(cfg, cpu_threads)?;
    let report = |hardware, run: &MhRun| ThroughputReport {
        hardware,
        total_samples: run.samples as usize,
        elapsed_secs: run.elapsed_secs,
        samples_per_sec: run.samples as f64 / run.elapsed_secs,
        measured: true,
    };
    Ok((
        report(HardwareTarget::Nvidia, &gpu_run),
        report(HardwareTarget::Cpu, &cpu),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(chains: u32) -> McmcConfig {
        McmcConfig {
            mu: 0.25,
            sigma: 0.5,
            step: 0.6,
            seed: 7,
            warmup: 500,
            steps: 1500,
            chains,
        }
    }

    #[test]
    fn cpu_chains_recover_the_target_moments() {
        let run = cpu_run(&cfg(2048), 4).unwrap();
        assert!(
            (run.sample_mean - 0.25).abs() < 0.02,
            "mean={}",
            run.sample_mean
        );
        assert!((run.sample_sd - 0.5).abs() < 0.02, "sd={}", run.sample_sd);
        assert!(
            run.acceptance_rate > 0.2 && run.acceptance_rate < 0.99,
            "acc={}",
            run.acceptance_rate
        );
        assert_eq!(run.samples, 2048 * 1500);
        assert_eq!(run.chain_means.len(), 2048);
    }

    #[test]
    fn cpu_run_is_deterministic_for_a_seed() {
        let a = cpu_run(&cfg(64), 1).unwrap();
        let b = cpu_run(&cfg(64), 3).unwrap();
        assert_eq!(a.sample_mean, b.sample_mean);
        assert_eq!(a.acceptance_rate, b.acceptance_rate);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        assert!(matches!(cpu_run(&cfg(0), 1), Err(GpuError::Invalid(_))));
        let bad_sigma = McmcConfig {
            sigma: 0.0,
            ..cfg(4)
        };
        assert!(matches!(cpu_run(&bad_sigma, 1), Err(GpuError::Invalid(_))));
    }

    /// Runs only on a machine with an NVIDIA GPU and driver. Elsewhere it reports the skip and passes.
    #[test]
    fn gpu_chains_recover_the_target_moments() {
        let gpu = match Gpu::open(0) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };
        let run = gpu.run(&cfg(4096)).unwrap();
        assert!(
            (run.sample_mean - 0.25).abs() < 0.02,
            "mean={}",
            run.sample_mean
        );
        assert!((run.sample_sd - 0.5).abs() < 0.02, "sd={}", run.sample_sd);
        assert!(
            run.acceptance_rate > 0.2 && run.acceptance_rate < 0.99,
            "acc={}",
            run.acceptance_rate
        );
    }

    #[test]
    fn gpu_run_is_bitwise_reproducible_for_a_seed() {
        let gpu = match Gpu::open(0) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return;
            }
        };
        let a = gpu.run(&cfg(512)).unwrap();
        let b = gpu.run(&cfg(512)).unwrap();
        assert_eq!(a.sample_mean, b.sample_mean);
        assert_eq!(a.chain_means, b.chain_means);
    }

    #[test]
    fn opening_without_a_driver_reports_unavailable_not_a_panic() {
        // Device 99 does not exist on any machine; the driver either is absent or rejects the ordinal.
        if let Err(e) = Gpu::open(99) {
            assert!(
                matches!(e, GpuError::Unavailable(_) | GpuError::Driver { .. }),
                "{e:?}"
            );
        }
    }
}
