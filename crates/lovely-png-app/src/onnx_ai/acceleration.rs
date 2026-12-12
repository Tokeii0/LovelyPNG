//! ONNX Runtime selects one dynamic library per process. Keep the CPU runtime
//! in the UI process and use one reusable, local GPU worker for the selected
//! provider. Changing providers releases the old worker and its video memory.
//! Only preprocessed tensors and classifier scores cross the anonymous pipes.
use super::*;
use std::io::{self, BufRead, BufReader, BufWriter};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceBackend {
    Cpu,
    Cuda,
    DirectMl,
    #[default]
    #[serde(other)]
    Auto,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct InferenceOptions {
    pub backend: InferenceBackend,
    pub custom_ai_logit_index: usize,
    pub tta: bool,
}

struct Package {
    url: &'static str,
    sha256: &'static str,
    files: &'static [(&'static str, u64)],
}

const DML: Package = Package {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
    sha256: "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681",
    files: &[
        ("onnxruntime_providers_shared.dll", 22_040),
        ("onnxruntime.dll", 17_328_152),
    ],
};

const CUDA: Package = Package {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.4/microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg",
    sha256: "e897a13d318483e71e1eef91005634846201ab50bc6a582ae913dc5a6ccc0240",
    files: &[
        ("onnxruntime_providers_shared.dll", 22_040),
        ("onnxruntime_providers_cuda.dll", 275_606_552),
        ("onnxruntime.dll", 14_430_752),
    ],
};

impl InferenceBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
        }
    }

    fn package(self) -> Option<&'static Package> {
        match self {
            Self::Cuda => Some(&CUDA),
            Self::DirectMl => Some(&DML),
            Self::Auto | Self::Cpu => None,
        }
    }

    fn dir(self) -> PathBuf {
        models_dir()
            .join("providers")
            .join("1.24.4")
            .join(self.label())
    }

    pub fn installed(self) -> bool {
        let Some(package) = self.package() else {
            return true;
        };
        let dir = self.dir();
        package.files.iter().all(|(file, size)| {
            dir.join(file)
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() == *size)
        })
    }

    fn candidates(self, preset: AiModelPreset) -> &'static [Self] {
        match self {
            // Dynamic INT8 weights can partition across CPU and GPU, adding
            // transfer costs and changing quantization. Manual choices remain available.
            Self::Auto
                if matches!(
                    preset,
                    AiModelPreset::DeepfakeV2Int8
                        | AiModelPreset::AiDeepfakeReal3Class
                        | AiModelPreset::DistilledInt8
                        | AiModelPreset::SmogyInt8
                ) =>
            {
                &[]
            }
            Self::Cpu => &[],
            Self::Cuda => &[Self::Cuda],
            Self::DirectMl => &[Self::DirectMl],
            Self::Auto => &[Self::Cuda, Self::DirectMl],
        }
    }

    /// The archive includes binaries for other platforms. Only unpack the
    /// version-pinned Windows x64 libraries, after checking the complete digest.
    fn install_archive(self, archive: &Path) -> Result<(), String> {
        let package = self.package().ok_or("No GPU package for this backend")?;
        let mut file = File::open(archive).map_err(|e| e.to_string())?;
        let mut hasher = lovely_png_core::Sha256Hasher::new();
        let mut chunk = vec![0; 128 * 1024];
        loop {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&chunk[..n]);
        }
        let digest = hasher.finalize();
        let hash = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        if hash != package.sha256 {
            return Err(format!(
                "{} runtime package checksum mismatch",
                self.label()
            ));
        }
        for &(name, size) in package.files {
            let bytes =
                extract_entry_from_zip_file(archive, &format!("runtimes/win-x64/native/{name}"))?;
            if bytes.len() as u64 != size || !bytes.starts_with(b"MZ") {
                return Err(format!("Invalid runtime file {name}"));
            }
            write_atomic_bytes(&self.dir().join(name), &bytes)?;
        }
        Ok(())
    }

    #[cfg(windows)]
    pub fn install(self, mut progress: impl FnMut(u64, Option<u64>)) -> Result<(), String> {
        let package = self.package().ok_or("Select a GPU backend first")?;
        if self.installed() {
            return Ok(());
        }
        let dir = self.dir();
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let temp = dir.join(format!("runtime-{}.nupkg.part", std::process::id()));
        let result = stream_url_to_file(package.url, &temp, &mut progress)
            .or_else(|err| {
                // Some proxies return a malformed response to WinHTTP. The
                // alternate transport uses the same pinned HTTPS package.
                download_with_windows_curl(package, &temp, &mut progress)
                    .map_err(|fallback| format!("{err} / {fallback}"))
            })
            .and_then(|_| self.install_archive(&temp));
        let _ = fs::remove_file(temp);
        result
    }

    #[cfg(not(windows))]
    pub fn install(self, _: impl FnMut(u64, Option<u64>)) -> Result<(), String> {
        Err("GPU runtime downloads require Windows x64".into())
    }
}

#[cfg(windows)]
fn download_with_windows_curl(
    package: &Package,
    temp: &Path,
    progress: &mut impl FnMut(u64, Option<u64>),
) -> Result<u64, String> {
    use std::os::windows::process::CommandExt;
    let root = std::env::var_os("SystemRoot").ok_or("Windows system directory unavailable")?;
    let mut child = Command::new(PathBuf::from(root).join("System32/curl.exe"))
        .creation_flags(0x08000000)
        .args([
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "15",
            "--max-time",
            "180",
            "--max-filesize",
            &MAX_DOWNLOAD_BYTES.to_string(),
            "--output",
        ])
        .arg(temp)
        .arg(package.url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Windows curl: {e}"))?;
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        progress(temp.metadata().map_or(0, |m| m.len()), None);
        std::thread::sleep(std::time::Duration::from_millis(150));
    }
    let response = child.wait_with_output().map_err(|e| e.to_string())?;
    if !response.status.success() {
        return Err(String::from_utf8_lossy(&response.stderr).trim().to_owned());
    }
    let size = temp.metadata().map_err(|e| e.to_string())?.len();
    if size > MAX_DOWNLOAD_BYTES {
        return Err("Runtime package too large".into());
    }
    progress(size, Some(size));
    Ok(size)
}

pub(super) fn create_classifier(
    env: &Environment,
    model: &Path,
    backend: InferenceBackend,
) -> Result<Session, String> {
    use ort::ep;
    let mut builder = Session::builder(env)
        .map_err(|e| e.to_string())?
        .with_intra_threads(4)
        .map_err(|e| e.to_string())?;
    let provider = match backend {
        InferenceBackend::Cpu => None,
        InferenceBackend::Auto => return Err("Choose a concrete execution provider".into()),
        InferenceBackend::Cuda => Some(
            ep::CUDA::default()
                .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
                .with_conv_max_workspace(false)
                .with_tf32(false)
                .build(),
        ),
        InferenceBackend::DirectMl => {
            // DirectML requires sequential execution without memory patterns.
            builder = builder
                .with_memory_pattern(false)
                .map_err(|e| e.to_string())?
                .with_parallel_execution(false)
                .map_err(|e| e.to_string())?;
            Some(
                ep::DirectML::default()
                    .with_performance_preference(
                        ep::directml::PerformancePreference::HighPerformance,
                    )
                    .build(),
            )
        }
    };
    if let Some(provider) = provider {
        builder = builder
            .with_execution_providers([provider.error_on_failure()])
            .map_err(|e| e.to_string())?;
    }
    builder.commit_from_file(model).map_err(|e| {
        format!(
            "Failed to load {} with {}: {e}",
            model.display(),
            backend.label()
        )
    })
}

#[derive(Serialize, Deserialize)]
struct Request {
    preset: AiModelPreset,
    model_path: PathBuf,
    custom_ai_logit_index: usize,
    global_count: usize,
    local_count: usize,
}

type Batch = Vec<DecodedViewScore>;
type Scores = (Batch, Batch);

impl Request {
    fn run(
        &self,
        backend: InferenceBackend,
        global: &[Vec<f32>],
        local: &[Vec<f32>],
    ) -> Result<Scores, String> {
        let dll = if backend == InferenceBackend::Cpu {
            runtime_dll_path()
        } else {
            backend.dir().join("onnxruntime.dll")
        };
        let env = get_or_init_ort_env(&dll)?;
        let cache = CLASSIFIER_SESSION_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = cache.lock().map_err(|_| "ONNX session cache unavailable")?;
        let session =
            load_or_reuse_classifier_session(&mut guard, &env, &self.model_path, backend)?;
        let side = preprocess_config(self.preset).input_size as usize;
        let mut run = |views: &[Vec<f32>]| {
            run_classifier_batch(
                session,
                views,
                side,
                self.preset,
                self.custom_ai_logit_index,
            )
        };
        Ok((run(global)?, run(local)?))
    }
}

// The protocol is local and synchronous. Keep bounds independent of header
// contents, and derive tensor shapes from our own preprocessing configuration.
fn serve(
    backend: InferenceBackend,
    mut input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    loop {
        let mut header = String::new();
        if input.by_ref().take(65536).read_line(&mut header)? == 0 {
            return Ok(());
        }
        let request: Request = serde_json::from_str(&header)?;
        if !header.ends_with('\n')
            || !(1..=5).contains(&request.global_count)
            || request.local_count > 32
        {
            return Err(io::Error::other("Invalid ONNX view count"));
        }
        let side = preprocess_config(request.preset).input_size as usize;
        let mut views =
            vec![vec![0.0f32; 3 * side * side]; request.global_count + request.local_count];
        for v in &mut views {
            input.read_exact(bytemuck::cast_slice_mut(v))?;
        }
        let (global, local) = views.split_at(request.global_count);
        let result = request.run(backend, global, local);
        serde_json::to_writer(&mut output, &result)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
}

const WORKER_ARG: &str = "--onnx-gpu-worker";

pub fn run_worker_if_requested() -> bool {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() != Some(std::ffi::OsStr::new(WORKER_ARG)) {
        return false;
    }
    let Some(backend) = args.next().and_then(|arg| {
        [InferenceBackend::Cuda, InferenceBackend::DirectMl]
            .into_iter()
            .find(|b| arg == b.label())
    }) else {
        return true;
    };
    if backend.installed() {
        let _ = serve(backend, io::stdin().lock(), io::stdout().lock());
    }
    true
}

struct Worker {
    backend: InferenceBackend,
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(backend: InferenceBackend) -> io::Result<Self> {
        #[cfg(not(test))]
        let exe = std::env::current_exe()?;
        #[cfg(test)]
        let exe = std::env::var_os("LOVELY_TEST_APP")
            .ok_or_else(|| io::Error::other("set LOVELY_TEST_APP to the application executable"))?;
        let mut cmd = Command::new(exe);
        cmd.arg(WORKER_ARG)
            .arg(backend.label())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
            cmd.current_dir(backend.dir());
            if backend == InferenceBackend::Cuda {
                configure_cuda_search(&mut cmd, &backend.dir())?;
            }
        }
        let mut child = cmd.spawn()?;
        Ok(Self {
            backend,
            input: BufWriter::new(
                child
                    .stdin
                    .take()
                    .ok_or_else(|| io::Error::other("missing worker input"))?,
            ),
            output: BufReader::new(
                child
                    .stdout
                    .take()
                    .ok_or_else(|| io::Error::other("missing worker output"))?,
            ),
            child,
        })
    }

    fn run(
        &mut self,
        request: &Request,
        global: &[Vec<f32>],
        local: &[Vec<f32>],
    ) -> io::Result<Result<Scores, String>> {
        // A stalled driver can block either end of the pipe. Terminate only
        // this worker on timeout so the parent can retry on another backend.
        let Self {
            child,
            input,
            output,
            ..
        } = self;
        std::thread::scope(|scope| {
            let (_done, signal) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                if matches!(
                    signal.recv_timeout(std::time::Duration::from_secs(90)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ) {
                    let _ = child.kill();
                }
            });
            serde_json::to_writer(&mut *input, request)?;
            input.write_all(b"\n")?;
            for v in global.iter().chain(local) {
                input.write_all(bytemuck::cast_slice(v))?;
            }
            input.flush()?;
            let mut reply = String::new();
            output.by_ref().take(65536).read_line(&mut reply)?;
            let result: Result<Scores, String> = serde_json::from_str(&reply)?;
            if let Ok((g, l)) = &result {
                if g.len() != request.global_count || l.len() != request.local_count {
                    return Err(io::Error::other("Inconsistent GPU result length"));
                }
            }
            Ok(result)
        })
    }
}

#[cfg(windows)]
fn configure_cuda_search(cmd: &mut Command, runtime: &Path) -> io::Result<()> {
    // Only modify the child environment. Prefer the user's configured toolkit
    // and cuDNN, then an installed PyTorch distribution with cuDNN 9.
    let mut paths = vec![runtime.to_owned()];
    for key in ["CUDA_PATH", "CUDNN_PATH"] {
        if let Some(root) = std::env::var_os(key) {
            paths.push(PathBuf::from(root).join("bin"))
        }
    }
    paths.extend(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .filter(|p| p.is_absolute()),
    );
    if !paths.iter().any(|p| p.join("cudnn64_9.dll").is_file()) {
        if let Some(root) = std::env::var_os("LOCALAPPDATA") {
            let python = PathBuf::from(root).join("Programs/Python");
            if let Ok(entries) = fs::read_dir(python) {
                let library = entries
                    .flatten()
                    .map(|p| p.path().join("Lib/site-packages/torch/lib"))
                    .find(|p| p.join("cudnn64_9.dll").is_file());
                if let Some(p) = library {
                    paths.push(p)
                }
            }
        }
    }
    cmd.env(
        "PATH",
        std::env::join_paths(paths).map_err(io::Error::other)?,
    );
    Ok(())
}

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

pub(super) fn clear_worker() {
    if let Ok(mut worker) = WORKER.lock() {
        *worker = None;
    }
}

pub(super) fn classify(
    options: InferenceOptions,
    preset: AiModelPreset,
    model_path: &Path,
    global: &[Vec<f32>],
    local: &[Vec<f32>],
) -> Result<(Batch, Batch, String), String> {
    // The worker runs in its own runtime directory. Normalize paths for it
    // and share a cache entry between standalone and ensemble inference.
    let model_path = model_path
        .canonicalize()
        .or_else(|_| std::path::absolute(model_path))
        .map_err(|e| e.to_string())?;
    let req = Request {
        preset,
        model_path,
        custom_ai_logit_index: options.custom_ai_logit_index,
        global_count: global.len(),
        local_count: local.len(),
    };
    let mut errors = Vec::new();
    let mut worker = WORKER.lock().map_err(|_| "GPU worker lock unavailable")?;
    for &backend in options.backend.candidates(preset) {
        if !backend.installed() {
            if backend == options.backend {
                errors.push(format!("{} runtime missing", backend.label()))
            }
            continue;
        }
        if worker.as_ref().is_none_or(|w| w.backend != backend) {
            *worker = None;
            match Worker::start(backend) {
                Ok(w) => *worker = Some(w),
                Err(e) => {
                    errors.push(e.to_string());
                    continue;
                }
            }
        }
        if let Some(w) = worker.as_mut() {
            match w.run(&req, global, local) {
                Ok(Ok((g, l))) => return Ok((g, l, backend.label().to_owned())),
                Ok(Err(e)) => errors.push(e),
                Err(e) => errors.push(e.to_string()),
            }
            *worker = None;
        }
    }
    if options.backend == InferenceBackend::Cpu {
        *worker = None;
    }
    drop(worker);
    let (g, l) = req.run(InferenceBackend::Cpu, global, local)?;
    let engine = if errors.is_empty() {
        "CPU"
    } else {
        eprintln!("GPU inference fell back to CPU: {}", errors.join(", "));
        "GPU → CPU"
    };
    Ok((g, l, engine.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_settings_and_protocol_bounds() {
        use InferenceBackend::*;
        assert_eq!(InferenceBackend::default(), Auto);
        assert_eq!(
            serde_json::from_str::<InferenceBackend>("\"future\"").unwrap(),
            Auto
        );
        assert!(Cpu.candidates(AiModelPreset::Frontier2026Fp16).is_empty());
        assert_eq!(
            Auto.candidates(AiModelPreset::Frontier2026Fp16),
            [Cuda, DirectMl]
        );
        assert_eq!(
            Auto.candidates(AiModelPreset::CommunityForensicsViT),
            [Cuda, DirectMl]
        );
        assert!(Auto.candidates(AiModelPreset::DistilledInt8).is_empty());
        assert_eq!(
            DirectMl.candidates(AiModelPreset::DistilledInt8),
            [DirectMl]
        );
        for b in [Cuda, DirectMl, Cpu, Auto] {
            assert_eq!(
                serde_json::from_str::<InferenceBackend>(&serde_json::to_string(&b).unwrap())
                    .unwrap(),
                b
            );
        }
        let header = Request {
            preset: AiModelPreset::Frontier2026Fp16,
            model_path: "unused".into(),
            custom_ai_logit_index: 0,
            global_count: 1,
            local_count: usize::MAX,
        };
        let mut bytes = serde_json::to_vec(&header).unwrap();
        bytes.push(b'\n');
        assert!(serve(Cuda, &bytes[..], Vec::new()).is_err());
        assert!(serve(Cuda, &b"not a header\n"[..], Vec::new()).is_err());
    }

    #[test]
    fn mismatched_runtime_download_is_rejected_before_installation() {
        let temp = std::env::temp_dir().join(format!(
            "lovely-backend-mismatch-{}.tmp",
            std::process::id()
        ));
        fs::write(&temp, b"bad download").unwrap();
        let result = InferenceBackend::DirectMl.install_archive(&temp);
        fs::remove_file(&temp).unwrap();
        assert!(result.unwrap_err().contains("checksum mismatch"));
    }

    #[test]
    #[ignore = "requires an installed GPU runtime, the release executable and LOVELY_TEST_IMAGES"]
    fn offline_gpu_comparison() {
        use InferenceBackend::*;
        let paths = std::env::var_os("LOVELY_TEST_IMAGES")
            .expect("set LOVELY_TEST_IMAGES to local image paths");
        let presets = cached_runnable_presets(None);
        assert!(!presets.is_empty());
        let providers = [Cpu, Cuda, DirectMl, Auto]
            .into_iter()
            .filter(|b| b.installed())
            .collect::<Vec<_>>();
        assert!(providers.len() > 2);
        assert!(
            std::env::var_os("LOVELY_TEST_APP").is_some(),
            "set LOVELY_TEST_APP to the release executable"
        );
        for path in std::env::split_paths(&paths) {
            let rgba = image::open(&path).unwrap().into_rgba8();
            let pixels =
                RgbaImageBuffer::from_raw(rgba.width(), rgba.height(), rgba.into_raw()).unwrap();
            let mut baseline = Vec::new();
            for &backend in &providers {
                let opts = InferenceOptions {
                    backend,
                    tta: true,
                    ..Default::default()
                };
                let mut single_scores = Vec::new();
                for (i, &preset) in presets.iter().enumerate() {
                    let run = || run_onnx_ai_inference(&pixels, preset, None, opts).unwrap();
                    let first = run();
                    let mut times = [0u64; 3];
                    for t in &mut times {
                        let out = run();
                        assert!(
                            (out.ai_probability - first.ai_probability).abs() < 0.002,
                            "unstable {preset:?} on {backend:?}"
                        );
                        *t = out.inference_ms;
                    }
                    times.sort_unstable();
                    if backend == Cpu {
                        baseline.push(first.ai_probability);
                    }
                    eprintln!(
                        "MODEL {backend:?} {preset:?} first={} warm={} p={:.6} delta={:.6} {}",
                        first.inference_ms,
                        times[1],
                        first.ai_probability,
                        (baseline[i] - first.ai_probability).abs(),
                        first.model_name
                    );
                    single_scores.push(first.ai_probability);
                    if backend != Auto {
                        assert!(
                            first
                                .model_name
                                .starts_with(&format!("[{}]", backend.label())),
                            "Backend mismatch on {preset:?}"
                        );
                    }
                }
                let ensemble = run_balanced_ensemble_inference(
                    &pixels,
                    &presets,
                    None,
                    opts,
                    true,
                    |_, _, _| {},
                )
                .unwrap();
                eprintln!(
                    "GROUP {backend:?} {:?} {}ms",
                    path.file_name().unwrap(),
                    ensemble.total_inference_ms
                );
                for (run, single) in ensemble.model_runs.iter().zip(single_scores) {
                    if backend != Auto {
                        assert!(
                            run.model_name
                                .starts_with(&format!("[{}]", backend.label())),
                            "Backend mismatch on {:?}",
                            run.preset
                        );
                    }
                    assert!(
                        (run.global_ai_prob - single).abs() < 0.002,
                        "inconsistent single and ensemble scores for {backend:?} {:?}",
                        run.preset
                    );
                    eprintln!(
                        "REGION {backend:?} {:?} {}ms {:.6} {}",
                        run.preset, run.inference_ms, run.global_ai_prob, run.model_name
                    );
                }
                assert_eq!(ensemble.model_runs.len(), presets.len());

                // A lost worker must yield a clearly labelled CPU result,
                // without dropping the image or returning partial scores.
                if matches!(backend, Cuda | DirectMl) {
                    {
                        let mut slot = WORKER.lock().unwrap();
                        let worker = slot.as_mut().unwrap();
                        worker.child.kill().unwrap();
                        worker.child.wait().unwrap();
                    }
                    let retry = run_onnx_ai_inference(&pixels, presets[0], None, opts).unwrap();
                    assert!(retry.model_name.starts_with("[GPU → CPU]"));
                    assert!((retry.ai_probability - baseline[0]).abs() < 0.002);
                }
            }
        }
    }
}
