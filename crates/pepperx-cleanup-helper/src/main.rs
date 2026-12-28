mod engine;

use pepperx_platform::gpu::get_gpu_info;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const SESSION_CTX: u32 = 2048;
const BATCH_SIZE: u32 = 2048;
const OUTPUT_LIMIT: usize = 1024;
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(15);

// ---------------------------------------------------------------------------
// JSON protocol
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum HelperRequest {
    /// Pre-decode the system prompt into the KV cache while the user is still
    /// recording. The response is immediate (just an ack).
    Prefill {
        system_prompt: String,
        model_path: PathBuf,
        use_gpu: bool,
        gpu_layers: u32,
    },
    /// Run inference. If a prefill was done with a matching system_prompt, the
    /// KV cache is reused and only the user suffix is decoded.
    Generate {
        prompt: String,
        model_path: PathBuf,
        max_tokens: usize,
        temperature: f32,
        use_gpu: bool,
        gpu_layers: u32,
    },
}

#[derive(Debug, Serialize)]
struct HelperResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl HelperResponse {
    fn ok() -> Self {
        Self {
            ok: true,
            text: None,
            error: None,
        }
    }

    fn ok_text(text: String) -> Self {
        Self {
            ok: true,
            text: Some(text),
            error: None,
        }
    }

    fn err(msg: String) -> Self {
        Self {
            ok: false,
            text: None,
            error: Some(msg),
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent daemon state
// ---------------------------------------------------------------------------

struct PrefillState {
    system_tokens: Vec<i32>,
    n_past: i32,
}

/// Field order matters for drop: `warm_ctx` is dropped before `model`.
struct ModelSlot {
    warm_ctx: Option<engine::Context>,
    prefill: Option<PrefillState>,
    model: engine::Model,
    path: PathBuf,
    use_gpu: bool,
    /// Resolved layer count used when loading the model.
    effective_gpu_layers: u32,
}

fn canonical_model_path(model_path: &PathBuf) -> PathBuf {
    std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.clone())
}

fn resolve_gpu_layers(use_gpu: bool, requested_layers: u32) -> u32 {
    let gpu_info = get_gpu_info();
    if use_gpu && gpu_info.available {
        if requested_layers > 0 {
            requested_layers
        } else {
            gpu_info.recommended_layers
        }
    } else {
        0
    }
}

fn load_model(
    model_path: &PathBuf,
    use_gpu: bool,
    requested_layers: u32,
    n_threads: i32,
) -> Option<ModelSlot> {
    let gpu_info = get_gpu_info();
    let layers = resolve_gpu_layers(use_gpu, requested_layers);

    match engine::load(model_path, layers as i32) {
        Ok(model) => {
            eprintln!(
                "[pepperx-cleanup-helper] loaded {} ({} threads, {} GPU layers, GPU available: {})",
                model_path.display(),
                n_threads,
                layers,
                gpu_info.available,
            );
            Some(ModelSlot {
                warm_ctx: None,
                prefill: None,
                model,
                path: canonical_model_path(model_path),
                use_gpu,
                effective_gpu_layers: layers,
            })
        }
        Err(e) => {
            eprintln!("[pepperx-cleanup-helper] failed to load model: {e}");
            None
        }
    }
}

impl ModelSlot {
    fn matches_request(&self, model_path: &PathBuf, use_gpu: bool, requested_layers: u32) -> bool {
        self.mismatch_reason(model_path, use_gpu, requested_layers)
            .is_none()
    }

    fn mismatch_reason(
        &self,
        model_path: &PathBuf,
        use_gpu: bool,
        requested_layers: u32,
    ) -> Option<String> {
        let effective = resolve_gpu_layers(use_gpu, requested_layers);
        let incoming_path = canonical_model_path(model_path);
        if incoming_path != self.path {
            return Some(format!(
                "path changed (cached={}, requested={})",
                self.path.display(),
                incoming_path.display()
            ));
        }
        if self.use_gpu != use_gpu {
            return Some(format!(
                "use_gpu changed (cached={}, requested={use_gpu})",
                self.use_gpu
            ));
        }
        if self.effective_gpu_layers != effective {
            return Some(format!(
                "gpu_layers changed (cached={}, requested={effective}, raw={requested_layers})",
                self.effective_gpu_layers
            ));
        }
        None
    }

    fn log_reuse(&self) {
        eprintln!(
            "[pepperx-cleanup-helper] reusing loaded model (GPU: {} layers)",
            self.effective_gpu_layers,
        );
    }
}

/// Keep the loaded model when path and resolved GPU config are unchanged.
fn ensure_model_slot(
    slot: &mut Option<ModelSlot>,
    model_path: &PathBuf,
    use_gpu: bool,
    gpu_layers: u32,
    n_threads: i32,
) -> bool {
    if let Some(existing) = slot.as_ref() {
        if existing.matches_request(model_path, use_gpu, gpu_layers) {
            existing.log_reuse();
            return true;
        }

        let effective = resolve_gpu_layers(use_gpu, gpu_layers);
        let reason = existing
            .mismatch_reason(model_path, use_gpu, gpu_layers)
            .unwrap_or_else(|| "unknown".into());
        eprintln!(
            "[pepperx-cleanup-helper] reloading model ({reason}; path={}, use_gpu={}, requested_gpu_layers={}, effective_gpu_layers={})",
            canonical_model_path(model_path).display(),
            use_gpu,
            gpu_layers,
            effective,
        );
    } else {
        eprintln!("[pepperx-cleanup-helper] no cached model, loading for the first time");
    }

    drop(slot.take());
    *slot = load_model(model_path, use_gpu, gpu_layers, n_threads);
    slot.is_some()
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

/// Process-wide state: the model slot must outlive every stdin request.
struct DaemonState {
    model_slot: Option<ModelSlot>,
}

fn main() {
    engine::init();

    // P-cores only on Intel hybrid; clamp to [2, 4].
    let n_threads = (num_cpus::get_physical() as i32).clamp(2, 4);

    eprintln!(
        "[pepperx-cleanup-helper] daemon started (pid={})",
        std::process::id()
    );

    let mut daemon = DaemonState { model_slot: None };

    let stdin = io::stdin().lock();
    for line in stdin.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }

        let request: HelperRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                write_response(&HelperResponse::err(format!("invalid request JSON: {e}")));
                continue;
            }
        };

        let (request_model_path, use_gpu, gpu_layers) = match &request {
            HelperRequest::Prefill {
                model_path,
                use_gpu,
                gpu_layers,
                ..
            }
            | HelperRequest::Generate {
                model_path,
                use_gpu,
                gpu_layers,
                ..
            } => (model_path.clone(), *use_gpu, *gpu_layers),
        };

        if !ensure_model_slot(
            &mut daemon.model_slot,
            &request_model_path,
            use_gpu,
            gpu_layers,
            n_threads,
        ) {
            write_response(&HelperResponse::err("model not loaded".into()));
            continue;
        }

        let slot = match daemon.model_slot.as_mut() {
            Some(slot) => slot,
            None => {
                write_response(&HelperResponse::err("model not loaded".into()));
                continue;
            }
        };

        let response = handle_request(
            request,
            &slot.model,
            n_threads,
            &mut slot.prefill,
            &mut slot.warm_ctx,
        );
        write_response(&response);
    }

    eprintln!("[pepperx-cleanup-helper] daemon exiting (stdin closed)");
}

// ---------------------------------------------------------------------------
// Request dispatch
// ---------------------------------------------------------------------------

fn handle_request(
    request: HelperRequest,
    model: &engine::Model,
    n_threads: i32,
    prefill_state: &mut Option<PrefillState>,
    warm_ctx: &mut Option<engine::Context>,
) -> HelperResponse {
    match request {
        HelperRequest::Prefill {
            system_prompt,
            model_path: _,
            use_gpu,
            gpu_layers,
        } => handle_prefill(
            model,
            n_threads,
            use_gpu,
            gpu_layers,
            &system_prompt,
            prefill_state,
            warm_ctx,
        ),

        HelperRequest::Generate {
            prompt,
            model_path: _,
            max_tokens,
            temperature,
            use_gpu,
            gpu_layers,
        } => handle_generate(
            model,
            n_threads,
            use_gpu,
            gpu_layers,
            &prompt,
            max_tokens,
            temperature,
            prefill_state,
            warm_ctx,
        ),
    }
}

fn new_context(
    model: &engine::Model,
    n_threads: i32,
    use_gpu: bool,
    gpu_layers: u32,
) -> Result<engine::Context, HelperResponse> {
    let layers = resolve_gpu_layers(use_gpu, gpu_layers);
    if layers > 0 {
        eprintln!("[pepperx-cleanup-helper] context using {layers} GPU layers");
    } else {
        eprintln!("[pepperx-cleanup-helper] context using CPU only");
    }
    model
        .new_context(SESSION_CTX, BATCH_SIZE, n_threads)
        .map_err(|e| HelperResponse::err(format!("failed to create context: {e}")))
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn handle_prefill(
    model: &engine::Model,
    n_threads: i32,
    use_gpu: bool,
    gpu_layers: u32,
    system_prompt: &str,
    prefill_state: &mut Option<PrefillState>,
    warm_ctx: &mut Option<engine::Context>,
) -> HelperResponse {
    *prefill_state = None;

    let mut ctx = match warm_ctx.take() {
        Some(mut existing) => {
            existing.clear_memory();
            existing
        }
        None => match new_context(model, n_threads, use_gpu, gpu_layers) {
            Ok(c) => c,
            Err(resp) => return resp,
        },
    };

    let tokens = match model.tokenize(system_prompt) {
        Ok(t) => t,
        Err(e) => return HelperResponse::err(format!("prefill tokenization failed: {e}")),
    };

    let t0 = Instant::now();
    if let Err(e) = ctx.decode(&tokens, 0, true) {
        return HelperResponse::err(format!("prefill decode failed: {e}"));
    }

    let n_past = tokens.len() as i32;
    eprintln!(
        "[cleanup-helper] prefilled {} tokens in {}ms",
        tokens.len(),
        t0.elapsed().as_millis()
    );

    *prefill_state = Some(PrefillState {
        system_tokens: tokens,
        n_past,
    });
    *warm_ctx = Some(ctx);

    HelperResponse::ok()
}

// ---------------------------------------------------------------------------
// Generate
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn handle_generate(
    model: &engine::Model,
    n_threads: i32,
    use_gpu: bool,
    gpu_layers: u32,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    prefill_state: &mut Option<PrefillState>,
    warm_ctx: &mut Option<engine::Context>,
) -> HelperResponse {
    let t0 = Instant::now();

    let all_tokens = match model.tokenize(prompt) {
        Ok(t) => t,
        Err(e) => return HelperResponse::err(format!("tokenization failed: {e}")),
    };

    let (mut ctx, n_past) = match (prefill_state.take(), warm_ctx.take()) {
        (Some(ps), Some(wc)) => {
            let prefix_match = all_tokens.len() >= ps.system_tokens.len()
                && all_tokens[..ps.system_tokens.len()] == ps.system_tokens[..];
            if prefix_match {
                (wc, ps.n_past)
            } else {
                drop(wc);
                match new_context(model, n_threads, use_gpu, gpu_layers) {
                    Ok(c) => (c, 0),
                    Err(resp) => return resp,
                }
            }
        }
        (_, Some(mut wc)) => {
            wc.clear_memory();
            (wc, 0)
        }
        (_, None) => match new_context(model, n_threads, use_gpu, gpu_layers) {
            Ok(c) => (c, 0),
            Err(resp) => return resp,
        },
    };

    let suffix_tokens = &all_tokens[n_past as usize..];
    if !suffix_tokens.is_empty() {
        if let Err(e) = ctx.decode(suffix_tokens, n_past, true) {
            return HelperResponse::err(format!("suffix decode failed: {e}"));
        }
    }

    let decode_ms = t0.elapsed().as_millis();

    let mut sampler = engine::Sampler::new(temperature);

    let deadline = Instant::now() + INFERENCE_TIMEOUT;
    let mut generated = String::new();
    let mut n_cur = n_past + suffix_tokens.len() as i32;
    let mut n_generated = 0usize;
    let mut pending: Option<i32> = None;

    #[allow(clippy::explicit_counter_loop)]
    for _ in 0..max_tokens {
        if let Some(token) = pending {
            if ctx.decode(&[token], n_cur, true).is_err() {
                break;
            }
            n_cur += 1;
        }

        let token = sampler.sample(&ctx);

        if model.is_eog(token) {
            break;
        }

        let piece = match model.token_to_piece(token) {
            Ok(p) => p,
            Err(_) => break,
        };
        generated.push_str(&piece);

        if piece.contains("<|im_end|>") || generated.contains("<|im_end|>") {
            break;
        }

        // Stop on a newline in the answer. Ignore think headers and chat
        // control tags so MiniCPM/Qwen do not return only those markers.
        let answer = answer_text(&generated);
        if !answer.is_empty() && (answer.contains('\n') || answer.len() >= OUTPUT_LIMIT) {
            break;
        }
        if Instant::now() > deadline {
            break;
        }

        pending = Some(token);
        n_generated += 1;
    }

    let total_ms = t0.elapsed().as_millis();
    eprintln!(
        "[cleanup-helper] {}tok total, {}tok prefilled, {}tok suffix, {}tok out, decode={}ms total={}ms",
        all_tokens.len(), n_past, suffix_tokens.len(), n_generated, decode_ms, total_ms
    );

    // Save the context back so the next prefill can reuse it (avoiding
    // expensive context creation on the next recording).
    *warm_ctx = Some(ctx);

    HelperResponse::ok_text(answer_text(&generated))
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

fn write_response(response: &HelperResponse) {
    let mut stdout = io::stdout().lock();
    let _ = serde_json::to_writer(&mut stdout, response);
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
}

fn answer_text(text: &str) -> String {
    strip_chat_control_tags(&strip_think_blocks(text))
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty() && !is_thinking_preamble(line) && !is_chat_control_line(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_thinking_preamble(line: &str) -> bool {
    let trimmed = line.trim().trim_matches(':').trim();
    trimmed.eq_ignore_ascii_case("thinking process")
}

fn is_chat_control_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("<|") && trimmed.ends_with("|>")
}

fn strip_chat_control_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(start) = rest.find("<|") {
            out.push_str(&rest[..start]);
            let after = &rest[start..];
            if let Some(end) = after.find("|>") {
                rest = &after[end + 2..];
                continue;
            }
            out.push_str(after);
            break;
        }
        out.push_str(rest);
        break;
    }
    out
}

fn strip_think_blocks(text: &str) -> String {
    let mut result = text.to_string();
    loop {
        let lower = result.to_lowercase();
        let Some(open_start) = lower.find("<think") else {
            break;
        };
        let Some(open_end) = result[open_start..].find('>') else {
            break;
        };
        let open_end = open_start + open_end + 1;
        let Some(close_start) = lower[open_end..].find("</think") else {
            // Unclosed <think> -- strip everything from the tag onward.
            result = result[..open_start].to_string();
            break;
        };
        let close_start = open_end + close_start;
        let Some(close_end) = result[close_start..].find('>') else {
            break;
        };
        let close_end = close_start + close_end + 1;
        result = format!("{}{}", &result[..open_start], &result[close_end..]);
    }
    result.trim().to_string()
}
