//! Thin wrapper around the local llama.cpp shared library (MiniCPM5-capable build).
//! Without the `system-llama` feature the same API stays, and loading fails.

#[cfg(feature = "system-llama")]
use std::ffi::CString;
#[cfg(feature = "system-llama")]
use std::os::raw::{c_char, c_int};

#[cfg(feature = "system-llama")]
mod ffi {
    use std::os::raw::c_char;

    #[repr(C)]
    pub struct Model {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct Context {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct Vocab {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct Sampler {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn pepperx_backend_init();
        pub fn pepperx_copy_last_log(buf: *mut c_char, cap: i32) -> i32;
        pub fn pepperx_load(path: *const c_char, n_gpu_layers: i32) -> *mut Model;
        pub fn llama_model_free(model: *mut Model);
        pub fn llama_model_get_vocab(model: *const Model) -> *const Vocab;
        pub fn pepperx_context(
            model: *mut Model,
            n_ctx: u32,
            n_batch: u32,
            n_threads: i32,
            op_offload: bool,
        ) -> *mut Context;
        pub fn llama_free(ctx: *mut Context);
        pub fn pepperx_memory_clear(ctx: *mut Context);
        pub fn pepperx_tokenize(
            vocab: *const Vocab,
            text: *const c_char,
            tokens: *mut i32,
            cap: i32,
        ) -> i32;
        pub fn pepperx_decode(
            ctx: *mut Context,
            tokens: *const i32,
            n: i32,
            start: i32,
            logits_last_only: bool,
        ) -> i32;
        pub fn pepperx_sampler(temperature: f32) -> *mut Sampler;
        pub fn pepperx_sample(sampler: *mut Sampler, ctx: *mut Context) -> i32;
        pub fn llama_sampler_free(sampler: *mut Sampler);
        pub fn pepperx_piece(vocab: *const Vocab, token: i32, buf: *mut c_char, cap: i32) -> i32;
        pub fn llama_vocab_is_eog(vocab: *const Vocab, token: i32) -> bool;
    }
}

pub struct Model {
    #[cfg(feature = "system-llama")]
    ptr: *mut ffi::Model,
    #[cfg(feature = "system-llama")]
    vocab: *const ffi::Vocab,
}

// The daemon is single-threaded. The pointers stay inside this process.
#[cfg(feature = "system-llama")]
unsafe impl Send for Model {}

pub struct Context {
    #[cfg(feature = "system-llama")]
    ptr: *mut ffi::Context,
}

#[cfg(feature = "system-llama")]
unsafe impl Send for Context {}

pub struct Sampler {
    #[cfg(feature = "system-llama")]
    ptr: *mut ffi::Sampler,
}

pub fn init() {
    #[cfg(feature = "system-llama")]
    unsafe {
        ffi::pepperx_backend_init();
    }
}

#[cfg(feature = "system-llama")]
fn llama_log_detail() -> String {
    let mut buf = vec![0u8; 4096];
    let n =
        unsafe { ffi::pepperx_copy_last_log(buf.as_mut_ptr().cast::<c_char>(), buf.len() as i32) };
    if n <= 0 {
        return String::new();
    }
    let n = (n as usize).min(buf.len());
    String::from_utf8_lossy(&buf[..n]).trim().to_string()
}

#[cfg(feature = "system-llama")]
fn with_llama_log(message: &str) -> String {
    let detail = llama_log_detail();
    if detail.is_empty() {
        message.to_string()
    } else {
        format!("{message}: {detail}")
    }
}

pub fn load(path: &std::path::Path, n_gpu_layers: i32) -> Result<Model, String> {
    #[cfg(not(feature = "system-llama"))]
    {
        let _ = (path, n_gpu_layers);
        Err("llama.cpp is not linked into this build".into())
    }
    #[cfg(feature = "system-llama")]
    {
        let text = path
            .to_str()
            .ok_or_else(|| format!("model path is not utf-8: {}", path.display()))?;
        let c_path = CString::new(text).map_err(|_| "model path contains a nul".to_string())?;
        let ptr = unsafe { ffi::pepperx_load(c_path.as_ptr(), n_gpu_layers) };
        if ptr.is_null() {
            return Err(with_llama_log("null result from llama cpp"));
        }
        let vocab = unsafe { ffi::llama_model_get_vocab(ptr) };
        if vocab.is_null() {
            unsafe { ffi::llama_model_free(ptr) };
            return Err("model has no vocabulary".into());
        }
        Ok(Model { ptr, vocab })
    }
}

impl Model {
    pub fn new_context(
        &self,
        n_ctx: u32,
        n_batch: u32,
        n_threads: i32,
        op_offload: bool,
    ) -> Result<Context, String> {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, n_ctx, n_batch, n_threads, op_offload);
            Err("llama.cpp is not linked into this build".into())
        }
        #[cfg(feature = "system-llama")]
        {
            let ptr =
                unsafe { ffi::pepperx_context(self.ptr, n_ctx, n_batch, n_threads, op_offload) };
            if ptr.is_null() {
                Err(with_llama_log("failed to create context"))
            } else {
                Ok(Context { ptr })
            }
        }
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, text);
            Err("llama.cpp is not linked into this build".into())
        }
        #[cfg(feature = "system-llama")]
        {
            let c_text = CString::new(text).map_err(|_| "prompt contains a nul".to_string())?;
            let mut cap = (text.len() + 8).max(16) as i32;
            loop {
                let mut tokens = vec![0i32; cap as usize];
                let n = unsafe {
                    ffi::pepperx_tokenize(self.vocab, c_text.as_ptr(), tokens.as_mut_ptr(), cap)
                };
                if n >= 0 {
                    tokens.truncate(n as usize);
                    return Ok(tokens);
                }
                if n == c_int::MIN {
                    return Err("tokenization overflow".into());
                }
                cap = n.saturating_neg().saturating_add(8);
                if cap > 1_000_000 {
                    return Err("tokenization failed".into());
                }
            }
        }
    }

    pub fn is_eog(&self, token: i32) -> bool {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, token);
            true
        }
        #[cfg(feature = "system-llama")]
        unsafe {
            ffi::llama_vocab_is_eog(self.vocab, token)
        }
    }

    /// Raw token bytes. A multi-byte character may be split across tokens, so
    /// callers must join the bytes and decode UTF-8 once.
    pub fn token_to_bytes(&self, token: i32) -> Result<Vec<u8>, ()> {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, token);
            Err(())
        }
        #[cfg(feature = "system-llama")]
        unsafe {
            let mut buf = vec![0u8; 128];
            loop {
                let n = ffi::pepperx_piece(
                    self.vocab,
                    token,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len() as i32,
                );
                if n >= 0 {
                    buf.truncate(n as usize);
                    return Ok(buf);
                }
                let needed = n.saturating_neg() as usize;
                if needed <= buf.len() || needed > 1_000_000 {
                    return Err(());
                }
                buf.resize(needed, 0);
            }
        }
    }
}

/// Longest valid UTF-8 prefix. An incomplete trailing sequence stays undecoded.
pub fn decode_utf8_prefix(bytes: &[u8]) -> &str {
    match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(err) => std::str::from_utf8(&bytes[..err.valid_up_to()]).unwrap_or(""),
    }
}

/// Decode a finished token stream once. Split characters stay intact.
pub fn decode_utf8_bytes(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => String::from_utf8_lossy(bytes).into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_utf8_bytes, decode_utf8_prefix};

    #[test]
    fn split_c_cedilla_survives_joined_decode() {
        // "Ça" is C3 87 61. A per-token lossy decode of the first byte becomes U+FFFD.
        let first = [0xC3];
        let second = [0x87, b'a'];
        assert_eq!(decode_utf8_prefix(&first), "");
        let mut joined = first.to_vec();
        joined.extend_from_slice(&second);
        assert_eq!(decode_utf8_bytes(&joined), "Ça");
        assert_eq!(decode_utf8_prefix(&joined), "Ça");
    }

    #[test]
    fn split_o_circumflex_survives_joined_decode() {
        // "ô" is C3 B4.
        let mut joined = vec![0xC3];
        assert_eq!(decode_utf8_prefix(&joined), "");
        joined.push(0xB4);
        joined.extend_from_slice("ter".as_bytes());
        assert_eq!(decode_utf8_bytes(&joined), "ôter");
    }
}

#[cfg(feature = "system-llama")]
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::llama_model_free(self.ptr) };
    }
}

impl Context {
    pub fn clear_memory(&mut self) {
        #[cfg(feature = "system-llama")]
        unsafe {
            ffi::pepperx_memory_clear(self.ptr);
        }
    }

    pub fn decode(
        &mut self,
        tokens: &[i32],
        start: i32,
        logits_last_only: bool,
    ) -> Result<(), String> {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, tokens, start, logits_last_only);
            Err("llama.cpp is not linked into this build".into())
        }
        #[cfg(feature = "system-llama")]
        {
            if tokens.is_empty() {
                return Ok(());
            }
            let rc = unsafe {
                ffi::pepperx_decode(
                    self.ptr,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    start,
                    logits_last_only,
                )
            };
            if rc != 0 {
                Err(format!("decode failed: {rc}"))
            } else {
                Ok(())
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        #[cfg(feature = "system-llama")]
        unsafe {
            ffi::llama_free(self.ptr);
        }
    }
}

impl Sampler {
    pub fn new(temperature: f32) -> Self {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = temperature;
            Self {}
        }
        #[cfg(feature = "system-llama")]
        unsafe {
            Self {
                ptr: ffi::pepperx_sampler(temperature),
            }
        }
    }

    pub fn sample(&mut self, ctx: &Context) -> i32 {
        #[cfg(not(feature = "system-llama"))]
        {
            let _ = (self, ctx);
            0
        }
        #[cfg(feature = "system-llama")]
        unsafe {
            ffi::pepperx_sample(self.ptr, ctx.ptr)
        }
    }
}

#[cfg(feature = "system-llama")]
impl Drop for Sampler {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::llama_sampler_free(self.ptr) };
        }
    }
}
