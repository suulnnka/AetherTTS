use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr;
use std::slice;

#[repr(C)]
struct AetherTtsEngineRaw {
    _private: [u8; 0],
}

#[repr(C)]
struct AetherTtsStreamRaw {
    _private: [u8; 0],
}

#[repr(C)]
struct AetherTtsConfigRaw {
    model_dir: *const c_char,
    lexicon_dir: *const c_char,
    use_int8: i32,
    num_threads: i32,
    provider: *const c_char,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct StreamStats {
    pub total_phonemes: i64,
    pub committed_phonemes: i64,
    pub uncommitted_phonemes: i64,
    pub total_frames: i64,
    pub total_samples: i64,
    pub speculative_emits: i64,
    pub patches_applied: i64,
    pub patches_clipped_by_commit: i64,
    pub ttfa_ms: f64,
    pub total_ms: f64,
}

type AudioCbRaw = extern "C" fn(*const f32, i32, i32, *mut c_void) -> i32;

extern "C" {
    fn AetherTtsDefaultConfig(config: *mut AetherTtsConfigRaw);
    fn AetherTtsCreateEngine(config: *const AetherTtsConfigRaw) -> *mut AetherTtsEngineRaw;
    fn AetherTtsDestroyEngine(engine: *mut AetherTtsEngineRaw);
    fn AetherTtsGetSampleRate(engine: *const AetherTtsEngineRaw) -> i32;
    fn AetherTtsCreateStream(engine: *const AetherTtsEngineRaw, speed: f32) -> *mut AetherTtsStreamRaw;
    fn AetherTtsDestroyStream(stream: *mut AetherTtsStreamRaw);
    fn AetherTtsStreamPushText(
        stream: *mut AetherTtsStreamRaw,
        utf8_text: *const c_char,
        cb: Option<AudioCbRaw>,
        user_data: *mut c_void,
    ) -> i32;
    fn AetherTtsStreamFinish(
        stream: *mut AetherTtsStreamRaw,
        cb: Option<AudioCbRaw>,
        user_data: *mut c_void,
    ) -> i32;
    fn AetherTtsStreamGetStats(stream: *const AetherTtsStreamRaw, out: *mut StreamStats);
    fn AetherTtsLastError() -> *const c_char;
}

fn last_error() -> String {
    unsafe {
        let p = AetherTtsLastError();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub struct Engine {
    ptr: *mut AetherTtsEngineRaw,
}

unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Engine {
    pub fn new(model_dir: &str, use_int8: bool, num_threads: i32) -> Result<Self, String> {
        let c_dir = CString::new(model_dir).map_err(|e| e.to_string())?;
        let mut cfg = AetherTtsConfigRaw {
            model_dir: ptr::null(),
            lexicon_dir: ptr::null(),
            use_int8: 1,
            num_threads: 2,
            provider: ptr::null(),
        };
        unsafe {
            AetherTtsDefaultConfig(&mut cfg);
            cfg.model_dir = c_dir.as_ptr();
            cfg.use_int8 = if use_int8 { 1 } else { 0 };
            cfg.num_threads = num_threads;
            let ptr = AetherTtsCreateEngine(&cfg);
            if ptr.is_null() {
                return Err(last_error());
            }
            Ok(Self { ptr })
        }
    }

    pub fn sample_rate(&self) -> i32 {
        unsafe { AetherTtsGetSampleRate(self.ptr) }
    }

    pub fn create_stream(&self, speed: f32) -> Result<Stream<'_>, String> {
        unsafe {
            let ptr = AetherTtsCreateStream(self.ptr, speed);
            if ptr.is_null() {
                return Err(last_error());
            }
            Ok(Stream {
                ptr,
                _engine: self,
            })
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { AetherTtsDestroyEngine(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct Stream<'a> {
    ptr: *mut AetherTtsStreamRaw,
    _engine: &'a Engine,
}

extern "C" fn trampoline<F: FnMut(&[f32], bool) -> bool>(
    samples: *const f32,
    n_samples: i32,
    is_final: i32,
    user_data: *mut c_void,
) -> i32 {
    let cb = unsafe { &mut *(user_data as *mut F) };
    let sl = if !samples.is_null() && n_samples > 0 {
        unsafe { slice::from_raw_parts(samples, n_samples as usize) }
    } else {
        &[]
    };
    if cb(sl, is_final != 0) { 1 } else { 0 }
}

impl<'a> Stream<'a> {
    pub fn push_text<F: FnMut(&[f32], bool) -> bool>(
        &mut self,
        text: &str,
        mut cb: F,
    ) -> Result<(), String> {
        let c_txt = CString::new(text).map_err(|e| e.to_string())?;
        let ud = &mut cb as *mut F as *mut c_void;
        let rc = unsafe {
            AetherTtsStreamPushText(self.ptr, c_txt.as_ptr(), Some(trampoline::<F>), ud)
        };
        if rc != 0 { Err(last_error()) } else { Ok(()) }
    }

    pub fn finish<F: FnMut(&[f32], bool) -> bool>(&mut self, mut cb: F) -> Result<(), String> {
        let ud = &mut cb as *mut F as *mut c_void;
        let rc = unsafe { AetherTtsStreamFinish(self.ptr, Some(trampoline::<F>), ud) };
        if rc != 0 { Err(last_error()) } else { Ok(()) }
    }

    pub fn stats(&self) -> StreamStats {
        let mut s = StreamStats::default();
        unsafe { AetherTtsStreamGetStats(self.ptr, &mut s) };
        s
    }
}

impl<'a> Drop for Stream<'a> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { AetherTtsDestroyStream(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}
