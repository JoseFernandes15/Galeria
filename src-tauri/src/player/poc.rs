//! Prova de conceito: libmpv numa janela backdrop Win32 por baixo da WebView2 transparente.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use serde::Serialize;
use tauri::window::Color;
use tauri::{AppHandle, Emitter, State, WebviewWindow, Window};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_TRANSITIONS_FORCEDISABLED, DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{BLACK_BRUSH, ClientToScreen, GetStockObject, HBRUSH};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetClientRect, IsIconic, IsWindowVisible,
    RegisterClassW, SW_HIDE, SWP_NOACTIVATE, SWP_SHOWWINDOW, SetWindowPos, ShowWindow, WM_ACTIVATE,
    WM_DPICHANGED, WM_NCDESTROY, WM_SHOWWINDOW, WM_SIZE, WM_WINDOWPOSCHANGED, WNDCLASSW,
    WS_DISABLED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
};

use self::PocErrorCode::*;

const STATE_EVENT: &str = "poc://state";
const DLL_NAME: &str = "libmpv-2.dll";
const SUBCLASS_ID: usize = 0x6761_6c65;
const TOP_BAR_DIP: f64 = 36.0;

// ---------------------------------------------------------------------------
// Contratos IPC
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PocErrorCode {
    DllNotFound,
    MpvInitFailed,
    HwndInitFailed,
    FileNotFound,
    LoadFailed,
    MpvCommandFailed,
    WindowError,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PocError {
    pub code: PocErrorCode,
    pub message: String,
}

impl PocError {
    fn new(code: PocErrorCode, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PocPlayerState {
    pub generation_id: u64,
    pub path: Option<String>,
    pub paused: bool,
    pub muted: bool,
    pub time_pos_sec: f64,
    pub duration_sec: f64,
    pub is_fullscreen: bool,
    pub top_inset_px: i32,
    pub dpi: u32,
    pub hwnd_width: i32,
    pub hwnd_height: i32,
    pub hwdec_current: Option<String>,
    pub last_error: Option<String>,
}

// ---------------------------------------------------------------------------
// FFI libmpv (client.h, API 2.x)
// ---------------------------------------------------------------------------

type MpvHandle = *mut c_void;

const FMT_STRING: c_int = 1;
const FMT_FLAG: c_int = 3;
const FMT_INT64: c_int = 4;
const FMT_DOUBLE: c_int = 5;
const FMT_NODE_MAP: c_int = 8;

const EV_SHUTDOWN: c_int = 1;
const EV_COMMAND_REPLY: c_int = 5;
const EV_START_FILE: c_int = 6;
const EV_END_FILE: c_int = 7;
const EV_PROPERTY_CHANGE: c_int = 22;
const END_FILE_REASON_ERROR: c_int = 4;

const OBS_TIME: u64 = 1;
const OBS_DURATION: u64 = 2;
const OBS_PAUSE: u64 = 3;
const OBS_MUTE: u64 = 4;
const OBS_HWDEC: u64 = 5;

const OPTIONS: &[(&CStr, &CStr)] = &[
    (c"vo", c"gpu-next"),
    (c"gpu-api", c"d3d11"),
    (c"hwdec", c"nvdec,nvdec-copy,no"),
    (c"background-color", c"#000000"),
    (c"keep-open", c"yes"),
    (c"osc", c"no"),
    (c"osd-level", c"0"),
    (c"input-default-bindings", c"no"),
    (c"input-vo-keyboard", c"no"),
    (c"input-cursor", c"no"),
    (c"prefetch-playlist", c"yes"),
    (c"demuxer-max-bytes", c"128MiB"),
];

const OBSERVED: &[(u64, &CStr, c_int)] = &[
    (OBS_TIME, c"time-pos", FMT_DOUBLE),
    (OBS_DURATION, c"duration", FMT_DOUBLE),
    (OBS_PAUSE, c"pause", FMT_FLAG),
    (OBS_MUTE, c"mute", FMT_FLAG),
    (OBS_HWDEC, c"hwdec-current", FMT_STRING),
];

#[repr(C)]
struct MpvEvent {
    event_id: c_int,
    error: c_int,
    reply_userdata: u64,
    data: *mut c_void,
}

#[repr(C)]
struct MpvEventProperty {
    _name: *const c_char,
    format: c_int,
    data: *mut c_void,
}

#[repr(C)]
struct MpvEventStartFile {
    playlist_entry_id: i64,
}

/// Prefixo de `mpv_event_end_file`; só lemos os primeiros campos.
#[repr(C)]
struct MpvEventEndFile {
    reason: c_int,
    error: c_int,
    playlist_entry_id: i64,
}

#[repr(C)]
union MpvNodeValue {
    int64: i64,
    list: *mut MpvNodeList,
}

#[repr(C)]
struct MpvNode {
    u: MpvNodeValue,
    format: c_int,
}

#[repr(C)]
struct MpvNodeList {
    num: c_int,
    values: *mut MpvNode,
    keys: *mut *mut c_char,
}

struct MpvApi {
    create: unsafe extern "C" fn() -> MpvHandle,
    initialize: unsafe extern "C" fn(MpvHandle) -> c_int,
    set_option: unsafe extern "C" fn(MpvHandle, *const c_char, c_int, *mut c_void) -> c_int,
    set_option_string: unsafe extern "C" fn(MpvHandle, *const c_char, *const c_char) -> c_int,
    command: unsafe extern "C" fn(MpvHandle, *mut *const c_char) -> c_int,
    command_async: unsafe extern "C" fn(MpvHandle, u64, *mut *const c_char) -> c_int,
    get_property: unsafe extern "C" fn(MpvHandle, *const c_char, c_int, *mut c_void) -> c_int,
    observe_property: unsafe extern "C" fn(MpvHandle, u64, *const c_char, c_int) -> c_int,
    wait_event: unsafe extern "C" fn(MpvHandle, f64) -> *mut MpvEvent,
    wakeup: unsafe extern "C" fn(MpvHandle),
    terminate_destroy: unsafe extern "C" fn(MpvHandle),
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
}

impl MpvApi {
    fn load() -> Result<Self, PocError> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(PathBuf::from)) {
            candidates.push(dir.join(DLL_NAME));
        }
        #[cfg(debug_assertions)]
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bin").join(DLL_NAME));

        let lib = candidates
            .iter()
            .find_map(|p| {
                let wide: Vec<u16> = p.as_os_str().encode_wide().chain(Some(0)).collect();
                let lib = unsafe { LoadLibraryW(wide.as_ptr()) };
                (!lib.is_null()).then_some(lib)
            })
            .ok_or_else(|| {
                let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
                PocError::new(DllNotFound, format!("{DLL_NAME} não encontrada em: {}", tried.join(" | ")))
            })?;

        macro_rules! sym {
            ($name:literal) => {
                match unsafe { GetProcAddress(lib, concat!($name, "\0").as_ptr()) } {
                    // SAFETY: assinaturas declaradas nos campos de `MpvApi` conforme client.h da API libmpv 2.x.
                    #[allow(clippy::missing_transmute_annotations)]
                    Some(f) => unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f) },
                    None => {
                        return Err(PocError::new(DllNotFound, concat!("Símbolo em falta em libmpv-2.dll: ", $name)));
                    }
                }
            };
        }

        Ok(Self {
            create: sym!("mpv_create"),
            initialize: sym!("mpv_initialize"),
            set_option: sym!("mpv_set_option"),
            set_option_string: sym!("mpv_set_option_string"),
            command: sym!("mpv_command"),
            command_async: sym!("mpv_command_async"),
            get_property: sym!("mpv_get_property"),
            observe_property: sym!("mpv_observe_property"),
            wait_event: sym!("mpv_wait_event"),
            wakeup: sym!("mpv_wakeup"),
            terminate_destroy: sym!("mpv_terminate_destroy"),
            error_string: sym!("mpv_error_string"),
        })
    }
}

struct Mpv {
    api: MpvApi,
    handle: MpvHandle,
}

// SAFETY: a API cliente do libmpv é thread-safe; mpv_wait_event só é chamado pela thread de eventos.
unsafe impl Send for Mpv {}
unsafe impl Sync for Mpv {}

impl Drop for Mpv {
    fn drop(&mut self) {
        unsafe { (self.api.terminate_destroy)(self.handle) };
    }
}

impl Mpv {
    fn create(wid: HWND) -> Result<Self, PocError> {
        let api = MpvApi::load()?;
        let handle = unsafe { (api.create)() };
        if handle.is_null() {
            return Err(PocError::new(MpvInitFailed, "mpv_create devolveu NULL."));
        }
        let mpv = Self { api, handle }; // Drop destrói o handle se algo abaixo falhar.

        let mut wid = wid as i64;
        let r = unsafe { (mpv.api.set_option)(handle, c"wid".as_ptr(), FMT_INT64, (&raw mut wid).cast()) };
        mpv.check(r, MpvInitFailed, "wid")?;
        for &(name, value) in OPTIONS {
            let r = unsafe { (mpv.api.set_option_string)(handle, name.as_ptr(), value.as_ptr()) };
            mpv.check(r, MpvInitFailed, &format!("{}={}", name.to_string_lossy(), value.to_string_lossy()))?;
        }
        let r = unsafe { (mpv.api.initialize)(handle) };
        mpv.check(r, MpvInitFailed, "mpv_initialize")?;
        for &(id, name, format) in OBSERVED {
            let r = unsafe { (mpv.api.observe_property)(handle, id, name.as_ptr(), format) };
            mpv.check(r, MpvInitFailed, &name.to_string_lossy())?;
        }
        Ok(mpv)
    }

    fn error_string(&self, code: c_int) -> String {
        unsafe { CStr::from_ptr((self.api.error_string)(code)) }.to_string_lossy().into_owned()
    }

    fn check(&self, r: c_int, code: PocErrorCode, what: &str) -> Result<(), PocError> {
        if r >= 0 {
            return Ok(());
        }
        Err(PocError::new(code, format!("{what}: {}", self.error_string(r))))
    }

    fn command(&self, args: &[&CStr]) -> Result<(), PocError> {
        let mut argv = argv(args);
        let r = unsafe { (self.api.command)(self.handle, argv.as_mut_ptr()) };
        self.check(r, MpvCommandFailed, &args[0].to_string_lossy())
    }

    fn command_async(&self, reply_userdata: u64, args: &[&CStr]) -> Result<(), PocError> {
        let mut argv = argv(args);
        let r = unsafe { (self.api.command_async)(self.handle, reply_userdata, argv.as_mut_ptr()) };
        self.check(r, LoadFailed, &args[0].to_string_lossy())
    }

    fn get_flag(&self, name: &CStr) -> Option<bool> {
        let mut value: c_int = 0;
        let r = unsafe { (self.api.get_property)(self.handle, name.as_ptr(), FMT_FLAG, (&raw mut value).cast()) };
        (r >= 0).then_some(value != 0)
    }
}

fn argv(args: &[&CStr]) -> Vec<*const c_char> {
    args.iter().map(|a| a.as_ptr()).chain(Some(std::ptr::null())).collect()
}

/// Lê `playlist_entry_id` do resultado (mpv_node map) de um `loadfile` assíncrono.
unsafe fn reply_entry_id(data: *mut c_void) -> Option<i64> {
    unsafe {
        let node = (data as *const MpvNode).as_ref()?;
        if node.format != FMT_NODE_MAP {
            return None;
        }
        let list = node.u.list.as_ref()?;
        (0..list.num.max(0) as usize).find_map(|i| {
            let key = CStr::from_ptr(*list.keys.add(i));
            let value = &*list.values.add(i);
            (key == c"playlist_entry_id" && value.format == FMT_INT64).then_some(value.u.int64)
        })
    }
}

fn prop_f64(p: &MpvEventProperty) -> f64 {
    if p.format == FMT_DOUBLE && !p.data.is_null() { unsafe { *(p.data as *const f64) } } else { 0.0 }
}

fn prop_flag(p: &MpvEventProperty) -> bool {
    p.format == FMT_FLAG && !p.data.is_null() && unsafe { *(p.data as *const c_int) } != 0
}

fn prop_string(p: &MpvEventProperty) -> Option<String> {
    if p.format != FMT_STRING || p.data.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(*(p.data as *const *const c_char)) }.to_string_lossy().into_owned();
    (!s.is_empty()).then_some(s)
}

// ---------------------------------------------------------------------------
// Estado partilhado
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Inner {
    view: PocPlayerState,
    /// Entrada de playlist devolvida pelo `loadfile` da geração atual.
    active_entry: Option<i64>,
    /// Entrada indicada pelo último MPV_EVENT_START_FILE.
    playing_entry: Option<i64>,
}

struct Shared {
    app: AppHandle,
    generation: AtomicU64,
    fullscreen: AtomicBool,
    video_visible: AtomicBool,
    quit: AtomicBool,
    top_hwnd: AtomicIsize,
    video_hwnd: AtomicIsize,
    mpv: Mutex<Result<Arc<Mpv>, PocError>>,
    events: Mutex<Option<JoinHandle<()>>>,
    state: Mutex<Inner>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn snapshot(&self) -> PocPlayerState {
        lock(&self.state).view.clone()
    }

    fn emit(&self) {
        let _ = self.app.emit(STATE_EVENT, self.snapshot());
    }

    /// Reposiciona a janela backdrop atrás de `top`. Nunca chamar com `state` bloqueado (WM_SIZE é síncrono).
    fn layout(&self) {
        let top = self.top_hwnd.load(SeqCst) as HWND;
        let video_hwnd = self.video_hwnd.load(SeqCst) as HWND;
        if top.is_null() || video_hwnd.is_null() {
            return;
        }
        let mut rc = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        let hidden_or_iconic = unsafe { IsIconic(top) != 0 || IsWindowVisible(top) == 0 };
        if !hidden_or_iconic {
            unsafe { GetClientRect(top, &mut rc) };
        }
        let (width, height) = ((rc.right - rc.left).max(0), (rc.bottom - rc.top).max(0));
        if hidden_or_iconic || width == 0 || height == 0 {
            unsafe { ShowWindow(video_hwnd, SW_HIDE) };
            return; // minimizada/oculta: mantém a última geometria válida
        }
        let dpi = match unsafe { GetDpiForWindow(top) } {
            0 => 96,
            dpi => dpi,
        };
        let fullscreen = self.fullscreen.load(SeqCst);
        let inset = if fullscreen { 0 } else { ((TOP_BAR_DIP * dpi as f64) / 96.0).round() as i32 };
        let video_height = (height - inset).max(0);
        let mut origin = POINT { x: 0, y: inset };
        if unsafe { ClientToScreen(top, &mut origin) } == 0 {
            return;
        }
        if self.video_visible.load(SeqCst) && video_height > 0 {
            unsafe {
                SetWindowPos(
                    video_hwnd,
                    top,
                    origin.x,
                    origin.y,
                    width,
                    video_height,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
        } else {
            unsafe { ShowWindow(video_hwnd, SW_HIDE) };
        }
        let changed = {
            let view = &mut lock(&self.state).view;
            let changed = view.dpi != dpi
                || view.top_inset_px != inset
                || view.hwnd_width != width
                || view.hwnd_height != video_height
                || view.is_fullscreen != fullscreen;
            if changed {
                view.dpi = dpi;
                view.top_inset_px = inset;
                view.hwnd_width = width;
                view.hwnd_height = video_height;
                view.is_fullscreen = fullscreen;
            }
            changed
        };
        if changed {
            self.emit();
        }
    }
}

// ---------------------------------------------------------------------------
// Win32
// ---------------------------------------------------------------------------

unsafe extern "system" fn video_wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
}

unsafe extern "system" fn subclass_proc(
    hwnd: HWND,
    msg: u32,
    wp: WPARAM,
    lp: LPARAM,
    _id: usize,
    data: usize,
) -> LRESULT {
    let shared = data as *const Shared;
    if msg == WM_NCDESTROY {
        unsafe {
            RemoveWindowSubclass(hwnd, Some(subclass_proc), SUBCLASS_ID);
            let video_hwnd = (&*shared).video_hwnd.swap(0, SeqCst) as HWND;
            if !video_hwnd.is_null() {
                DestroyWindow(video_hwnd);
            }
            drop(Arc::from_raw(shared));
            return DefSubclassProc(hwnd, msg, wp, lp);
        }
    }
    let result = unsafe { DefSubclassProc(hwnd, msg, wp, lp) };
    if matches!(msg, WM_SIZE | WM_DPICHANGED | WM_WINDOWPOSCHANGED | WM_ACTIVATE | WM_SHOWWINDOW) {
        unsafe { &*shared }.layout();
    }
    result
}

fn create_video_hwnd() -> Result<HWND, PocError> {
    let class: Vec<u16> = "GaleriaPocVideoHost\0".encode_utf16().collect();
    unsafe {
        let hinstance = GetModuleHandleW(std::ptr::null());
        let wc = WNDCLASSW {
            lpfnWndProc: Some(video_wnd_proc),
            hInstance: hinstance,
            hbrBackground: GetStockObject(BLACK_BRUSH) as HBRUSH,
            lpszClassName: class.as_ptr(),
            ..std::mem::zeroed()
        };
        if RegisterClassW(&wc) == 0 {
            return Err(PocError::new(HwndInitFailed, "RegisterClassW falhou."));
        }
        // Sem owner (janelas owned ficam acima do owner no Windows); WS_DISABLED + WS_EX_NOACTIVATE mantêm input e foco na WebView2.
        let video_hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            class.as_ptr(),
            std::ptr::null(),
            WS_POPUP | WS_DISABLED,
            0,
            0,
            0,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinstance,
            std::ptr::null(),
        );
        if video_hwnd.is_null() {
            return Err(PocError::new(HwndInitFailed, "CreateWindowExW do HWND de vídeo falhou."));
        }
        let disabled: i32 = 1;
        let _ = DwmSetWindowAttribute(
            video_hwnd,
            DWMWA_TRANSITIONS_FORCEDISABLED as _,
            (&raw const disabled).cast(),
            4,
        );
        Ok(video_hwnd)
    }
}

// ---------------------------------------------------------------------------
// Thread de eventos libmpv
// ---------------------------------------------------------------------------

fn event_loop(shared: Arc<Shared>, mpv: Arc<Mpv>) {
    let mut last_emitted_sec = i64::MIN;
    loop {
        // SAFETY: mpv_wait_event nunca devolve NULL; o evento vale até à próxima chamada.
        let ev = unsafe { &*(mpv.api.wait_event)(mpv.handle, -1.0) };
        if shared.quit.load(SeqCst) || ev.event_id == EV_SHUTDOWN {
            break;
        }
        let changed = {
            let generation = shared.generation.load(SeqCst);
            let st = &mut *lock(&shared.state);
            // Propriedades por ficheiro só contam quando a entrada em reprodução é a da geração atual.
            let current = st.active_entry.is_some() && st.active_entry == st.playing_entry;
            match ev.event_id {
                EV_COMMAND_REPLY if ev.reply_userdata == generation => {
                    if ev.error < 0 {
                        st.view.last_error = Some(format!("Falha ao carregar: {}", mpv.error_string(ev.error)));
                        true
                    } else {
                        st.active_entry = unsafe { reply_entry_id(ev.data) };
                        false
                    }
                }
                EV_START_FILE => {
                    st.playing_entry = Some(unsafe { (*(ev.data as *const MpvEventStartFile)).playlist_entry_id });
                    false
                }
                EV_END_FILE => {
                    let end = unsafe { &*(ev.data as *const MpvEventEndFile) };
                    if end.reason == END_FILE_REASON_ERROR && st.active_entry == Some(end.playlist_entry_id) {
                        st.view.last_error = Some(format!("Falha ao reproduzir: {}", mpv.error_string(end.error)));
                        true
                    } else {
                        false
                    }
                }
                EV_PROPERTY_CHANGE => {
                    let p = unsafe { &*(ev.data as *const MpvEventProperty) };
                    match ev.reply_userdata {
                        OBS_PAUSE => {
                            st.view.paused = prop_flag(p);
                            true
                        }
                        OBS_MUTE => {
                            st.view.muted = prop_flag(p);
                            true
                        }
                        OBS_TIME if current => {
                            st.view.time_pos_sec = prop_f64(p);
                            // Emite no máximo uma vez por segundo de reprodução (UI mostra mm:ss).
                            let sec = st.view.time_pos_sec.floor() as i64;
                            std::mem::replace(&mut last_emitted_sec, sec) != sec
                        }
                        OBS_DURATION if current => {
                            st.view.duration_sec = prop_f64(p);
                            true
                        }
                        OBS_HWDEC if current => {
                            st.view.hwdec_current = prop_string(p);
                            true
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        };
        if changed {
            shared.emit();
        }
    }
}

// ---------------------------------------------------------------------------
// Gestor
// ---------------------------------------------------------------------------

pub struct PocPlayerManager {
    shared: Arc<Shared>,
}

impl PocPlayerManager {
    pub fn new(app: AppHandle) -> Self {
        let not_ready = PocError::new(WindowError, "Leitor não inicializado: janela principal indisponível.");
        Self {
            shared: Arc::new(Shared {
                app,
                generation: AtomicU64::new(0),
                fullscreen: AtomicBool::new(false),
                video_visible: AtomicBool::new(true),
                quit: AtomicBool::new(false),
                top_hwnd: AtomicIsize::new(0),
                video_hwnd: AtomicIsize::new(0),
                mpv: Mutex::new(Err(not_ready)),
                events: Mutex::new(None),
                state: Mutex::new(Inner {
                    view: PocPlayerState { dpi: 96, ..Default::default() },
                    ..Default::default()
                }),
            }),
        }
    }

    /// DWM escuro, WebView2 transparente, HWND backdrop, subclassing e libmpv. Nunca entra em pânico.
    pub fn attach(&self, window: &WebviewWindow) {
        if let Err(e) = self.try_attach(window) {
            lock(&self.shared.state).view.last_error = Some(e.message.clone());
            *lock(&self.shared.mpv) = Err(e);
        }
    }

    fn try_attach(&self, window: &WebviewWindow) -> Result<(), PocError> {
        let s = &self.shared;
        let top = window
            .hwnd()
            .map_err(|e| PocError::new(WindowError, format!("HWND da janela principal: {e}")))?
            .0 as HWND;

        let dark: i32 = 1;
        // Falha não é fatal (Windows antigo): a barra de título fica clara.
        let _ = unsafe { DwmSetWindowAttribute(top, DWMWA_USE_IMMERSIVE_DARK_MODE as _, (&raw const dark).cast(), 4) };

        window
            .set_background_color(Some(Color(0, 0, 0, 0)))
            .map_err(|e| PocError::new(WindowError, format!("Fundo transparente da WebView2: {e}")))?;

        let video_hwnd = create_video_hwnd()?;
        s.top_hwnd.store(top as isize, SeqCst);
        s.video_hwnd.store(video_hwnd as isize, SeqCst);

        let data = Arc::into_raw(s.clone()) as usize;
        if unsafe { SetWindowSubclass(top, Some(subclass_proc), SUBCLASS_ID, data) } == 0 {
            drop(unsafe { Arc::from_raw(data as *const Shared) });
            let hwnd = s.video_hwnd.swap(0, SeqCst) as HWND;
            if !hwnd.is_null() {
                unsafe { DestroyWindow(hwnd) };
            }
            return Err(PocError::new(HwndInitFailed, "SetWindowSubclass falhou."));
        }
        s.layout(); // posiciona e coloca o backdrop imediatamente atrás de `top`

        let mpv = Arc::new(Mpv::create(video_hwnd)?);
        let (shared, events_mpv) = (s.clone(), mpv.clone());
        let events = std::thread::Builder::new()
            .name("poc-mpv-events".into())
            .spawn(move || event_loop(shared, events_mpv))
            .map_err(|e| PocError::new(MpvInitFailed, format!("Thread de eventos libmpv: {e}")))?;
        *lock(&s.events) = Some(events);
        *lock(&s.mpv) = Ok(mpv);
        Ok(())
    }

    /// Encerra libmpv fora da thread de UI e só depois destrói a janela.
    /// Devolve `false` se não havia instância (o fecho segue normalmente).
    pub fn shutdown_then_destroy(&self, window: Window) -> bool {
        let s = &self.shared;
        let previous = std::mem::replace(&mut *lock(&s.mpv), Err(PocError::new(MpvInitFailed, "Leitor encerrado.")));
        let Ok(mpv) = previous else { return false };
        s.quit.store(true, SeqCst);
        unsafe { (mpv.api.wakeup)(mpv.handle) };
        let shared = s.clone();
        // O VO do mpv ainda envia mensagens ao HWND de vídeo: bloquear a thread de UI aqui arrisca deadlock.
        std::thread::Builder::new()
            .name("poc-mpv-shutdown".into())
            .spawn(move || {
                if let Some(events) = lock(&shared.events).take() {
                    let _ = events.join();
                }
                // Aguarda comandos concorrentes largarem o Arc<Mpv> antes de destruir o HWND de vídeo.
                let mut mpv = mpv;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                loop {
                    match Arc::try_unwrap(mpv) {
                        Ok(inner) => {
                            drop(inner); // mpv_terminate_destroy antes de destruir o HWND
                            break;
                        }
                        Err(arc) => {
                            if std::time::Instant::now() >= deadline {
                                drop(arc);
                                break;
                            }
                            mpv = arc;
                            std::thread::sleep(std::time::Duration::from_millis(10));
                        }
                    }
                }
                let _ = window.destroy();
            })
            .is_ok()
    }

    fn mpv(&self) -> Result<Arc<Mpv>, PocError> {
        lock(&self.shared.mpv).clone()
    }

    fn load(&self, path: String) -> Result<PocPlayerState, PocError> {
        let path = path.trim();
        if path.is_empty() {
            return Err(PocError::new(FileNotFound, "Caminho vazio."));
        }
        let mpv = self.mpv()?;
        let meta = std::fs::metadata(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => PocError::new(FileNotFound, format!("Ficheiro não encontrado: {path}")),
            _ => PocError::new(LoadFailed, format!("Sem acesso a {path}: {e}")),
        })?;
        if !meta.is_file() {
            return Err(PocError::new(FileNotFound, format!("Não é um ficheiro: {path}")));
        }
        // Só leitura: confirma permissão sem tocar no ficheiro original.
        std::fs::File::open(path)
            .map_err(|e| PocError::new(LoadFailed, format!("Sem permissão de leitura em {path}: {e}")))?;
        let c_path = CString::new(path).map_err(|_| PocError::new(LoadFailed, "Caminho contém NUL."))?;

        let generation = self.shared.generation.fetch_add(1, SeqCst) + 1;
        {
            let st = &mut *lock(&self.shared.state);
            st.active_entry = None;
            st.view.generation_id = generation;
            st.view.path = Some(path.to_owned());
            st.view.time_pos_sec = 0.0;
            st.view.duration_sec = 0.0;
            st.view.hwdec_current = None;
            st.view.last_error = None;
        }
        // reply_userdata = generation: respostas de gerações anteriores são descartadas na thread de eventos.
        if let Err(e) = mpv.command_async(generation, &[c"loadfile", &c_path, c"replace"]) {
            lock(&self.shared.state).view.last_error = Some(e.message.clone());
            return Err(e);
        }
        Ok(self.shared.snapshot())
    }

    fn cycle(&self, prop: &CStr, apply: fn(&mut PocPlayerState, bool)) -> Result<PocPlayerState, PocError> {
        let mpv = self.mpv()?;
        mpv.command(&[c"cycle", prop])?;
        if let Some(on) = mpv.get_flag(prop) {
            apply(&mut lock(&self.shared.state).view, on);
        }
        Ok(self.shared.snapshot())
    }
}

// ---------------------------------------------------------------------------
// Comandos Tauri
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn poc_load_video(path: String, state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    state.load(path)
}

#[tauri::command]
pub fn poc_toggle_pause(state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    state.cycle(c"pause", |v, on| v.paused = on)
}

#[tauri::command]
pub fn poc_seek(offset_sec: f64, state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    if !offset_sec.is_finite() {
        return Err(PocError::new(MpvCommandFailed, "Deslocamento de seek inválido."));
    }
    let mpv = state.mpv()?;
    let offset = CString::new(format!("{offset_sec}")).map_err(|_| PocError::new(MpvCommandFailed, "Deslocamento inválido."))?;
    mpv.command(&[c"seek", &offset, c"relative"])?;
    Ok(state.shared.snapshot())
}

#[tauri::command]
pub fn poc_toggle_mute(state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    state.cycle(c"mute", |v, on| v.muted = on)
}

#[tauri::command]
pub fn poc_set_fullscreen(
    window: WebviewWindow,
    fullscreen: bool,
    state: State<'_, PocPlayerManager>,
) -> Result<PocPlayerState, PocError> {
    let s = &state.shared;
    // A flag muda antes do WM_SIZE provocado pela transição, para o inset sair já correto.
    let previous = s.fullscreen.swap(fullscreen, SeqCst);
    if let Err(e) = window.set_fullscreen(fullscreen) {
        s.fullscreen.store(previous, SeqCst);
        return Err(PocError::new(WindowError, format!("Ecrã inteiro: {e}")));
    }
    lock(&s.state).view.is_fullscreen = fullscreen;
    s.layout();
    Ok(s.snapshot())
}

#[tauri::command]
pub fn poc_set_video_visible(visible: bool, state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    let s = &state.shared;
    let video_hwnd = s.video_hwnd.load(SeqCst) as HWND;
    if video_hwnd.is_null() {
        return Err(PocError::new(HwndInitFailed, "HWND de vídeo inexistente."));
    }
    s.video_visible.store(visible, SeqCst);
    if visible {
        s.layout();
    } else {
        unsafe { ShowWindow(video_hwnd, SW_HIDE) };
    }
    Ok(s.snapshot())
}

#[tauri::command]
pub fn poc_get_state(state: State<'_, PocPlayerManager>) -> Result<PocPlayerState, PocError> {
    Ok(state.shared.snapshot())
}
