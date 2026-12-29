pub mod db;
pub mod fs;
pub mod media;
mod player;
pub mod search;
pub(crate) mod subprocess;
pub mod worker;

use std::path::PathBuf;
use std::sync::OnceLock;

use player::poc::{self, PocPlayerManager};
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let thumbs_dirs: OnceLock<(PathBuf, Option<PathBuf>)> = OnceLock::new();

    tauri::Builder::default()
        .manage(media::DeleteGuard::new(false))
        .register_asynchronous_uri_scheme_protocol(media::THUMB_SCHEME, move |ctx, request, responder| {
            let (thumbs_root, canonical_root) = thumbs_dirs
                .get_or_init(|| {
                    let app_data_dir = ctx.app_handle().path().app_data_dir().ok();
                    let root = media::thumbs::resolve_default_thumbs_dir(app_data_dir);
                    let _ = std::fs::create_dir_all(&root);
                    let canon = std::fs::canonicalize(&root).ok();
                    (root, canon)
                })
                .clone();

            tauri::async_runtime::spawn_blocking(move || {
                let response = media::thumbs::handle_thumb_protocol_request_cached(
                    &thumbs_root,
                    canonical_root.as_deref(),
                    request,
                );
                responder.respond(response);
            });
        })
        .setup(|app| {
            let manager = PocPlayerManager::new(app.handle().clone());
            if let Some(window) = app.get_webview_window("main") {
                manager.attach(&window);
            }
            app.manage(manager);
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event
                && let Some(manager) = window.try_state::<PocPlayerManager>()
                && manager.shutdown_then_destroy(window.clone())
            {
                api.prevent_close();
            }
        })
        .invoke_handler(tauri::generate_handler![
            poc::poc_load_video,
            poc::poc_toggle_pause,
            poc::poc_seek,
            poc::poc_toggle_mute,
            poc::poc_set_fullscreen,
            poc::poc_set_video_visible,
            poc::poc_get_state
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
