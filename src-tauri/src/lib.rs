pub mod db;
pub mod fs;
pub mod media;
mod player;
pub mod search;

use player::poc::{self, PocPlayerManager};
use tauri::Manager;

// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(media::DeleteGuard::new(false))
        .register_uri_scheme_protocol(media::THUMB_SCHEME, |ctx, request| {
            let app_data_dir = ctx.app_handle().path().app_data_dir().ok();
            let thumbs_root = media::thumbs::resolve_default_thumbs_dir(app_data_dir);
            media::thumbs::handle_thumb_protocol_request(&thumbs_root, request)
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
            greet,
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
