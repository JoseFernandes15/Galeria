pub mod commands;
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
            let app_data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("Galeria"));
            let resource_dir = app.path().resource_dir().ok();
            let app_paths =
                commands::AppPaths::from_app_data_dir(app_data_dir, resource_dir.as_deref());
            let app_state = commands::AppState::init(app_paths)?;
            app.manage(app_state);

            let manager = PocPlayerManager::new(app.handle().clone());
            if let Some(window) = app.get_webview_window("main") {
                manager.attach(&window);
            }
            app.manage(manager);
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if let Some(app_state) = window.try_state::<commands::AppState>() {
                    app_state.shutdown_sync();
                }
                if let Some(manager) = window.try_state::<PocPlayerManager>()
                    && manager.shutdown_then_destroy(window.clone())
                {
                    api.prevent_close();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            poc::poc_load_video,
            poc::poc_toggle_pause,
            poc::poc_seek,
            poc::poc_toggle_mute,
            poc::poc_set_fullscreen,
            poc::poc_set_video_visible,
            poc::poc_get_state,
            commands::sync::start_sync,
            commands::sync::pause_sync,
            commands::sync::resume_sync,
            commands::sync::cancel_sync,
            commands::sync::get_sync_status,
            commands::sync::retry_failed_music,
            commands::sync::check_ai_environment,
            commands::tags::list_tags,
            commands::tags::create_tag,
            commands::tags::rename_tag,
            commands::tags::delete_tag,
            commands::tags::list_media_tags,
            commands::tags::batch_update_media_tags,
            commands::persons::list_persons,
            commands::persons::list_person_faces,
            commands::persons::rename_person,
            commands::persons::set_person_state,
            commands::persons::merge_persons,
            commands::persons::split_person_faces,
            commands::persons::mark_faces_false_positive,
            commands::persons::set_media_manual_persons,
            commands::persons::list_media_persons,
            commands::library::list_library_roots,
            commands::library::add_library_root,
            commands::library::search_media,
            commands::library::get_media_detail,
            commands::library::get_diagnostics,
            commands::library::purge_missing_media,
            commands::library::create_manual_backup,
            commands::library::rebuild_vector_index,
            commands::library::reveal_media_in_explorer,
            commands::library::export_media,
            commands::library::get_delete_blocked,
            commands::library::set_delete_blocked,
            commands::library::preview_delete_media,
            commands::library::delete_media
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
