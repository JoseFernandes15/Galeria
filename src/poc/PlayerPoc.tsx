import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type PocErrorCode =
  | "DLL_NOT_FOUND"
  | "MPV_INIT_FAILED"
  | "HWND_INIT_FAILED"
  | "FILE_NOT_FOUND"
  | "LOAD_FAILED"
  | "MPV_COMMAND_FAILED"
  | "WINDOW_ERROR";

export interface PocError {
  code: PocErrorCode;
  message: string;
}

export interface PocPlayerState {
  generationId: number;
  path: string | null;
  paused: boolean;
  muted: boolean;
  timePosSec: number;
  durationSec: number;
  isFullscreen: boolean;
  topInsetPx: number;
  dpi: number;
  hwndWidth: number;
  hwndHeight: number;
  hwdecCurrent: string | null;
  lastError: string | null;
}

type PocCommand =
  | "poc_load_video"
  | "poc_toggle_pause"
  | "poc_seek"
  | "poc_toggle_mute"
  | "poc_set_fullscreen"
  | "poc_set_video_visible"
  | "poc_get_state";

function formatTime(sec: number): string {
  const t = Number.isFinite(sec) && sec > 0 ? Math.floor(sec) : 0;
  return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
}

function describeError(e: unknown): string {
  if (e && typeof e === "object" && "code" in e && "message" in e) {
    const err = e as PocError;
    return `${err.code}: ${err.message}`;
  }
  return String(e);
}

function isTypingTarget(el: Element | null): boolean {
  return el instanceof HTMLElement && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable);
}

function ControlButton({ label, onPress, children }: { label: string; onPress: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={(e) => {
        // Sem foco no botão: Espaço volta a ser só o atalho global (evita duplo disparo).
        e.currentTarget.blur();
        onPress();
      }}
      className="h-8 min-w-28 rounded px-2 text-left text-xs hover:bg-white/10 focus-visible:outline focus-visible:outline-zinc-400"
    >
      {children}
    </button>
  );
}

export default function PlayerPoc() {
  const [player, setPlayer] = useState<PocPlayerState | null>(null);
  const [pathInput, setPathInput] = useState("");
  const [commandError, setCommandError] = useState<string | null>(null);
  const [videoVisible, setVideoVisible] = useState(true);
  const lastGeneration = useRef(0);
  const playerRef = useRef<PocPlayerState | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const apply = useCallback((next: PocPlayerState) => {
    if (next.generationId < lastGeneration.current) return;
    lastGeneration.current = next.generationId;
    playerRef.current = next;
    setPlayer(next);
  }, []);

  const run = useCallback(
    async (command: PocCommand, args?: Record<string, unknown>): Promise<boolean> => {
      try {
        apply(await invoke<PocPlayerState>(command, args));
        setCommandError(null);
        return true;
      } catch (e) {
        setCommandError(describeError(e));
        return false;
      }
    },
    [apply],
  );

  const toggleFullscreen = useCallback(
    () => run("poc_set_fullscreen", { fullscreen: !(playerRef.current?.isFullscreen ?? false) }),
    [run],
  );

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    listen<PocPlayerState>("poc://state", (e) => apply(e.payload)).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });
    void run("poc_get_state");
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [apply, run]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingTarget(document.activeElement)) return;
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      if (e.repeat && e.code !== "ArrowLeft" && e.code !== "ArrowRight") return;
      switch (e.code) {
        case "Space":
          e.preventDefault();
          void run("poc_toggle_pause");
          break;
        case "ArrowLeft":
          e.preventDefault();
          void run("poc_seek", { offsetSec: e.shiftKey ? -30 : -5 });
          break;
        case "ArrowRight":
          e.preventDefault();
          void run("poc_seek", { offsetSec: e.shiftKey ? 30 : 5 });
          break;
        case "KeyF":
          void toggleFullscreen();
          break;
        case "KeyM":
          void run("poc_toggle_mute");
          break;
        case "Escape":
          if (playerRef.current?.isFullscreen) void run("poc_set_fullscreen", { fullscreen: false });
          break;
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [run, toggleFullscreen]);

  const onSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const path = pathInput.trim();
    if (!path) return;
    if (await run("poc_load_video", { path })) inputRef.current?.blur();
  };

  const fullscreen = player?.isFullscreen ?? false;
  const fileName = player?.path ? (player.path.split(/[\\/]/).pop() ?? player.path) : null;
  const lastError = player?.lastError ?? null;

  return (
    <div className="relative h-full w-full select-none bg-transparent text-zinc-100">
      {!fullscreen && (
        <header className="fixed inset-x-0 top-0 z-10 flex h-[36px] items-center gap-2 border-b border-zinc-800 bg-zinc-950 px-2 text-xs">
          <span className="max-w-48 truncate rounded-t bg-zinc-800 px-3 py-1 text-zinc-300" title={fileName ?? undefined}>
            {fileName ?? "Separador sem vídeo"}
          </span>
          <form onSubmit={onSubmit} className="flex flex-1 items-center gap-2">
            <input
              ref={inputRef}
              type="text"
              value={pathInput}
              onChange={(e) => setPathInput(e.currentTarget.value)}
              placeholder="Caminho absoluto do vídeo (ex.: D:\Videos\clip.mp4)"
              aria-label="Caminho absoluto do vídeo"
              spellCheck={false}
              className="h-6 flex-1 rounded bg-zinc-900 px-2 text-zinc-100 outline-none ring-1 ring-zinc-700 placeholder:text-zinc-500 focus:ring-zinc-500"
            />
            <button
              type="submit"
              disabled={!pathInput.trim()}
              className="h-6 rounded bg-zinc-700 px-3 hover:bg-zinc-600 disabled:opacity-40"
            >
              Carregar
            </button>
          </form>
        </header>
      )}

      <main className={`absolute inset-x-0 bottom-0 bg-transparent ${fullscreen ? "top-0" : "top-[36px]"}`}>
        <div className="absolute right-3 top-1/2 flex -translate-y-1/2 flex-col gap-0.5 rounded-lg bg-black/65 p-1.5 text-zinc-100 backdrop-blur-sm">
          <ControlButton label={player?.paused ? "Reproduzir (Espaço)" : "Pausa (Espaço)"} onPress={() => void run("poc_toggle_pause")}>
            {player?.paused ? "▶ Reproduzir" : "❚❚ Pausa"}
          </ControlButton>
          <ControlButton label="Recuar 5 s (←)" onPress={() => void run("poc_seek", { offsetSec: -5 })}>
            « −5 s
          </ControlButton>
          <ControlButton label="Avançar 5 s (→)" onPress={() => void run("poc_seek", { offsetSec: 5 })}>
            +5 s »
          </ControlButton>
          <ControlButton label={player?.muted ? "Ativar som (M)" : "Mudo (M)"} onPress={() => void run("poc_toggle_mute")}>
            {player?.muted ? "🔇 Com som" : "🔈 Mudo"}
          </ControlButton>
          <ControlButton label="Ecrã inteiro (F)" onPress={() => void toggleFullscreen()}>
            {fullscreen ? "Sair (F)" : "Ecrã inteiro (F)"}
          </ControlButton>
          <ControlButton
            label={videoVisible ? "Ocultar HWND de vídeo" : "Mostrar HWND de vídeo"}
            onPress={async () => {
              if (await run("poc_set_video_visible", { visible: !videoVisible })) setVideoVisible(!videoVisible);
            }}
          >
            {videoVisible ? "Ocultar HWND" : "Mostrar HWND"}
          </ControlButton>
        </div>

        <div className="absolute bottom-3 left-3 max-w-[60%] space-y-0.5 rounded-lg bg-black/65 px-3 py-2 font-mono text-[11px] leading-4 text-zinc-100 backdrop-blur-sm">
          <p className="text-sm">
            {formatTime(player?.timePosSec ?? 0)} / {formatTime(player?.durationSec ?? 0)}
          </p>
          <p className="truncate">ficheiro: {fileName ?? "—"}</p>
          <p>hwdec: {player?.hwdecCurrent ?? "—"}</p>
          <p>
            dpi: {player?.dpi ?? "—"} · hwnd: {player?.hwndWidth ?? 0} x {player?.hwndHeight ?? 0} · inset:{" "}
            {player?.topInsetPx ?? 0}px
          </p>
          <p>geração: {player?.generationId ?? 0}</p>
          {lastError && (
            <p role="alert" className="rounded bg-red-900/80 px-2 py-1 text-red-100">
              {lastError}
            </p>
          )}
          {commandError && commandError !== lastError && (
            <p role="alert" className="rounded bg-red-900/80 px-2 py-1 text-red-100">
              {commandError}
            </p>
          )}
        </div>
      </main>
    </div>
  );
}
