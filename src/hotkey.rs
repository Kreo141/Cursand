use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
#[cfg(not(target_os = "linux"))]
use crossterm::terminal;
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

use crate::config::HotkeysConfig;

#[derive(Debug, Default)]
pub struct ControlFlags {
    pub paused: AtomicBool,
    pub should_exit: AtomicBool,
}

impl ControlFlags {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn toggle_paused(&self) -> bool {
        let prev = self.paused.fetch_xor(true, Ordering::SeqCst);
        !prev
    }

    pub fn should_exit(&self) -> bool {
        self.should_exit.load(Ordering::Relaxed)
    }

    pub fn request_exit(&self) {
        self.should_exit.store(true, Ordering::SeqCst);
    }
}

pub struct HotkeyGuard {
    _manager: Option<GlobalHotKeyManager>,
    stop_listeners: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
    _tty_guard: Option<TtyModeGuard>,
}

impl HotkeyGuard {
    pub fn start(cfg: &HotkeysConfig, flags: Arc<ControlFlags>) -> Result<Self> {
        let stop_listeners = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();

        // Register Ctrl+C handler for graceful exit.
        let ctrlc_flags = Arc::clone(&flags);
        if let Err(err) = ctrlc::set_handler(move || {
            ctrlc_flags.request_exit();
        }) {
            tracing::warn!(error = %err, "failed to install Ctrl+C signal handler");
        }

        // Register global background hotkeys (Ctrl+Alt+P / Ctrl+Alt+Q).
        let manager = match setup_global_hotkeys(cfg) {
            Ok((mgr, pause_id, quit_id)) => {
                let hk_flags = Arc::clone(&flags);
                let hk_stop = Arc::clone(&stop_listeners);
                let handle = thread::Builder::new()
                    .name("global-hotkey".to_string())
                    .spawn(move || {
                        let rx = GlobalHotKeyEvent::receiver();
                        while !hk_stop.load(Ordering::Relaxed) {
                            while let Ok(ev) = rx.try_recv() {
                                if ev.state != HotKeyState::Pressed {
                                    continue;
                                }
                                if ev.id == pause_id {
                                    let now_paused = hk_flags.toggle_paused();
                                    tracing::info!(paused = now_paused, "global pause hotkey toggled");
                                } else if ev.id == quit_id {
                                    tracing::info!("global quit hotkey pressed");
                                    hk_flags.request_exit();
                                }
                            }
                            thread::sleep(Duration::from_millis(25));
                        }
                    })
                    .context("failed to spawn global hotkey listener thread")?;
                threads.push(handle);
                Some(mgr)
            }
            Err(err) => {
                tracing::warn!(error = %err, "global hotkeys unavailable; continuing with focused terminal keys");
                None
            }
        };

        // Focused terminal shortcuts (Esc / q to quit, p to pause) when attached to a foreground TTY.
        let mut tty_guard = None;
        if is_foreground_tty() {
            match TtyModeGuard::enable() {
                Err(err) => {
                    tracing::warn!(error = %err, "failed to configure terminal for Esc/q shortcuts");
                }
                Ok(guard) => {
                    tty_guard = Some(guard);
                    let tty_flags = Arc::clone(&flags);
                    let tty_stop = Arc::clone(&stop_listeners);
                    let handle = thread::Builder::new()
                        .name("tty-hotkey".to_string())
                        .spawn(move || {
                            while !tty_stop.load(Ordering::Relaxed) && !tty_flags.should_exit() {
                                match event::poll(Duration::from_millis(50)) {
                                    Ok(true) => {
                                        if let Ok(Event::Key(key)) = event::read() {
                                            match key.code {
                                                KeyCode::Esc
                                                | KeyCode::Char('q')
                                                | KeyCode::Char('Q') => {
                                                    tty_flags.request_exit();
                                                    break;
                                                }
                                                KeyCode::Char('c')
                                                    if key.modifiers.contains(KeyModifiers::CONTROL) =>
                                                {
                                                    tty_flags.request_exit();
                                                    break;
                                                }
                                                KeyCode::Char('p') | KeyCode::Char('P') => {
                                                    let now_paused = tty_flags.toggle_paused();
                                                    tracing::info!(
                                                        paused = now_paused,
                                                        "terminal pause key toggled"
                                                    );
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    Ok(false) => {}
                                    Err(_) => break,
                                }
                            }
                        })
                        .context("failed to spawn terminal key listener thread")?;
                    threads.push(handle);
                }
            }
        }

        Ok(Self {
            _manager: manager,
            stop_listeners,
            threads,
            _tty_guard: tty_guard,
        })
    }
}

impl Drop for HotkeyGuard {
    fn drop(&mut self) {
        self.stop_listeners.store(true, Ordering::SeqCst);
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        self._tty_guard = None;
    }
}

fn is_foreground_tty() -> bool {
    if !std::io::stdin().is_terminal() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::tcgetpgrp(libc::STDIN_FILENO) == libc::getpgrp() }
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

struct TtyModeGuard {
    #[cfg(target_os = "linux")]
    orig: libc::termios,
}

impl TtyModeGuard {
    fn enable() -> std::io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut orig = unsafe { std::mem::zeroed::<libc::termios>() };
            if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let mut next = orig;
            // Disable canonical buffering and echo for single-key Esc/q/p detection while
            // preserving OPOST/ONLCR (clean newlines) and ISIG.
            next.c_lflag &= !(libc::ICANON | libc::ECHO);
            next.c_cc[libc::VMIN] = 1;
            next.c_cc[libc::VTIME] = 0;
            if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &next) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self { orig })
        }
        #[cfg(not(target_os = "linux"))]
        {
            terminal::enable_raw_mode()?;
            Ok(Self {})
        }
    }
}

impl Drop for TtyModeGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &self.orig);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = terminal::disable_raw_mode();
        }
    }
}

fn setup_global_hotkeys(cfg: &HotkeysConfig) -> Result<(GlobalHotKeyManager, u32, u32)> {
    let pause_hk = parse_hotkey(&cfg.pause)
        .with_context(|| format!("invalid pause hotkey '{}'", cfg.pause))?;
    let quit_hk =
        parse_hotkey(&cfg.quit).with_context(|| format!("invalid quit hotkey '{}'", cfg.quit))?;

    let manager = GlobalHotKeyManager::new().context("failed to create GlobalHotKeyManager")?;
    manager
        .register(pause_hk)
        .with_context(|| format!("failed to register global pause hotkey '{}'", cfg.pause))?;
    manager
        .register(quit_hk)
        .with_context(|| format!("failed to register global quit hotkey '{}'", cfg.quit))?;

    tracing::info!(
        pause = %cfg.pause,
        quit = %cfg.quit,
        "registered global safety shortcuts"
    );

    Ok((manager, pause_hk.id(), quit_hk.id()))
}

pub fn parse_hotkey(spec: &str) -> Result<HotKey> {
    let parts: Vec<&str> = spec
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        bail!("hotkey string cannot be empty");
    }

    let mut mods = Modifiers::empty();
    let mut key_code: Option<Code> = None;

    for part in parts {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "alt" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            "super" | "win" | "meta" => mods |= Modifiers::META,
            other => {
                if key_code.is_some() {
                    bail!("hotkey '{spec}' specifies multiple key codes");
                }
                key_code = Some(parse_key_code(other)?);
            }
        }
    }

    let code = key_code.with_context(|| format!("hotkey '{spec}' is missing a key code"))?;
    let mods_opt = if mods.is_empty() { None } else { Some(mods) };
    Ok(HotKey::new(mods_opt, code))
}

fn parse_key_code(token: &str) -> Result<Code> {
    let code = match token {
        "a" => Code::KeyA,
        "b" => Code::KeyB,
        "c" => Code::KeyC,
        "d" => Code::KeyD,
        "e" => Code::KeyE,
        "f" => Code::KeyF,
        "g" => Code::KeyG,
        "h" => Code::KeyH,
        "i" => Code::KeyI,
        "j" => Code::KeyJ,
        "k" => Code::KeyK,
        "l" => Code::KeyL,
        "m" => Code::KeyM,
        "n" => Code::KeyN,
        "o" => Code::KeyO,
        "p" => Code::KeyP,
        "q" => Code::KeyQ,
        "r" => Code::KeyR,
        "s" => Code::KeyS,
        "t" => Code::KeyT,
        "u" => Code::KeyU,
        "v" => Code::KeyV,
        "w" => Code::KeyW,
        "x" => Code::KeyX,
        "y" => Code::KeyY,
        "z" => Code::KeyZ,
        "0" => Code::Digit0,
        "1" => Code::Digit1,
        "2" => Code::Digit2,
        "3" => Code::Digit3,
        "4" => Code::Digit4,
        "5" => Code::Digit5,
        "6" => Code::Digit6,
        "7" => Code::Digit7,
        "8" => Code::Digit8,
        "9" => Code::Digit9,
        "esc" | "escape" => Code::Escape,
        "space" => Code::Space,
        "f1" => Code::F1,
        "f2" => Code::F2,
        "f3" => Code::F3,
        "f4" => Code::F4,
        "f5" => Code::F5,
        "f6" => Code::F6,
        "f7" => Code::F7,
        "f8" => Code::F8,
        "f9" => Code::F9,
        "f10" => Code::F10,
        "f11" => Code::F11,
        "f12" => Code::F12,
        _ => bail!("unsupported hotkey token '{token}'"),
    };
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_chords() {
        let pause = parse_hotkey("Ctrl+Alt+P").unwrap();
        let quit = parse_hotkey("Ctrl+Alt+Q").unwrap();
        assert_ne!(pause.id(), quit.id());
        assert!(parse_hotkey("").is_err());
        assert!(parse_hotkey("Ctrl+Alt").is_err());
    }

    #[test]
    fn control_flags_toggle_and_exit() {
        let flags = ControlFlags::new();
        assert!(!flags.is_paused());
        assert!(flags.toggle_paused());
        assert!(flags.is_paused());
        assert!(!flags.toggle_paused());
        assert!(!flags.should_exit());
        flags.request_exit();
        assert!(flags.should_exit());
    }
}
