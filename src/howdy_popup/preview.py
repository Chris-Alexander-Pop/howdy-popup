"""Preview daemon: own real IR, relay to loopback for Howdy, GTK panel on eDP."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from howdy_popup.paths import (
    CLI_HOLD_SECS,
    DEFAULT_SECS,
    IDLE_PNG,
    IR_DEVICE,
    LOOPBACK_DEVICE,
    PANEL_H,
    PANEL_W,
    RGB_DEVICE,
    frame_path,
    frame_path_alt,
    hold_path,
    pid_path,
    ready_path,
    runtime_dir,
    until_path,
)

if TYPE_CHECKING:
    import cv2
    import numpy as np

_BLACK_MEAN = float(os.environ.get("HOWDY_PREVIEW_BLACK_MEAN", "6"))
_IR_EMITTER_CONFIG = Path(
    os.environ.get(
        "HOWDY_IR_EMITTER_CONFIG",
        Path.home() / ".config" / "linux-enable-ir-emitter.toml",
    )
)


def _open_capture(
    device: str | int,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    mjpg: bool = False,
    retries: int = 1,
) -> cv2.VideoCapture | None:
    import cv2

    if isinstance(device, str) and not Path(device).exists():
        return None
    for attempt in range(max(1, retries)):
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if cap.isOpened():
            if mjpg:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps is not None:
                cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        if attempt + 1 < retries:
            time.sleep(0.08)
    return None


# Hyprlock can only reload images on an integer-second timer (SIGUSR2 video = crash).
# Keep writes gentle; hyprlock picks them up via reload_time=1.
_HYPRLOCK_PUSH_MIN_DT = 0.45
_HYPRLOCK_PUSH_W = int(os.environ.get("HOWDY_HYPRLOCK_W", "240"))


def _reset_hyprlock_frame() -> None:
    """Write transparent idle into the fixed hyprlock path so no outline/stale frame shows."""
    dest = frame_path()
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if IDLE_PNG.exists():
            dest.write_bytes(IDLE_PNG.read_bytes())
        else:
            dest.write_bytes(
                bytes.fromhex(
                    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
                    "890000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
                )
            )
    except OSError:
        return


class _HyprlockFrameSink:
    """Atomically rewrite hyprlock's fixed PNG. Never signals hyprlock."""

    def __init__(self) -> None:
        self._last_push = 0.0
        self._out = frame_path()

    def push(self, panel) -> None:  # noqa: ANN001 — cv2/numpy, imported lazily by caller
        import cv2

        now = time.monotonic()
        if self._last_push and (now - self._last_push) < _HYPRLOCK_PUSH_MIN_DT:
            return
        h, w = panel.shape[:2]
        if w != _HYPRLOCK_PUSH_W:
            nh = max(1, int(round(h * (_HYPRLOCK_PUSH_W / w))))
            panel = cv2.resize(panel, (_HYPRLOCK_PUSH_W, nh), interpolation=cv2.INTER_AREA)
        tmp = self._out.with_suffix(".tmp.png")
        try:
            if not cv2.imwrite(str(tmp), panel, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                return
            tmp.replace(self._out)
        except OSError:
            return
        self._last_push = now


class _LatestFrameReader:
    """Open and continuously drain a VideoCapture on a daemon thread (zero startup/read blocking)."""

    def __init__(
        self,
        devices: tuple[str, ...],
        *,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mjpg: bool = False,
    ) -> None:
        self._devices = devices
        self._width = width
        self._height = height
        self._fps = fps
        self._mjpg = mjpg
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        cap = None
        for dev in self._devices:
            if self._stop.is_set():
                return
            cap = _open_capture(
                dev, width=self._width, height=self._height, fps=self._fps, mjpg=self._mjpg
            )
            if cap is not None:
                break
        if cap is None:
            return
        self._cap = cap
        failures = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._frame = frame
            else:
                failures += 1
                if failures >= 5:
                    # Device busy (e.g. another app owns the RGB webcam) — release cleanly
                    break
                time.sleep(0.01)
        cap.release()
        self._cap = None

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._frame

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=0.5)


def _read(cap: cv2.VideoCapture | None) -> np.ndarray | None:
    if cap is None:
        return None
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _gray_mean(frame: np.ndarray) -> float:
    import cv2

    if frame.ndim == 3:
        return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
    return float(frame.mean())


def _is_black(frame: np.ndarray | None) -> bool:
    if frame is None:
        return True
    return _gray_mean(frame) < _BLACK_MEAN


def _to_gray(frame: np.ndarray) -> np.ndarray:
    import cv2

    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _ensure_ir_emitter() -> None:
    if not _IR_EMITTER_CONFIG.exists():
        return
    try:
        subprocess.run(
            [
                "linux-enable-ir-emitter",
                "run",
                "--config",
                str(_IR_EMITTER_CONFIG),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def _session_env_from_proc() -> dict[str, str]:
    """Pull Wayland/Hyprland vars from the user's compositor (PAM has a bare env)."""
    wanted = (
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "HYPRLAND_INSTANCE_SIGNATURE",
        "XDG_CURRENT_DESKTOP",
        "DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
    )
    found: dict[str, str] = {}
    uid = os.getuid()
    try:
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if proc.joinpath("loginuid").read_text().strip() != str(uid):
                    continue
                cmdline = proc.joinpath("cmdline").read_bytes().split(b"\0")
                name = cmdline[0].decode(errors="ignore") if cmdline else ""
                if "Hyprland" not in name and not name.endswith("/Hyprland"):
                    continue
                raw = proc.joinpath("environ").read_bytes().split(b"\0")
            except (OSError, PermissionError):
                continue
            for entry in raw:
                if b"=" not in entry:
                    continue
                k, _, v = entry.partition(b"=")
                key = k.decode(errors="ignore")
                if key in wanted and key not in found:
                    found[key] = v.decode(errors="ignore")
            if found.get("WAYLAND_DISPLAY"):
                break
    except OSError:
        pass
    return found


def _ensure_wayland_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure graphical-session vars exist. Mutates and returns env (or os.environ)."""
    target = os.environ if env is None else env
    uid = os.getuid()
    target.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    runtime = target["XDG_RUNTIME_DIR"]

    if not target.get("WAYLAND_DISPLAY") or not target.get("HYPRLAND_INSTANCE_SIGNATURE"):
        for key, value in _session_env_from_proc().items():
            target.setdefault(key, value)

    if not target.get("WAYLAND_DISPLAY"):
        try:
            for cand in sorted(Path(runtime).glob("wayland-*")):
                if cand.exists():
                    target["WAYLAND_DISPLAY"] = cand.name
                    break
        except OSError:
            pass
    return target


def write_until(secs: int = DEFAULT_SECS) -> int:
    deadline = int(time.time()) + secs
    path = until_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(deadline))
    return deadline


def read_until() -> int:
    path = until_path()
    if not path.exists():
        return 0
    try:
        return int(path.read_text().strip())
    except ValueError:
        return 0


def kill_existing() -> None:
    path = pid_path()
    ready_path().unlink(missing_ok=True)
    if path.exists():
        try:
            old = int(path.read_text().strip())
        except ValueError:
            path.unlink(missing_ok=True)
        else:
            try:
                os.kill(old, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass
            path.unlink(missing_ok=True)
    try:
        subprocess.run(
            ["pkill", "-f", "python -m howdy_popup run"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["pkill", "-f", "wayland-app-id=howdy.popup.preview"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pass


def hyprlock_running() -> bool:
    try:
        subprocess.check_call(
            ["pidof", "hyprlock"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


# howdy add|test open the camera after PAM; keep the loopback producer alive for them.
_HOWDY_CAMERA_CLI_RE = re.compile(
    r"(?:^|[\s/])howdy(?:\s+\S+)*\s+(add|test)(?:\s|$)"
)


def _invocation_needs_camera() -> bool:
    """True if this sudo/PAM invocation is `howdy add` / `howdy test`."""
    blobs: list[str] = [os.environ.get("SUDO_COMMAND", "")]
    pid = os.getppid()
    for _ in range(12):
        if pid <= 1:
            break
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            blobs.append(raw.replace(b"\0", b" ").decode("utf-8", "replace"))
            # /proc/<pid>/stat: field 4 is ppid (after comm in parens)
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat[stat.rfind(")") + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return _HOWDY_CAMERA_CLI_RE.search(" ".join(blobs)) is not None


def _hold_active() -> bool:
    return hold_path().exists()


def _set_cli_hold(secs: int = CLI_HOLD_SECS) -> int:
    """Mark that Howdy CLI still needs the relay; extend deadline."""
    path = hold_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(int(time.time()) + secs))
    return write_until(secs)


def _clear_cli_hold() -> None:
    hold_path().unlink(missing_ok=True)


def _howdy_camera_cli_running() -> bool:
    """True while `howdy add|test` (or the sudo that wraps it) is still alive."""
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            text = raw.replace(b"\0", b" ").decode("utf-8", "replace")
            if _HOWDY_CAMERA_CLI_RE.search(text):
                return True
    except OSError:
        pass
    return False


def run_preview(*, deadline: int, show_window: bool) -> int:
    """
    Hold the real IR camera, feed /dev/video8 for Howdy, show live RGB+IR overlay.

    Window is only mapped after the first non-black composed frame (no black flash).
    Deadline is re-read from until_path so PAM re-arms can extend a live session.
    """
    import cv2

    from howdy_popup.compose import compose_frame
    from howdy_popup.detect import FaceDetector
    from howdy_popup.display_mpv import MpvDisplay
    from howdy_popup.relay import IrLoopbackRelay

    stop_requested = threading.Event()

    def _on_term(_signum: int, _frame: object) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    until_path().write_text(str(deadline))
    pid_path().write_text(str(os.getpid()))
    ready_path().unlink(missing_ok=True)

    # Prewarm ffmpeg + mpv in parallel with camera & model init so window maps instantly.
    # mpv uses --force-window=yes (stays hidden until frame #1 arrives -> no black box).
    # Hyprlock can't host mpv above the lock surface — feed PNGs into its image widget instead.
    display = MpvDisplay() if show_window else None
    if display is not None:
        display.prewarm()

    # RGB PiP for both sudo panel and hyprlock image widget
    rgb_reader = _LatestFrameReader(
        (RGB_DEVICE, "/dev/video0"), width=320, height=240, fps=30, mjpg=True
    )

    # PAM already runs linux-enable-ir-emitter right before arming; only run here
    # if invoked manually outside PAM, and don't block camera open.
    if not os.environ.get("PAM_SERVICE"):
        threading.Thread(target=_ensure_ir_emitter, daemon=True).start()

    # Open IR first (native 640x400 @ 15fps). Retry — PAM + hyprlock-face-unlock can overlap.
    ir_cap = _open_capture(
        IR_DEVICE, width=PANEL_W, height=PANEL_H, fps=15, retries=6
    ) or _open_capture("/dev/video2", width=PANEL_W, height=PANEL_H, fps=15, retries=6)
    if ir_cap is None:
        print("howdy-popup: cannot open IR camera", file=sys.stderr)
        rgb_reader.close()
        if display is not None:
            display.close()
        pid_path().unlink(missing_ok=True)
        return 1

    relay = IrLoopbackRelay(LOOPBACK_DEVICE, PANEL_W, PANEL_H)
    relay_ok = relay.start()
    if not relay_ok:
        print(
            f"howdy-popup: loopback {LOOPBACK_DEVICE} unavailable — "
            "Howdy will not see a shared stream (run scripts/setup-loopback.sh)",
            file=sys.stderr,
        )

    detector: FaceDetector | None
    try:
        detector = FaceDetector(PANEL_W, PANEL_H)
    except Exception as exc:  # noqa: BLE001
        print(f"howdy-popup: YuNet unavailable ({exc})", file=sys.stderr)
        detector = None

    hyprlock_sink = _HyprlockFrameSink() if not show_window else None
    last_ir: np.ndarray | None = None  # last lit IR for UI (skip blank alternates)
    ir_live = False
    marked_ready = False
    seen_cli = False
    cli_gone_at: float | None = None

    try:
        while not stop_requested.is_set() and time.time() < read_until():
            if _hold_active():
                # Stay up through PAM auth, then drop once howdy add/test exits
                # (sudo cmdline matches for the whole invocation, including enroll).
                if _howdy_camera_cli_running():
                    seen_cli = True
                    cli_gone_at = None
                elif seen_cli:
                    if cli_gone_at is None:
                        cli_gone_at = time.time()
                    elif time.time() - cli_gone_at >= 0.2:
                        break
            # howdy-compare exits when the face matches, while pam_howdy may
            # still be cancelling the password conversation. The auth-stack
            # stop hook runs only after that module returns. This deadline is
            # the backstop for an arm that never reaches the hook.

            ir = _read(ir_cap)
            rgb = rgb_reader.latest()

            if ir is not None:
                gray = _to_gray(ir)
                if gray.shape != (PANEL_H, PANEL_W):
                    gray = cv2.resize(gray, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
                # Always feed Howdy the real stream (including blank alternates)
                if relay_ok:
                    relay.write_gray(gray)
                # UI holds lit frames only — this ASUS IR alternates blank/lit every frame
                if not _is_black(gray):
                    last_ir = gray
                    ir_live = True

            if not marked_ready and last_ir is not None and (not relay_ok or relay.capture_ready()):
                ready_path().write_text(str(time.time()))
                marked_ready = True

            if last_ir is None and (rgb is None or _is_black(rgb)):
                continue

            rgb_for_ui = rgb if rgb is not None and not _is_black(rgb) else None
            detect_src = (
                last_ir
                if last_ir is not None
                else cv2.resize(rgb_for_ui, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)  # type: ignore[arg-type]
            )
            faces = detector.detect(detect_src) if detector is not None else []
            panel = compose_frame(
                rgb_for_ui,
                last_ir,
                faces,
                PANEL_W,
                PANEL_H,
                ir_live=ir_live,
            )

            if display is not None:
                display.show_bgr(panel)
            elif hyprlock_sink is not None:
                hyprlock_sink.push(panel)

        return 0
    finally:
        if display is not None:
            display.close()
        relay.close()
        rgb_reader.close()
        ir_cap.release()
        if hyprlock_sink is not None:
            _reset_hyprlock_frame()
        # Only tear down runtime files if we are still the active daemon.
        # A re-arm for `howdy add` may have replaced us; don't clear its hold.
        still_owner = False
        try:
            still_owner = (
                pid_path().exists() and int(pid_path().read_text().strip()) == os.getpid()
            )
        except (ValueError, OSError):
            still_owner = False
        if still_owner:
            ready_path().unlink(missing_ok=True)
            pid_path().unlink(missing_ok=True)
            _clear_cli_hold()


def _daemon_alive() -> bool:
    """True only if pid file points at a live howdy_popup run (not a recycled PID)."""
    path = pid_path()
    if not path.exists():
        return False
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (ValueError, ProcessLookupError, OSError):
        return False
    return b"howdy_popup" in cmdline


def _should_release_preview() -> bool:
    """Release the cameras unless a Howdy CLI still has to open the relay.

    `sudo howdy add|test` authenticates first and opens the camera afterwards.
    The auth hook and session open both run before that open, so they hold.
    Session close runs after the command has exited. SUDO_COMMAND still names
    `howdy add|test` then, but the relay has to go. A manual stop is not PAM.
    """
    if os.environ.get("PAM_TYPE") == "close_session":
        return True
    if os.environ.get("PAM_SERVICE") and _invocation_needs_camera():
        return False
    return True


def cmd_stop() -> int:
    """Stop the preview (PAM auth hook, session hook, or howdy-preview-stop).

    Auth and session-open during `sudo howdy add|test` keep the relay up,
    because Howdy opens the camera after auth. Session close and a manual
    stop always release. A leftover hold file must not block that — it was
    making howdy-preview-stop a no-op after enroll.
    """
    log_path = runtime_dir() / "howdy-preview.log"
    pam_type = os.environ.get("PAM_TYPE", "")
    if not _should_release_preview():
        deadline = _set_cli_hold()
        # If auth tore the daemon down already, bring it back before howdy add runs.
        if not (_daemon_alive() and ready_path().exists()):
            return cmd_arm(CLI_HOLD_SECS)
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(
                    f"stop-py skip hold for howdy cli type={pam_type} until={deadline}\n"
                )
        except OSError:
            pass
        return 0

    _clear_cli_hold()
    try:
        until_path().write_text("0")
    except OSError:
        pass
    kill_existing()
    _reset_hyprlock_frame()
    try:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(
                f"stop-py killed pam={bool(os.environ.get('PAM_SERVICE'))} type={pam_type}\n"
            )
    except OSError:
        pass
    return 0


def cmd_arm(secs: int = DEFAULT_SECS) -> int:
    """Arm preview; block briefly until IR relay is ready so Howdy can open loopback.

    If a daemon is already feeding the loopback, only extend its deadline — do not
    kill/restart (PAM re-arms on sudo/polkit and must not drop the IR producer).
    """
    log_path = runtime_dir() / "howdy-preview.log"
    try:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"arm-py enter {time.time()}\n")
    except OSError:
        pass

    if _invocation_needs_camera():
        secs = max(secs, CLI_HOLD_SECS)
        _set_cli_hold(secs)
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"arm-py hold for howdy cli secs={secs}\n")
        except OSError:
            pass

    deadline = write_until(secs)

    if _daemon_alive() and ready_path().exists():
        # Extend live session only — real howdy_popup still running
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write("arm-py extend existing daemon\n")
        except OSError:
            pass
        return 0

    kill_existing()
    write_until(secs)  # rewrite after kill
    show_window = not hyprlock_running()

    cmd = [
        sys.executable,
        "-m",
        "howdy_popup",
        "run",
        "--until",
        str(deadline),
    ]
    if not show_window:
        cmd.append("--no-window")

    # IMPORTANT: enrich env BEFORE the child starts. PAM/sudo has a bare env.
    env = _ensure_wayland_env(os.environ.copy())
    env.setdefault("HOME", str(Path.home()))
    try:
        log_f = open(log_path, "a", encoding="utf-8")  # noqa: SIM115
        log_f.write(
            f"arm-py spawn show_window={show_window} wayland={env.get('WAYLAND_DISPLAY')!r} "
            f"hypr={env.get('HYPRLAND_INSTANCE_SIGNATURE', '')[:12]!r}\n"
        )
        log_f.flush()
    except OSError:
        log_f = subprocess.DEVNULL

    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    # Wait until first lit IR frame has been relayed (Howdy needs a live producer)
    ready = ready_path()
    for _ in range(300):  # up to 3s, 10ms poll so we hand off to Howdy immediately
        if ready.exists():
            break
        time.sleep(0.01)

    try:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"arm-py ready={ready.exists()} wait_done\n")
    except OSError:
        pass
    return 0


def cmd_frame() -> int:
    idle = str(IDLE_PNG)
    if int(time.time()) >= read_until():
        print(idle)
        return 0
    # Prefer newest alternating slot so hyprlock can't cache a single inode forever
    a = frame_path_alt(0)
    b = frame_path_alt(1)
    candidates = [p for p in (a, b, frame_path()) if p.exists()]
    if not candidates:
        print(idle)
        return 0
    newest = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    print(newest)
    return 0


def cmd_run(until: int, no_window: bool) -> int:
    return run_preview(deadline=until, show_window=not no_window)
