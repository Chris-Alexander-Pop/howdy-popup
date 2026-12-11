"""GTK4 preview window — live-updating; only mapped after the first good frame."""

from __future__ import annotations

from collections.abc import Callable

import gi
import numpy as np

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gio", "2.0")
from gi.repository import Gdk, GdkPixbuf, Gio, GLib, Gtk  # noqa: E402

from howdy_popup.paths import WINDOW_H, WINDOW_W


class PreviewWindow:
    """Undecorated panel; Wayland app-id matches Hyprland windowrules."""

    def __init__(self, width: int = WINDOW_W, height: int = WINDOW_H) -> None:
        self.width = width
        self.height = height
        self._app = Gtk.Application(
            application_id="howdy.popup.preview",
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )
        self._window: Gtk.ApplicationWindow | None = None
        self._area: Gtk.DrawingArea | None = None
        self._mapped = False
        self._tick: Callable[[], bool] | None = None
        self._interval_ms = 33
        self._frame_rgb: np.ndarray | None = None
        self._app.connect("activate", self._on_activate)

    def _on_activate(self, _app: Gtk.Application) -> None:
        win = Gtk.ApplicationWindow(application=self._app)
        win.set_title("howdy-preview")
        win.set_decorated(False)
        win.set_resizable(False)
        win.set_default_size(self.width, self.height)
        win.set_focusable(False)

        area = Gtk.DrawingArea()
        area.set_content_width(self.width)
        area.set_content_height(self.height)
        area.set_draw_func(self._draw)
        win.set_child(area)

        self._window = win
        self._area = area
        if self._tick is not None:
            GLib.timeout_add(self._interval_ms, self._run_tick)

    def _draw(self, _area, cr, width: int, height: int) -> None:
        frame = self._frame_rgb
        if frame is None:
            cr.set_source_rgb(0.05, 0.05, 0.05)
            cr.paint()
            return

        h, w, _ = frame.shape
        pixbuf = GdkPixbuf.Pixbuf.new_from_data(
            frame.tobytes(),
            GdkPixbuf.Colorspace.RGB,
            False,
            8,
            w,
            h,
            w * 3,
        )
        cr.save()
        cr.scale(width / w, height / h)
        Gdk.cairo_set_source_pixbuf(cr, pixbuf, 0, 0)
        cr.paint()
        cr.restore()

    def _run_tick(self) -> bool:
        if self._tick is None:
            return False
        try:
            keep = self._tick()
        except Exception:  # noqa: BLE001
            self.quit()
            return False
        if not keep:
            self.quit()
            return False
        return True

    def run(self, tick_cb: Callable[[], bool], interval_ms: int = 33) -> int:
        self._tick = tick_cb
        self._interval_ms = interval_ms
        return self._app.run(None)

    def show_frame_bgr(self, bgr) -> None:
        """Push a new OpenCV BGR frame and force a redraw."""
        import cv2

        if bgr is None or self._area is None or self._window is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        # Copy so later OpenCV buffers can't mutate what Cairo is painting
        self._frame_rgb = rgb.copy()
        self._area.queue_draw()

        if not self._mapped:
            self._window.present()
            self._mapped = True

    def quit(self) -> None:
        self._app.quit()
