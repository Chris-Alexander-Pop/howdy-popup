# howdy-popup

Framing preview for howdy-next: **live RGB + IR overlay** with YuNet face landmarks, while Howdy sees the **same IR stream** through a v4l2loopback relay.

## How the intercept works

```
IR emitter on
    │
    ▼
howdy-popup opens real IR (/dev/video2)
    │
    ├──▶ GTK panel (laptop only) — RGB + IR wash + face dots
    │
    └──▶ ffmpeg ▶ /dev/video8 (howdy-ir loopback)
                      │
                      ▼
                 pam_howdy / howdy-compare
```

Howdy no longer opens the hardware IR node, so it can't lock you out of the preview.

## One-time setup

```bash
./scripts/setup-loopback.sh
```

## Run

```bash
howdy-preview-arm --secs 14
```

PAM / hyprlock already call `~/.local/bin/howdy-preview-arm`.

`sudo howdy add` / `sudo howdy test` keep the loopback alive after PAM auth (the
session stop hook would otherwise kill the producer before Howdy opens `/dev/video8`).

## Notes

- GTK app-id `howdy-preview`; window maps only after the first non-black frame.
- Hyprland rule pins it to `eDP-1` top-center.
- Needs system Python 3.14 + `python-gobject`, `gtk4`, `python-opencv`.
