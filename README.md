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

PAM calls `howdy-preview-stop` when `pam_authenticate` finishes. Howdy sits in a
substack so its `sufficient` success does not skip that hook, and the hook runs
only after `pam_howdy` returns — including the password conversation
`workaround=native` is still cancelling when `howdy-compare` exits. hyprlock
never opens a PAM session, so a session hook alone never released the cameras.

`sudo howdy add` / `sudo howdy test` keep the loopback alive across that auth
hook and session open (Howdy opens `/dev/video8` after auth). Session close
releases it.

## Notes

- GTK app-id `howdy-preview`; window maps only after the first non-black frame.
- Hyprland rule pins it to `eDP-1` top-center.
- Needs system Python 3.14 + `python-gobject`, `gtk4`, `python-opencv`.
