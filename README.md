# kraken-eyes

Two animated eyes on the 320x320 LCD of an NZXT Kraken Z pump. They blink, look around, follow your cursor, fall asleep when you are idle, squint under CPU load, turn red when the liquid gets hot, and dance to music.

![Every reaction, from waking up to falling asleep (Blender render of a real Z53 build; the LCD frames come from the app)](docs/showcase_full.webp)

## Supported hardware

- NZXT Kraken Z53, Z63 or Z73 (320x320 LCD, driven through liquidctl's `KrakenZ3` driver).
  Tested on Kraken Z53 only. Z63/Z73 should work (same driver), reports welcome.
- Windows 10/11 only (WinRT media session, pycaw, Win32 APIs).
- Python 3.12 or newer. The pinned `numpy==2.5.5` in `requirements.txt` requires 3.12; the project was run on 3.13.

## What it does

- **Blinks** at random intervals, sometimes twice, and sometimes winks.
- **Looks around** when idle, and **follows the cursor** while it moves. The pupils move first and the head follows; a short glance is done with the eyes alone.
- **Sleeps** after a period without keyboard or mouse input (by default this follows the Windows display timeout). The eyes close into arcs, the screen dims, and it wakes on input.
- **Gets drowsy** shortly before sleep, and occasionally gets tired or yawns.
- **Works under load.** From about 30 % CPU the eyes read along lines; the higher the load, the tighter the squint, the faster the reading and the breathing. After a couple of minutes it settles, and it sighs with relief when the load is gone (GPU load is ignored). While music plays, the breathing follows the beat.
- **Turns red** when the liquid temperature rises (the eye colour shifts from cyan to red), and pants and droops when it overheats.
- **Dances to music**: it detects music from the sound coming out of the speakers (loopback capture, no microphone) and bobs to the beat. Rap, recognised by its dense bass, gets a head nod on the beat with half-closed lids.
- **Reacts** to sudden loud sounds, sudden load spikes, and reminds you to take a break after a long session.

## Install

Requirements: Python 3.12+ on `PATH` as `python`, and NZXT CAM closed (see below).

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Run it from any folder. On first run it creates `.venv` and installs `requirements.txt`. It then:

- creates a Startup shortcut `cameyes.lnk` that starts `supervisor.py` with `pythonw` at sign-in;
- disables NZXT CAM and SkyDimo autostart, saving their original values to `cam_autostart_backup.txt` and `skydimo_autostart_backup.txt` in this folder;
- stops NZXT CAM and SkyDimo if they are running;
- starts cameyes.

NZXT CAM must not be running, because it holds the LCD's USB interface. With `close_cam_on_start` set to `true` (the default), cameyes closes CAM itself at startup and on reconnect.

The supervisor keeps `app.py` running as a child process. It restarts the child if it exits or hangs (no heartbeat for 60 s). Logs are in `%LOCALAPPDATA%\cameyes\`: `cameyes.log`, `supervisor.log`, `crash.log`, and a `heartbeat` file.

To start it manually without the supervisor (for debugging), run `.\.venv\Scripts\python.exe app.py`.

## Uninstall

```powershell
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
```

Run it from any folder. It removes the `cameyes.lnk` Startup shortcut, restores NZXT CAM and SkyDimo autostart from the backup files if they exist, and stops cameyes. It does not delete `.venv` or the backup files.

## Simulator

The simulator renders the same eyes without touching the LCD or any sensors.

```powershell
.\.venv\Scripts\python.exe app.py --simulate --duration 5
.\.venv\Scripts\python.exe app.py --scenario --record out.gif
```

- `--simulate` renders frames without sending them to the LCD. `--duration N` stops after N seconds.
- `--scenario` runs a scripted 80-second run of activity, liquid temperature, cursor, input and music, with no real sensors. It implies `--simulate`.
- `--record PATH.gif` (with `--simulate` or `--scenario`) saves every frame to an animated GIF.
- `--showcase` is like `--scenario`, but runs a scripted 51-second showcase: load, overheat, sleep, wake, shake, dance.
- `--record-frames DIR` (with `--simulate`) saves every frame as `DIR/frame_00001.png` and so on, without real-time pauses.

## Configuration

`config.json` is read at startup. Unknown keys are ignored. Restart cameyes after editing it.

| Key | Value in `config.json` | Meaning |
| --- | --- | --- |
| `fps` | 13 | Frames per second while awake. |
| `sleep_fps` | 5 | Frames per second while asleep. |
| `brightness` | 100 | LCD brightness, 0-100, while awake. |
| `brightness_sleep` | 30 | LCD brightness while asleep. |
| `orientation` | 90 | Screen rotation in degrees, applied at startup. `null` keeps the device setting. |
| `background` | `"white"` | Theme: `black` or `white`. |
| `close_cam_on_start` | true | Close NZXT CAM at startup and on reconnect. |
| `restore_liquid_on_exit` | false | On exit, switch the pump screen back to its liquid-temperature view. |
| `liquid_hot_start_c` | 42.0 | Liquid temperature (C) where the red tint starts. |
| `liquid_hot_full_c` | 45.0 | Liquid temperature (C) where the red tint is full. Overheat also ends below this. |
| `sleep_after_s` | `"screen"` | Seconds without input before sleep. `"screen"` uses the Windows display timeout (AC plan). |
| `drowsy_before_s` | 300 | Drowsy starts this many seconds before sleep. |
| `tired_every_s` | `[180, 480]` | Random gap range (s) between tired episodes. |
| `tired_len_s` | `[8, 20]` | Random length range (s) of a tired episode. |
| `keyboard_sleep` | false | Dim the NuPhy keyboard backlight while asleep (optional, see below). |
| `lights_sleep` | false | Use the SkyDimo light strip: fade it during sleep and back on wake (optional, see below). |
| `lights_port` | null | `null` finds the CH340 port automatically; or set a port name such as `"COM5"`. |
| `lights_color` | `[3, 72, 168]` | Strip colour as RGB at full brightness, each channel 0-255. |
| `lights_level_sleep` | 0.0 | Strip brightness during sleep, 0-1. |
| `lights_fade_s` | 3.0 | Fade duration (s) for strip brightness changes. |
| `gaze_up` | 0.0 | Vertical gaze offset, -1 to 1. Raise it if the pump sits below the monitor. |
| `blink_interval_s` | 3.0 | Base blink period (s). |
| `blink_variation_s` | 3.0 | Random extra time (s) added to the blink period. |
| `lonely_after_s` | 600 | Idle time (s) after which the eyes go into the lonely mood. |
| `idle_interval_s` | 2.0 | Base period (s) between look-around moves when the cursor is not followed. |
| `idle_variation_s` | 3.0 | Random extra time (s) added to the look-around period. |
| `follow_cursor` | true | Follow the mouse cursor. |
| `cursor_idle_s` | 4.0 | Seconds without cursor movement before the eyes stop following it. |
| `owner_gaze` | `[1.0, 0.0]` | Gaze target for the owner (where the person using the computer sits): x from -1 to 1, where +1 is the pump's own left, and y. |
| `liquid_overheat_c` | 50.0 | Liquid temperature (C) that turns on the overheat reaction (panting, heavy lids). |
| `break_after_s` | 7200 | Session time (s) before the first break reminder. |
| `break_repeat_s` | 600 | Seconds between reminders until a break is taken. |
| `break_reset_idle_s` | 300 | Seconds without input that count as a break and reset the timer. |
| `eye_look` | `"circle"` | Pupil shape: `circle`, `cat`, `oval` or `dot`. |
| `music_dance` | true | Dance to music. `false` turns off the music sensor and the dance. |
| `log_level` | `"INFO"` | Log level. |

Keyboard and light-strip features are off in this copy. Turn them on only if you have that hardware.

## Optional integrations

**NuPhy keyboard backlight (`keyboard_sleep`).** For a wired NuPhy Air75 V2 (VIA protocol over raw HID). While asleep, the backlight brightness is set to 0 and the previous value is saved to `%LOCALAPPDATA%\cameyes\kbd_state.json`; it is restored on wake and on exit. If the keyboard is not connected, nothing happens. The VIA "save to EEPROM" command is never sent. This feature uses the `hidapi` package (module `hid`), installed from `requirements.txt`.

**SkyDimo light strip (`lights_sleep`).** A SkyDimo SK0127 strip with 65 LEDs on a CH340 serial adapter (USB ID `1A86:7523`). The strip shows `lights_color` at full brightness, fades to `lights_level_sleep` while asleep, and goes back to full on wake. If the port is missing, cameyes retries every 5 seconds. Check the strip with `.\.venv\Scripts\python.exe lights.py --demo`.

## Credits

Built on [liquidctl](https://github.com/liquidctl/liquidctl), which drives the Kraken Z LCD.

Eye behaviour (moods, auto-blink, idle glances) was inspired by [FluxGarage RoboEyes](https://github.com/FluxGarage/RoboEyes) (GPL-3.0); no code was copied, the renderer and behaviour are written from scratch.

Not affiliated with NZXT.

## License

GPL-3.0. See [LICENSE](LICENSE).
