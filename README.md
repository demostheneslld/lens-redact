# lens-redact

Redacts screen reflections inside a speaker's glasses lenses in creator and demo videos, so nothing on their monitor leaks, without ruining the shot.

`lens-redact` v6.0 finds both lenses automatically, builds a per-pixel map of **possible screen reflections and text** inside each lens, and only changes those pixels. Clean skin, clean eyes, frame rims, and temple arms stay untouched.

## v6.0 features

- **Reflection- and text-only targeting.** A continuous evidence map `S(x, y)` combines text/UI stroke density and glyph contrast (white, red, green, cyan monitor text) with screen-glare cues (luminance excess over ambient skin and monitor chroma). Where `S ≈ 0`, the output is the original pixel.
- **Redaction first over the eye.** Diffuse veil over an eye is removed while keeping the iris, pupil, and lashes crisp. High-contrast text or an opaque specular glare bar that lands on the eye overrides eye protection locally, so characters and screen shapes can't leak through the eye.
- **Collapsed-eye handling.** When the face tracker places both eye points on the same lens (for example when one eye is hidden by a reflection), the duplicate is suppressed so the visible eye isn't processed twice.
- **Fast orphan-lens detection.** Lenses whose reflection defeats eye tracking are still found and redacted, using a downscaled grid and separable box blur.
- **Stable tracking.** Per-frame MediaPipe landmarks, 5-frame similarity-transform stabilization, and a dark-rim guard keep edits inside the lens.
- **Clean output.** H.264 (`yuv420p`, `+faststart`); the original audio stream is copied when present.

## Install

Requirements: Linux, `ffmpeg`/`ffprobe`, `python3` (with `venv`), `git`, and Rust/`cargo` (installed via rustup if missing).

```bash
git clone https://github.com/demostheneslld/lens-redact.git && cd lens-redact && ./install.sh
```

`install.sh` builds the Rust engine, creates a Python venv with `mediapipe`, `opencv-python-headless`, and `numpy`, downloads Google's Apache-2.0 MediaPipe FaceLandmarker model, and installs `lens-redact`, `lens-redact-track.py`, and `lens-redact-run` into `~/tools/bin` (plus `~/.local/bin` if `~/tools/bin` isn't on `PATH`). It is safe to re-run.

Optional environment variables: `LENS_REDACT_HOME` (install root), `LENS_REDACT_BIN` (command directory), `LENS_REDACT_MODEL` (model path).

## Usage

Preview first (default): tracks the face, picks the brightest ~5 s glare segment, and writes a short test clip plus a before/after contact sheet (normal size + lens zoom).

```bash
lens-redact-run input.mp4 --outdir out
# -> out/preview_test_clip.mp4, out/contact_sheet.png, out/run_summary_v2.json
```

Full video, after approving the preview:

```bash
lens-redact-run input.mp4 --outdir out --full
# -> out/redacted_full.mp4
```

Useful options: `--start-frame N --end-frame M` (a specific range), `--output-video NAME`, `--picks f1,f2,f3` (contact-sheet frames), `--crf 17`, `--threads N`. See `lens-redact-run --help`.

## Updating

```bash
lens-redact-run --update
```

This runs `git pull --ff-only` in the install checkout, rebuilds with `cargo build --release`, refreshes the installed binary and scripts, and prints the new `lens-redact --version`. Re-running `./install.sh` from an updated clone does the same and also refreshes the Python environment and model if needed.

## License

MIT. See [LICENSE](LICENSE). The MediaPipe FaceLandmarker model is downloaded at install time from Google and is licensed separately under Apache-2.0.
