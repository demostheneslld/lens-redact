#!/usr/bin/env python3
"""Fast scale-adaptive MediaPipe FaceLandmarker tracker for Lens Redact v6.0.

Streams downscaled RGB24 frames from ffmpeg, automatically escalates tracking
resolution when the speaker is distant (small IOD), runs MediaPipe FaceLandmarker
with adaptive stride + linear interpolation, applies blink-preserving bidirectional
Gaussian smoothing, computes per-frame glare score, and writes a compact
whitespace-delimited track file for the Rust v3 engine.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]

SKIN_L_CHEEK = 123
SKIN_R_CHEEK = 352
SKIN_NOSE = 1
SKIN_L_BROW = 105
SKIN_R_BROW = 334


def probe_video(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", path,
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    vstream = None
    has_audio = False
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and vstream is None:
            vstream = s
        elif s.get("codec_type") == "audio":
            has_audio = True
    assert vstream is not None, "No video stream found"
    w = int(vstream["width"])
    h = int(vstream["height"])
    num, den = vstream["r_frame_rate"].split("/")
    fps_str = vstream["r_frame_rate"]
    fps = float(num) / float(den)
    dur = float(vstream.get("duration") or 0.0)
    return w, h, fps, fps_str, has_audio, dur


def extract_row(lms, w, h):
    def xy(i):
        return (lms[i].x * w, lms[i].y * h)

    li_c = xy(LEFT_IRIS_IDX[0])
    ri_c = xy(RIGHT_IRIS_IDX[0])
    li_r = sum(math.hypot(xy(i)[0] - li_c[0], xy(i)[1] - li_c[1]) for i in LEFT_IRIS_IDX[1:]) / 4.0
    ri_r = sum(math.hypot(xy(i)[0] - ri_c[0], xy(i)[1] - ri_c[1]) for i in RIGHT_IRIS_IDX[1:]) / 4.0
    iod = math.hypot(ri_c[0] - li_c[0], ri_c[1] - li_c[1])

    le = [c for i in LEFT_EYE_IDX for c in xy(i)]
    re = [c for i in RIGHT_EYE_IDX for c in xy(i)]
    skin_pts = []
    for idx in (SKIN_L_CHEEK, SKIN_R_CHEEK, SKIN_NOSE, SKIN_L_BROW, SKIN_R_BROW):
        skin_pts.extend(xy(idx))
    # Total floats per frame: 7 + 32 + 32 + 10 = 81 floats
    return [iod, li_c[0], li_c[1], li_r, ri_c[0], ri_c[1], ri_r] + le + re + skin_pts


def gaussian_kernel(sigma, radius):
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / max(sigma, 1e-6)) ** 2)
    return k / k.sum()


def smooth_1d_cols(arr, sigma, radius):
    """Bidirectional (zero-phase) Gaussian smoothing along axis 0."""
    n = arr.shape[0]
    if n <= 1 or radius <= 0:
        return arr.copy()
    k = gaussian_kernel(sigma, radius)
    pad = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for j, wk in enumerate(k):
        out += wk * pad[j:j + n]
    return out


def smooth_tracks_blink_preserving(full_rows):
    """Smooth rigid anchors strongly (sigma=2.5) while keeping eyelid blink dynamics crisp (sigma=0.8)."""
    out = full_rows.copy()
    # Indices:
    # 0..7: iod, l_iris(x,y,r), r_iris(x,y,r)
    # 7..39: left eye 16*(x,y)
    # 39..71: right eye 16*(x,y)
    # 71..81: skin_pts 5*(x,y)
    rigid_cols = list(range(0, 7)) + list(range(71, 81))
    out[:, rigid_cols] = smooth_1d_cols(full_rows[:, rigid_cols], sigma=2.5, radius=6)

    for base in (7, 39):
        x_cols = [base + 2 * k for k in range(16)]
        y_cols = [base + 2 * k + 1 for k in range(16)]
        # Horizontal eye contour moves rigidly with head -> strong smooth
        out[:, x_cols] = smooth_1d_cols(full_rows[:, x_cols], sigma=2.5, radius=6)
        # Vertical eye contour: decompose into socket centroid (rigid) + relative lid height (blink)
        ys = full_rows[:, y_cols]
        cy = ys.mean(axis=1, keepdims=True)
        dy = ys - cy
        cy_sm = smooth_1d_cols(cy, sigma=2.5, radius=6)
        dy_sm = smooth_1d_cols(dy, sigma=0.8, radius=2)
        out[:, y_cols] = cy_sm + dy_sm
    return out


def probe_initial_scale(input_path, w, h, dur, detector, init_tw):
    """Sample up to 5 frames at init_tw to check face size (IOD) and escalate resolution if distant."""
    sw = min(w, init_tw)
    sh = int(round(h * (sw / float(w))))
    sh -= sh % 2
    times = [dur * f for f in (0.15, 0.35, 0.50, 0.65, 0.85)] if dur > 1.0 else [0.0]
    iods = []
    for ts in times:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{ts:.3f}", "-i", input_path,
            "-frames:v", "1", "-vf", f"scale={sw}:{sh}:flags=bilinear",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ]
        raw = subprocess.check_output(cmd)
        if len(raw) < sw * sh * 3:
            continue
        rgb = np.frombuffer(raw[:sw * sh * 3], dtype=np.uint8).reshape((sh, sw, 3))
        det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if det.face_landmarks:
            row = extract_row(det.face_landmarks[0], w, h)
            iods.append(row[0])
    # Normalize IOD threshold to 1080p equivalent (90px at 1920w => 4.7% of frame width)
    small_thresh = 90.0 * (w / 1920.0)
    tiny_thresh = 55.0 * (w / 1920.0)
    if len(iods) < 2:
        # Poor detection at init_tw -> escalate to 960 or full width
        return min(w, max(960, init_tw * 2))
    med_iod = float(np.median(iods))
    if med_iod < tiny_thresh:
        return w
    if med_iod < small_thresh:
        return min(w, max(960, init_tw * 2))
    return sw


def glare_score_small(rgb, row, w, h, sw, sh):
    """Fast glare score on the downscaled RGB frame (mean cyan/luma excess in lens ROIs)."""
    sx, sy = sw / float(w), sh / float(h)
    iod = row[0] * sx
    scores = []
    for cx_full, cy_full in ((row[1], row[2]), (row[4], row[5])):
        cx = int(round(cx_full * sx))
        cy = int(round((cy_full + 0.08 * row[0]) * sy))
        rx = max(3, int(round(0.32 * iod)))
        ry = max(3, int(round(0.24 * iod)))
        x0, x1 = max(0, cx - rx), min(sw, cx + rx)
        y0, y1 = max(0, cy - ry), min(sh, cy + ry)
        patch = rgb[y0:y1, x0:x1].astype(np.float32)
        if patch.size == 0:
            continue
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        cyan = np.maximum(0.0, (g + b) * 0.5 - r)
        scores.append(float(np.percentile(luma, 85) * 0.5 + cyan.mean() * 1.5))
    return sum(scores) / len(scores) if scores else 0.0


def default_model_path():
    """Resolve the FaceLandmarker model: $LENS_REDACT_MODEL -> <repo_root>/models -> legacy install path."""
    env = os.environ.get("LENS_REDACT_MODEL")
    if env:
        return env
    here = os.path.dirname(os.path.realpath(__file__))
    candidates = []
    home = os.environ.get("LENS_REDACT_HOME")
    if home:
        candidates.append(os.path.join(home, "models", "face_landmarker.task"))
    # scripts/lens-redact-track.py -> repo root; also tolerate being installed next to the repo root
    candidates.append(os.path.join(os.path.dirname(here), "models", "face_landmarker.task"))
    candidates.append(os.path.join(here, "models", "face_landmarker.task"))
    candidates.append("/home/box/tools/lens-redact/models/face_landmarker.task")
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0] if home else candidates[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Source video path")
    ap.add_argument("output", help="Output track text file")
    ap.add_argument("--summary", help="Optional JSON summary output path")
    ap.add_argument("--model", default=default_model_path(),
                    help="MediaPipe face_landmarker.task (default: $LENS_REDACT_MODEL, then <repo>/models/, then legacy install path)")
    ap.add_argument("--track-width", type=int, default=480, help="Initial downscaled width for MediaPipe (auto-escalates for distant faces)")
    ap.add_argument("--stride", type=int, default=1, help="Run MediaPipe every N frames (default 1 = zero interpolation wobble)")
    ap.add_argument("--preview-sec", type=float, default=5.0, help="Preview segment duration in seconds")
    args = ap.parse_args()

    t0 = time.perf_counter()
    w, h, fps, fps_str, has_audio, dur = probe_video(args.input)

    base_options = mp_python.BaseOptions(model_asset_path=args.model)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
    )
    detector = vision.FaceLandmarker.create_from_options(opts)

    sw = probe_initial_scale(args.input, w, h, dur, detector, args.track_width)
    sh = int(round(h * (sw / float(w))))
    sh -= sh % 2

    cmd = [
        "ffmpeg", "-v", "error", "-i", args.input,
        "-vf", f"scale={sw}:{sh}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=sw * sh * 3 * 4)
    frame_bytes = sw * sh * 3

    rows = []
    valid = []
    small_frames = []
    fidx = 0
    detected_count = 0
    eval_count = 0

    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape((sh, sw, 3))
        if fidx % args.stride == 0:
            eval_count += 1
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            det = detector.detect(mp_img)
            if det.face_landmarks:
                rows.append(extract_row(det.face_landmarks[0], w, h))
                valid.append(True)
                detected_count += 1
            else:
                rows.append(None)
                valid.append(False)
        else:
            rows.append(None)
            valid.append(False)
        small_frames.append(rgb.copy() if (fidx % max(1, args.stride) == 0) else None)
        fidx += 1

    proc.wait()
    n_frames = len(rows)
    assert n_frames > 0, "No frames decoded"

    valid_idxs = [i for i, v in enumerate(valid) if v]
    if not valid_idxs:
        full_rows = np.zeros((n_frames, 81), dtype=np.float64)
        has_face = np.zeros(n_frames, dtype=np.int32)
        median_iod = 0.0
    else:
        valid_arr = np.array([rows[i] for i in valid_idxs], dtype=np.float64)
        all_t = np.arange(n_frames, dtype=np.float64)
        v_t = np.array(valid_idxs, dtype=np.float64)
        full_rows = np.empty((n_frames, 81), dtype=np.float64)
        for c in range(81):
            full_rows[:, c] = np.interp(all_t, v_t, valid_arr[:, c])
        full_rows = smooth_tracks_blink_preserving(full_rows)
        has_face = np.ones(n_frames, dtype=np.int32)
        median_iod = float(np.median(full_rows[:, 0]))

    glare_scores = np.zeros(n_frames, dtype=np.float64)
    if valid_idxs:
        scored_t = []
        scored_v = []
        for i in range(n_frames):
            if small_frames[i] is not None:
                scored_t.append(i)
                scored_v.append(glare_score_small(small_frames[i], full_rows[i], w, h, sw, sh))
        if scored_t:
            glare_scores = np.interp(np.arange(n_frames), scored_t, scored_v)

    seg_len = min(n_frames, max(1, int(round(args.preview_sec * fps))))
    if seg_len >= n_frames:
        seg_start, seg_end = 0, n_frames - 1
    else:
        csum = np.concatenate([[0.0], np.cumsum(glare_scores)])
        win_means = (csum[seg_len:] - csum[:-seg_len]) / seg_len
        seg_start = int(np.argmax(win_means))
        seg_end = seg_start + seg_len - 1
    peak_frame = seg_start + int(np.argmax(glare_scores[seg_start:seg_end + 1]))

    picks = sorted(set([
        min(seg_end, max(seg_start, seg_start + int(round(0.25 * (seg_end - seg_start))))),
        peak_frame,
        min(seg_end, max(seg_start, seg_end - 3)),
    ]))

    with open(args.output, "w") as f:
        f.write(f"META {w} {h} {fps:.6f} {fps_str} {n_frames} {1 if has_audio else 0} {seg_start} {seg_end} {peak_frame}\n")
        for i in range(n_frames):
            vals = " ".join(f"{x:.2f}" for x in full_rows[i])
            f.write(f"{i} {has_face[i]} {vals}\n")

    dt = time.perf_counter() - t0
    summary = {
        "version": "v6.0",
        "width": w,
        "height": h,
        "effective_track_width": sw,
        "median_iod_px": round(median_iod, 2),
        "fps": round(fps, 4),
        "fps_str": fps_str,
        "frames": n_frames,
        "has_audio": has_audio,
        "evaluated_frames": eval_count,
        "detected_frames": detected_count,
        "detection_rate": round(detected_count / max(1, eval_count), 4),
        "segment_frames": [seg_start, seg_end],
        "segment_seconds": [round(seg_start / fps, 3), round((seg_end + 1) / fps, 3)],
        "peak_frame": peak_frame,
        "picks": picks,
        "track_seconds": round(dt, 3),
    }
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
