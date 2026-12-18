use std::collections::VecDeque;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Instant;

const VERSION: &str = "v6.0";
const N_RAYS: usize = 120;
const MED_RAD: usize = 3;   // 7-frame temporal median
const GAUSS_RAD: usize = 3; // 7-frame temporal Gaussian (sigma=2.0) over median
const PARAM_RAD: usize = MED_RAD + GAUSS_RAD; // 6 frames lookahead/lookback

#[derive(Clone)]
struct Meta {
    width: usize,
    height: usize,
    fps: f64,
    fps_str: String,
    n_frames: usize,
    has_audio: bool,
    seg_start: usize,
    seg_end: usize,
}

#[derive(Clone)]
struct FrameTrack {
    valid: bool,
    iod: f32,
    l_iris: (f32, f32, f32),
    r_iris: (f32, f32, f32),
    l_eye: [(f32, f32); 16],
    r_eye: [(f32, f32); 16],
    skin_l_cheek: (f32, f32),
    skin_r_cheek: (f32, f32),
    skin_nose: (f32, f32),
}

struct Config {
    input: String,
    tracks: String,
    output: String,
    start_frame: Option<usize>,
    end_frame: Option<usize>,
    full: bool,
    crf: u32,
    preset: String,
    threads: usize,
    dump_frames: Vec<usize>,
    dump_dir: Option<String>,
}

#[derive(Clone)]
struct RawLensParams {
    l_norm_rays: [f32; N_RAYS],
    r_norm_rays: [f32; N_RAYS],
    l_ring: [[f32; 3]; N_RAYS],
    r_ring: [[f32; 3]; N_RAYS],
    l_veil: [f32; 3],
    r_veil: [f32; 3],
}

#[derive(Clone)]
struct StabLensParams {
    l_rays: [f32; N_RAYS],
    r_rays: [f32; N_RAYS],
    l_ring: [[f32; 3]; N_RAYS],
    r_ring: [[f32; 3]; N_RAYS],
    l_veil: [f32; 3],
    r_veil: [f32; 3],
}

struct SimFrameEntry {
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    cx: f32,
    cy: f32,
    roll: f32,
    scale: f32,
    rgb: Vec<f32>,
}

impl SimFrameEntry {
    fn sample_sim(&self, rel_x: f32, rel_y: f32, cur_roll: f32, cur_scale: f32) -> Option<[f32; 3]> {
        if self.rw < 2 || self.rh < 2 || cur_scale < 1.0 { return None; }
        let sc = self.scale / cur_scale;
        let da = self.roll - cur_roll;
        let (sin_a, cos_a) = da.sin_cos();
        let px = sc * (cos_a * rel_x - sin_a * rel_y);
        let py = sc * (sin_a * rel_x + cos_a * rel_y);
        let fx = (self.cx + px) - (self.x0 as f32);
        let fy = (self.cy + py) - (self.y0 as f32);
        if fx < 0.0 || fy < 0.0 || fx >= (self.rw - 1) as f32 || fy >= (self.rh - 1) as f32 {
            return None;
        }
        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let i00 = (iy * self.rw + ix) * 3;
        let i10 = i00 + 3;
        let i01 = ((iy + 1) * self.rw + ix) * 3;
        let i11 = i01 + 3;
        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let v0 = self.rgb[i00 + ch] * (1.0 - tx) + self.rgb[i10 + ch] * tx;
            let v1 = self.rgb[i01 + ch] * (1.0 - tx) + self.rgb[i11 + ch] * tx;
            out[ch] = v0 * (1.0 - ty) + v1 * ty;
        }
        Some(out)
    }
}

struct LensEmaState {
    valid: bool,
    hist: VecDeque<SimFrameEntry>,
}

impl LensEmaState {
    fn empty() -> Self {
        Self { valid: false, hist: VecDeque::with_capacity(6) }
    }
    fn reset(&mut self) {
        self.valid = false;
        self.hist.clear();
    }
}

struct LensRoiMask {
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    cx: f32,
    cy: f32,
    roll: f32,
    scale: f32,
    non_eye_w: Vec<f32>,
}

fn parse_args() -> Config {
    let args: Vec<String> = env::args().collect();
    let mut cfg = Config {
        input: String::new(),
        tracks: String::new(),
        output: String::new(),
        start_frame: None,
        end_frame: None,
        full: false,
        crf: 17,
        preset: "fast".to_string(),
        threads: thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
        dump_frames: Vec::new(),
        dump_dir: None,
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-V" => {
                println!("lens-redact {}", VERSION);
                std::process::exit(0);
            }
            "--input" | "-i" => { i += 1; cfg.input = args[i].clone(); }
            "--tracks" | "-t" => { i += 1; cfg.tracks = args[i].clone(); }
            "--output" | "-o" => { i += 1; cfg.output = args[i].clone(); }
            "--start-frame" => { i += 1; cfg.start_frame = Some(args[i].parse().unwrap()); }
            "--end-frame" => { i += 1; cfg.end_frame = Some(args[i].parse().unwrap()); }
            "--full" => { cfg.full = true; }
            "--crf" => { i += 1; cfg.crf = args[i].parse().unwrap(); }
            "--preset" => { i += 1; cfg.preset = args[i].clone(); }
            "--threads" => { i += 1; cfg.threads = args[i].parse().unwrap(); }
            "--dump-frames" => {
                i += 1;
                cfg.dump_frames = args[i].split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
            }
            "--dump-dir" => { i += 1; cfg.dump_dir = Some(args[i].clone()); }
            other => {
                eprintln!("Unknown arg: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if cfg.input.is_empty() || cfg.tracks.is_empty() || cfg.output.is_empty() {
        eprintln!("Usage: lens-redact --input <in.mp4> --tracks <tracks.txt> --output <out.mp4> [--full] [--start-frame N --end-frame N] [--crf 17] [--preset fast] [--version]");
        std::process::exit(2);
    }
    cfg
}

fn load_tracks(path: &str) -> (Meta, Vec<FrameTrack>) {
    let file = File::open(path).expect("Failed to open tracks file");
    let reader = BufReader::new(file);
    let mut lines = reader.lines();
    let header = lines.next().expect("Empty tracks file").unwrap();
    let hparts: Vec<&str> = header.split_whitespace().collect();
    assert_eq!(hparts[0], "META");
    let meta = Meta {
        width: hparts[1].parse().unwrap(),
        height: hparts[2].parse().unwrap(),
        fps: hparts[3].parse().unwrap(),
        fps_str: hparts[4].to_string(),
        n_frames: hparts[5].parse().unwrap(),
        has_audio: hparts[6] == "1",
        seg_start: hparts[7].parse().unwrap(),
        seg_end: hparts[8].parse().unwrap(),
    };

    let mut tracks = Vec::with_capacity(meta.n_frames);
    for line in lines {
        let l = line.unwrap();
        if l.trim().is_empty() { continue; }
        let p: Vec<f32> = l.split_whitespace().map(|s| s.parse::<f32>().unwrap()).collect();
        let valid = p[1] > 0.5;
        let mut l_eye = [(0.0f32, 0.0f32); 16];
        let mut r_eye = [(0.0f32, 0.0f32); 16];
        for k in 0..16 {
            l_eye[k] = (p[9 + 2 * k], p[9 + 2 * k + 1]);
            r_eye[k] = (p[41 + 2 * k], p[41 + 2 * k + 1]);
        }
        tracks.push(FrameTrack {
            valid,
            iod: p[2],
            l_iris: (p[3], p[4], p[5]),
            r_iris: (p[6], p[7], p[8]),
            l_eye,
            r_eye,
            skin_l_cheek: (p[73], p[74]),
            skin_r_cheek: (p[75], p[76]),
            skin_nose: (p[77], p[78]),
        });
    }
    (meta, tracks)
}

#[inline]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = clamp_f32((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn point_in_poly(px: f32, py: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-9) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn sample_skin_patch(frame: &[u8], w: usize, h: usize, pt: (f32, f32), rad: i32) -> Option<[f32; 3]> {
    let cx = pt.0.round() as i32;
    let cy = pt.1.round() as i32;
    let x0 = (cx - rad).max(0) as usize;
    let y0 = (cy - rad).max(0) as usize;
    let x1 = (cx + rad + 1).min(w as i32).max(0) as usize;
    let y1 = (cy + rad + 1).min(h as i32).max(0) as usize;
    if x1 <= x0 || y1 <= y0 { return None; }

    let mut sum_warm = [0.0f64; 3];
    let mut cnt_warm = 0usize;
    let mut sum_all = [0.0f64; 3];
    let mut cnt_all = 0usize;
    for y in y0..y1 {
        let row_off = y * w * 3;
        for x in x0..x1 {
            let off = row_off + x * 3;
            let r = frame[off] as f32;
            let g = frame[off + 1] as f32;
            let b = frame[off + 2] as f32;
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            if l > 35.0 && l < 235.0 {
                sum_all[0] += r as f64; sum_all[1] += g as f64; sum_all[2] += b as f64;
                cnt_all += 1;
            }
            if r > g + 2.0 && g > b + 1.0 && l > 38.0 && l < 235.0 {
                sum_warm[0] += r as f64;
                sum_warm[1] += g as f64;
                sum_warm[2] += b as f64;
                cnt_warm += 1;
            }
        }
    }
    let min_cnt = if rad < 8 { 5 } else { 15 };
    if cnt_warm >= min_cnt {
        let c = cnt_warm as f64;
        Some([(sum_warm[0] / c) as f32, (sum_warm[1] / c) as f32, (sum_warm[2] / c) as f32])
    } else if cnt_all >= min_cnt {
        // Fallback for cool/RGB streamer lighting where skin has less R-B separation
        let c = cnt_all as f64;
        Some([(sum_all[0] / c) as f32, (sum_all[1] / c) as f32, (sum_all[2] / c) as f32])
    } else {
        None
    }
}

fn compute_global_skin(frame: &[u8], w: usize, h: usize, tr: &FrameTrack) -> [f32; 3] {
    let rad = ((tr.iod * 0.045) as i32).clamp(4, 36);
    let pts = [
        (tr.skin_l_cheek.0, tr.skin_l_cheek.1 + tr.iod * 0.08),
        (tr.skin_r_cheek.0, tr.skin_r_cheek.1 + tr.iod * 0.08),
        tr.skin_nose,
    ];
    let mut acc = [0.0f32; 3];
    let mut cnt = 0.0f32;
    for p in pts {
        if let Some(rgb) = sample_skin_patch(frame, w, h, p, rad) {
            acc[0] += rgb[0]; acc[1] += rgb[1]; acc[2] += rgb[2];
            cnt += 1.0;
        }
    }
    if cnt > 0.0 {
        [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt]
    } else {
        [120.0, 76.0, 52.0]
    }
}

fn extend_eye_poly_for_lashes(eye: &[(f32, f32); 16], iod: f32) -> [(f32, f32); 16] {
    let mut out = *eye;
    let cy: f32 = eye.iter().map(|p| p.1).sum::<f32>() / 16.0;
    for p in out.iter_mut() {
        if p.1 < cy {
            p.1 -= 0.024 * iod;
        } else {
            p.1 += 0.006 * iod;
        }
    }
    out
}

/// Concave-safe narrow-notch bridging: ONLY bridges sharp inward notches (<= 21 deg wide)
/// caused by interior shadows or glare breaks, while preserving true concave lens curves
/// (such as wayfarer bottom-inner rims near the nose bridge).
fn bridge_narrow_notches(radii: &mut [f32; N_RAYS]) {
    let orig = *radii;
    for i in 0..N_RAYS {
        let mut best = orig[i];
        // Max span = 6 rays = 18 deg (strictly <= 20 deg)
        for dl in 1..=3usize {
            let rl = orig[(i + N_RAYS - dl) % N_RAYS];
            for dr in 1..=3usize {
                if dl + dr > 6 { continue; }
                let rr = orig[(i + dr) % N_RAYS];
                let min_end = rl.min(rr);
                if orig[i] < min_end * 0.90 {
                    let t = (dl as f32) / ((dl + dr) as f32);
                    let interp = rl * (1.0 - t) + rr * t;
                    if interp > best {
                        best = interp;
                    }
                }
            }
        }
        radii[i] = orig[i] * 0.25 + best * 0.75;
    }
}

fn cast_lens_rays(
    frame: &[u8],
    w: usize,
    h: usize,
    center: (f32, f32),
    eye_poly: &[(f32, f32); 16],
    iod: f32,
    skin_luma: f32,
    is_right_lens: bool,
) -> ([f32; N_RAYS], [f32; N_RAYS]) {
    let (cx, cy) = center;
    let rx_outer = 0.56 * iod;
    let rx_nasal = 0.54 * iod;
    let ry_up = 0.36 * iod;
    let ry_dn = 0.44 * iod;
    let req_consec = ((0.007 * iod).round() as i32).clamp(2, 5);
    let r_min_px = ((0.04 * iod).round() as i32).clamp(2, 10);
    let rim_back = ((0.003 * iod).round() as i32).clamp(1, 3);
    let rim_out_pad = ((0.015 * iod).round() as i32).clamp(3, 14);
    let exit_consec = if iod < 140.0 { 2 } else { 3 };

    let small_t = smoothstep(160.0, 70.0, iod);
    // Adaptive dark-rim threshold: works in bright studio light AND dim RGB streamer rooms
    let rim_luma_max = (skin_luma * 0.72).clamp(52.0, 102.0) + 10.0 * small_t;
    let rim_sat_max = 26.0 + 14.0 * small_t;

    let mut inner_radii = [0.0f32; N_RAYS];
    let mut outer_radii = [0.0f32; N_RAYS];

    for i in 0..N_RAYS {
        let ang = (i as f32) * (2.0 * std::f32::consts::PI / N_RAYS as f32);
        let dx = ang.cos();
        let dy = ang.sin();
        let is_nasal = (is_right_lens && dx < 0.0) || (!is_right_lens && dx > 0.0);
        let rx_lim = if is_nasal { rx_nasal } else { rx_outer };
        let ry_lim = if dy < 0.0 { ry_up } else { ry_dn };
        let denom = ((dx.abs() / rx_lim).powi(3) + (dy.abs() / ry_lim).powi(3)).powf(1.0 / 3.0);
        let r_max = (1.0 / denom.max(1e-5)).min(0.60 * iod);

        let mut r_start = ((0.08 * iod).round() as i32).max(r_min_px);
        let r_max_i = r_max.ceil() as i32;
        for r in r_min_px..r_max_i {
            let px = cx + dx * (r as f32);
            let py = cy + dy * (r as f32);
            if point_in_poly(px, py, eye_poly) {
                r_start = r + ((0.014 * iod).round() as i32).max(1);
            }
        }
        r_start = r_start.min(r_max_i - 2).max(r_min_px);

        let mut consec = 0i32;
        let mut hit_in = r_max * 0.80;
        let mut found_rim = false;
        let mut rim_end = hit_in + 0.06 * iod;

        for r in r_start..r_max_i {
            let xi = (cx + dx * (r as f32)).round() as i32;
            let yi = (cy + dy * (r as f32)).round() as i32;
            if xi < 0 || xi >= w as i32 || yi < 0 || yi >= h as i32 {
                hit_in = (r - 2).max(r_start) as f32;
                rim_end = hit_in;
                break;
            }
            let off = (yi as usize * w + xi as usize) * 3;
            let rf = frame[off] as f32;
            let gf = frame[off + 1] as f32;
            let bf = frame[off + 2] as f32;
            let luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
            let cmax = rf.max(gf).max(bf);
            let cmin = rf.min(gf).min(bf);
            let sat = cmax - cmin;

            let is_dark_rim = luma < rim_luma_max && sat < rim_sat_max && (bf - rf) < 18.0;
            if !found_rim {
                if is_dark_rim {
                    consec += 1;
                    if consec >= req_consec {
                        hit_in = ((r - req_consec - rim_back).max(r_start)) as f32;
                        found_rim = true;
                        consec = 0;
                    }
                } else {
                    consec = 0;
                }
            } else {
                if !is_dark_rim {
                    consec += 1;
                    if consec >= exit_consec {
                        rim_end = (r + rim_out_pad) as f32;
                        break;
                    }
                } else {
                    consec = 0;
                    rim_end = (r + rim_out_pad + 2) as f32;
                }
            }
        }
        inner_radii[i] = hit_in;
        outer_radii[i] = rim_end;
    }

    // Circular median filter (window 7 — preserves tighter corner curvature than 9)
    let mut med = [0.0f32; N_RAYS];
    let mut win = [0.0f32; 7];
    for i in 0..N_RAYS {
        for k in 0..7 {
            win[k] = inner_radii[(i + N_RAYS + k - 3) % N_RAYS];
        }
        win.sort_by(|a, b| a.partial_cmp(b).unwrap());
        med[i] = win[3];
    }

    // Concave-safe narrow-notch bridging (NEVER cuts across nose-bridge/bottom-inner curves!)
    bridge_narrow_notches(&mut med);

    // 1 pass of light circular Gaussian smoothing
    let mut cur = med;
    let mut nxt = [0.0f32; N_RAYS];
    let kw = [0.15f32, 0.20, 0.30, 0.20, 0.15];
    for i in 0..N_RAYS {
        let mut s = 0.0f32;
        for k in 0..5 {
            s += kw[k] * cur[(i + N_RAYS + k - 2) % N_RAYS];
        }
        nxt[i] = s;
    }
    cur = nxt;
    (cur, outer_radii)
}

fn sample_outer_ring_skin(
    frame: &[u8],
    w: usize,
    h: usize,
    center: (f32, f32),
    outer_radii: &[f32; N_RAYS],
    fallback: [f32; 3],
    iod: f32,
) -> [[f32; 3]; N_RAYS] {
    let (cx, cy) = center;
    let mut raw = [None::<[f32; 3]>; N_RAYS];
    let step_px = (0.004 * iod).clamp(1.0, 3.0);
    let min_hits = if iod < 120.0 { 1.0 } else { 2.0 };

    for i in 0..N_RAYS {
        let ang = (i as f32) * (2.0 * std::f32::consts::PI / N_RAYS as f32);
        let dx = ang.cos();
        let dy = ang.sin();
        let mut acc = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for step in 0..8 {
            let r = outer_radii[i] + (step as f32) * step_px;
            let xi = (cx + dx * r).round() as i32;
            let yi = (cy + dy * r).round() as i32;
            if xi < 0 || xi >= w as i32 || yi < 0 || yi >= h as i32 { break; }
            let off = (yi as usize * w + xi as usize) * 3;
            let rf = frame[off] as f32;
            let gf = frame[off + 1] as f32;
            let bf = frame[off + 2] as f32;
            let luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
            let is_warm_skin = rf > gf + 3.0 && gf > bf + 1.0 && luma > 38.0 && luma < 235.0;
            let is_rgb_lit_skin = (fallback[2] >= fallback[0] - 10.0) && luma > 42.0 && luma < 225.0 && (rf.max(gf).max(bf) - rf.min(gf).min(bf)) < 90.0;
            if is_warm_skin || is_rgb_lit_skin {
                acc[0] += rf; acc[1] += gf; acc[2] += bf;
                cnt += 1.0;
            }
        }
        if cnt >= min_hits {
            raw[i] = Some([acc[0] / cnt, acc[1] / cnt, acc[2] / cnt]);
        }
    }

    let mut filled = [fallback; N_RAYS];
    let mut valid_lumas: Vec<f32> = raw
        .iter()
        .filter_map(|opt| opt.map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]))
        .collect();
    if valid_lumas.is_empty() {
        return filled;
    }
    valid_lumas.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_luma = valid_lumas[valid_lumas.len() / 2];
    for slot in raw.iter_mut() {
        if let Some(c) = *slot {
            let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            if l < med_luma * 0.72 {
                *slot = None;
            }
        }
    }
    let valid_idxs: Vec<usize> = (0..N_RAYS).filter(|&i| raw[i].is_some()).collect();
    if valid_idxs.is_empty() {
        return filled;
    }
    for i in 0..N_RAYS {
        if let Some(c) = raw[i] {
            filled[i] = c;
        } else {
            let mut prev_d = N_RAYS;
            let mut prev_c = fallback;
            let mut next_d = N_RAYS;
            let mut next_c = fallback;
            for d in 1..N_RAYS {
                if let Some(c) = raw[(i + N_RAYS - d) % N_RAYS] { prev_d = d; prev_c = c; break; }
            }
            for d in 1..N_RAYS {
                if let Some(c) = raw[(i + d) % N_RAYS] { next_d = d; next_c = c; break; }
            }
            let t = (prev_d as f32) / ((prev_d + next_d).max(1) as f32);
            filled[i] = [
                prev_c[0] * (1.0 - t) + next_c[0] * t,
                prev_c[1] * (1.0 - t) + next_c[1] * t,
                prev_c[2] * (1.0 - t) + next_c[2] * t,
            ];
        }
    }

    let mut cur = filled;
    let mut nxt = [fallback; N_RAYS];
    for _ in 0..6 {
        for i in 0..N_RAYS {
            let p = cur[(i + N_RAYS - 1) % N_RAYS];
            let c = cur[i];
            let n = cur[(i + 1) % N_RAYS];
            for ch in 0..3 {
                nxt[i][ch] = 0.25 * p[ch] + 0.50 * c[ch] + 0.25 * n[ch];
            }
        }
        cur = nxt;
    }
    cur
}

fn estimate_eye_veil(
    frame: &[u8],
    w: usize,
    h: usize,
    eye_poly: &[(f32, f32); 16],
) -> [f32; 3] {
    let mut min_x = w as f32;
    let mut max_x = 0.0f32;
    let mut min_y = h as f32;
    let mut max_y = 0.0f32;
    for &(px, py) in eye_poly.iter() {
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let x0 = (min_x.floor() as i32).max(0) as usize;
    let y0 = (min_y.floor() as i32).max(0) as usize;
    let x1 = (max_x.ceil() as i32).min(w as i32).max(0) as usize;
    let y1 = (max_y.ceil() as i32).min(h as i32).max(0) as usize;
    let mut hist_r = [0u32; 256];
    let mut hist_g = [0u32; 256];
    let mut hist_b = [0u32; 256];
    let mut cnt = 0u32;
    for gy in y0..y1 {
        let row_off = gy * w * 3;
        for gx in x0..x1 {
            if point_in_poly(gx as f32 + 0.5, gy as f32 + 0.5, eye_poly) {
                let off = row_off + gx * 3;
                hist_r[frame[off] as usize] += 1;
                hist_g[frame[off + 1] as usize] += 1;
                hist_b[frame[off + 2] as usize] += 1;
                cnt += 1;
            }
        }
    }
    let p5_r = percentile_from_hist(&hist_r, cnt, 0.05);
    let p5_g = percentile_from_hist(&hist_g, cnt, 0.05);
    let p5_b = percentile_from_hist(&hist_b, cnt, 0.05);
    [(p5_r - 20.0).max(0.0), (p5_g - 16.0).max(0.0), (p5_b - 14.0).max(0.0)]
}

fn box_blur_2d(src: &[f32], w: usize, h: usize, rad: usize) -> Vec<f32> {
    if rad == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let inv = 1.0 / ((2 * rad + 1) as f32);

    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -(rad as i32)..=(rad as i32) {
            sum += src[row + dx.clamp(0, (w - 1) as i32) as usize];
        }
        for x in 0..w {
            tmp[row + x] = sum * inv;
            let x_out = (x as i32 - rad as i32).clamp(0, (w - 1) as i32) as usize;
            let x_in = (x as i32 + rad as i32 + 1).clamp(0, (w - 1) as i32) as usize;
            sum += src[row + x_in] - src[row + x_out];
        }
    }
    for x in 0..w {
        let mut sum = 0.0f32;
        for dy in -(rad as i32)..=(rad as i32) {
            sum += tmp[dy.clamp(0, (h - 1) as i32) as usize * w + x];
        }
        for y in 0..h {
            dst[y * w + x] = sum * inv;
            let y_out = (y as i32 - rad as i32).clamp(0, (h - 1) as i32) as usize;
            let y_in = (y as i32 + rad as i32 + 1).clamp(0, (h - 1) as i32) as usize;
            sum += tmp[y_in * w + x] - tmp[y_out * w + x];
        }
    }
    dst
}

#[inline]
fn coherent_grain(rel_x: i32, rel_y: i32) -> f32 {
    let mut h = (rel_x as u32).wrapping_mul(374761393)
        ^ (rel_y as u32).wrapping_mul(668265263);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    let u = ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0;
    (u - 0.5) * 2.6
}

fn percentile_from_hist(hist: &[u32; 256], total: u32, pct: f32) -> f32 {
    if total == 0 { return 0.0; }
    let target = ((total as f32) * pct) as u32;
    let mut acc = 0u32;
    for (v, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= target {
            return v as f32;
        }
    }
    255.0
}

fn chamfer_dist(seed: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1.0e9f32;
    let mut d = vec![inf; w * h];
    for i in 0..w * h {
        if seed[i] { d[i] = 0.0; }
    }
    let a = 3.0f32;
    let b = 4.0f32;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 { v = v.min(d[i - 1] + a); }
            if y > 0 {
                v = v.min(d[i - w] + a);
                if x > 0 { v = v.min(d[i - w - 1] + b); }
                if x + 1 < w { v = v.min(d[i - w + 1] + b); }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w { v = v.min(d[i + 1] + a); }
            if y + 1 < h {
                v = v.min(d[i + w] + a);
                if x + 1 < w { v = v.min(d[i + w + 1] + b); }
                if x > 0 { v = v.min(d[i + w - 1] + b); }
            }
            d[i] = v;
        }
    }
    for v in d.iter_mut() { *v /= 3.0; }
    d
}

#[inline]
fn raised_cosine(t: f32) -> f32 {
    let t = clamp_f32(t, 0.0, 1.0);
    0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

fn norm_blur(val: &[f32], wt: &[f32], w: usize, h: usize, rad: usize, passes: usize) -> Vec<f32> {
    let mut v: Vec<f32> = val.iter().zip(wt.iter()).map(|(a, b)| a * b).collect();
    let mut m = wt.to_vec();
    for _ in 0..passes {
        v = box_blur_2d(&v, w, h, rad);
        m = box_blur_2d(&m, w, h, rad);
    }
    for i in 0..v.len() {
        v[i] = if m[i] > 1e-4 { v[i] / m[i] } else { 0.0 };
    }
    v
}

fn stabilize_params(
    buf: &VecDeque<RawLensParams>,
    center_pos: usize,
    iod: f32,
) -> StabLensParams {
    let len = buf.len();
    let idx_at = |offset: isize| -> usize {
        (center_pos as isize + offset).clamp(0, (len - 1) as isize) as usize
    };

    let g7 = [0.064759f32, 0.120985, 0.176033, 0.199471, 0.176033, 0.120985, 0.064759];
    let g7_sum: f32 = g7.iter().sum();
    let g9 = [0.026995f32, 0.064759, 0.120985, 0.176033, 0.199471, 0.176033, 0.120985, 0.064759, 0.026995];
    let g9_sum: f32 = g9.iter().sum();

    let mut l_rays = [0.0f32; N_RAYS];
    let mut r_rays = [0.0f32; N_RAYS];

    let mut l_med = [[0.0f32; N_RAYS]; 7];
    let mut r_med = [[0.0f32; N_RAYS]; 7];
    for (ui, u) in (-3isize..=3isize).enumerate() {
        let mut wl = [0.0f32; 7];
        let mut wr = [0.0f32; 7];
        for k in 0..N_RAYS {
            for (wi, d) in (-3isize..=3isize).enumerate() {
                let p = &buf[idx_at(u + d)];
                wl[wi] = p.l_norm_rays[k];
                wr[wi] = p.r_norm_rays[k];
            }
            wl.sort_by(|a, b| a.partial_cmp(b).unwrap());
            wr.sort_by(|a, b| a.partial_cmp(b).unwrap());
            l_med[ui][k] = wl[3];
            r_med[ui][k] = wr[3];
        }
    }
    for k in 0..N_RAYS {
        let mut sl = 0.0f32;
        let mut sr = 0.0f32;
        for ui in 0..7 {
            sl += g7[ui] * l_med[ui][k];
            sr += g7[ui] * r_med[ui][k];
        }
        l_rays[k] = (sl / g7_sum) * iod;
        r_rays[k] = (sr / g7_sum) * iod;
    }

    let mut l_ring = [[0.0f32; 3]; N_RAYS];
    let mut r_ring = [[0.0f32; 3]; N_RAYS];
    let mut l_veil = [0.0f32; 3];
    let mut r_veil = [0.0f32; 3];
    for (gi, d) in (-4isize..=4isize).enumerate() {
        let w = g9[gi] / g9_sum;
        let p = &buf[idx_at(d)];
        for k in 0..N_RAYS {
            for ch in 0..3 {
                l_ring[k][ch] += w * p.l_ring[k][ch];
                r_ring[k][ch] += w * p.r_ring[k][ch];
            }
        }
        for ch in 0..3 {
            l_veil[ch] += w * p.l_veil[ch];
            r_veil[ch] += w * p.r_veil[ch];
        }
    }

    StabLensParams { l_rays, r_rays, l_ring, r_ring, l_veil, r_veil }
}

fn process_single_lens(
    frame: &mut [u8],
    w: usize,
    h: usize,
    center: (f32, f32),
    iris: (f32, f32, f32),
    eye_poly_raw: &[(f32, f32); 16],
    rays: &[f32; N_RAYS],
    ring_skin: &[[f32; 3]; N_RAYS],
    veil: [f32; 3],
    iod: f32,
    roll: f32,
) -> Option<LensRoiMask> {
    let (cx, cy) = center;
    let pad_px = (0.014 * iod).clamp(4.0, 10.0);
    let max_r = rays.iter().cloned().fold(0.0f32, f32::max) + pad_px;
    let x0 = ((cx - max_r).floor() as i32).max(0) as usize;
    let y0 = ((cy - max_r).floor() as i32).max(0) as usize;
    let x1 = ((cx + max_r).ceil() as i32).min(w as i32) as usize;
    let y1 = ((cy + max_r).ceil() as i32).min(h as i32) as usize;
    if x1 <= x0 || y1 <= y0 { return None; }
    let rw = x1 - x0;
    let rh = y1 - y0;
    let n = rw * rh;

    let mut ring_mean = [0.0f32; 3];
    for c in ring_skin.iter() {
        ring_mean[0] += c[0]; ring_mean[1] += c[1]; ring_mean[2] += c[2];
    }
    ring_mean[0] /= N_RAYS as f32;
    ring_mean[1] /= N_RAYS as f32;
    ring_mean[2] /= N_RAYS as f32;
    let g_over_r = ring_mean[1] / ring_mean[0].max(1.0);
    let b_over_r = ring_mean[2] / ring_mean[0].max(1.0);
    let l_skin_lens = 0.299 * ring_mean[0] + 0.587 * ring_mean[1] + 0.114 * ring_mean[2];
    let skin_rb = (ring_mean[0] - ring_mean[2]).max(10.0);

    let inv_two_pi = (N_RAYS as f32) / (2.0 * std::f32::consts::PI);

    // 1. Precompute ROI luma, dark-rim candidate mask, polar boundary, eye polygon, and outer-rim skin field
    let small_t = smoothstep(160.0, 70.0, iod);
    let rim_luma_cut = (l_skin_lens * 0.72).clamp(52.0, 105.0) + 10.0 * small_t;
    let rim_sat_cut = 28.0 + 14.0 * small_t;

    let mut roi_luma = vec![0.0f32; n];
    let mut is_rim = vec![false; n];
    let mut outside_poly = vec![false; n];
    let mut eye_bin = vec![false; n];
    let mut lash_like = vec![false; n];
    let mut rim_field = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];

    for ry in 0..rh {
        let gy = y0 + ry;
        let dy = (gy as f32) - cy;
        let row_off = gy * w * 3;
        for rx in 0..rw {
            let gx = x0 + rx;
            let dx = (gx as f32) - cx;
            let idx = ry * rw + rx;
            let off = row_off + gx * 3;
            let r0 = frame[off] as f32;
            let g0 = frame[off + 1] as f32;
            let b0 = frame[off + 2] as f32;
            let l0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0;
            let sat0 = r0.max(g0).max(b0) - r0.min(g0).min(b0);
            roi_luma[idx] = l0;
            is_rim[idx] = l0 < rim_luma_cut && sat0 < rim_sat_cut && (b0 - r0) < 18.0;
            lash_like[idx] = l0 < 0.62 * l_skin_lens && b0 < r0 + 14.0;

            let dist = (dx * dx + dy * dy).sqrt();
            let mut ang = dy.atan2(dx);
            if ang < 0.0 { ang += 2.0 * std::f32::consts::PI; }
            let fidx = ang * inv_two_pi;
            let i0 = (fidx.floor() as usize) % N_RAYS;
            let i1 = (i0 + 1) % N_RAYS;
            let frac = fidx - fidx.floor();
            let r_lim = (rays[i0] * (1.0 - frac) + rays[i1] * frac).max(1.0);
            outside_poly[idx] = dist > r_lim;

            let r_norm = clamp_f32(dist / r_lim, 0.0, 1.0);
            let w_rad = r_norm * r_norm;
            let socket_shade = 0.96 + 0.04 * w_rad;
            for ch in 0..3 {
                let b = ring_skin[i0][ch] * (1.0 - frac) + ring_skin[i1][ch] * frac;
                rim_field[ch][idx] = (ring_mean[ch] * (1.0 - w_rad) + b * w_rad) * socket_shade;
            }

            if point_in_poly(gx as f32 + 0.5, gy as f32 + 0.5, eye_poly_raw) {
                eye_bin[idx] = true;
            }
        }
    }

    // 2. WATERTIGHT PER-FRAME DARK-RIM EXCLUSION GUARD:
    // Flood-fill dark neutral frame pixels connected to the outside of the polar boundary,
    // then flood-fill lens interior outward from the eye center stopping at that wall.
    // Even under rapid head tilt, the lens mask CANNOT cross the current frame's black rim!
    let mut rim_wall = vec![false; n];
    {
        let mut stack: Vec<usize> = Vec::new();
        for ry in 0..rh {
            for rx in 0..rw {
                let i = ry * rw + rx;
                if outside_poly[i] || rx == 0 || ry == 0 || rx + 1 == rw || ry + 1 == rh {
                    rim_wall[i] = true;
                    stack.push(i);
                }
            }
        }
        while let Some(i) = stack.pop() {
            let x = i % rw;
            let y = i / rw;
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < rw && ny < rh {
                    let j = ny * rw + nx;
                    if !rim_wall[j] && is_rim[j] && !eye_bin[j] {
                        rim_wall[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
    }

    let mut interior = vec![false; n];
    {
        let mut stack: Vec<usize> = Vec::new();
        // Seed from eye center + iris center + non-wall eye_bin pixels
        for &(sx, sy) in &[center, (iris.0, iris.1)] {
            let rx = (sx.round() as i32 - x0 as i32).clamp(0, (rw - 1) as i32) as usize;
            let ry = (sy.round() as i32 - y0 as i32).clamp(0, (rh - 1) as i32) as usize;
            let j = ry * rw + rx;
            if !rim_wall[j] {
                interior[j] = true;
                stack.push(j);
            }
        }
        for i in 0..n {
            if eye_bin[i] && !rim_wall[i] && !interior[i] {
                interior[i] = true;
                stack.push(i);
            }
        }
        while let Some(i) = stack.pop() {
            let x = i % rw;
            let y = i / rw;
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < rw && ny < rh {
                    let j = ny * rw + nx;
                    if !interior[j] && !rim_wall[j] {
                        interior[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
    }

    let not_interior: Vec<bool> = interior.iter().map(|&v| !v).collect();
    let d_wall = chamfer_dist(&not_interior, rw, rh);
    let inward_erode = (0.004 * iod).clamp(0.8, 2.0);
    let rim_feather = (0.005 * iod).clamp(1.2, 2.5);
    let mut m_lens = vec![0.0f32; n];
    for i in 0..n {
        m_lens[i] = smoothstep(inward_erode, inward_erode + rim_feather, d_wall[i]);
    }

    // 3. v6.0 Reflection- & Text-Only Targeting (S(x,y) in [0,1]) + Redaction-First Eye Override:
    //    - Computes continuous screen veil score, text/UI stroke density, and specular-bar density
    //    - Strict touch-nothing-else deadzone: clean skin, clean eye, clean temple arm stay 100% original
    //    - Clamped, floor-safe eye veil removal (zero black-patch crushing!)
    //    - Redaction-first over the eye: high-contrast text strokes or elongated specular bars override
    //      eye protection locally and inpaint smoothly from surrounding non-glare eye/socket pixels.
    let [veil_r, veil_g, veil_b] = veil;
    let v_min = veil_r.min(veil_g).min(veil_b).min(38.0);
    let v_g_ex = (veil_g - v_min).clamp(0.0, 48.0);
    let v_b_ex = (veil_b - v_min).clamp(0.0, 55.0);
    let eye_gain = 1.0 + 0.18 * (v_min / 255.0);

    let d_outside = chamfer_dist(&interior, rw, rh);
    let out_sample_rad = (0.11 * iod).clamp(4.0, 48.0);
    let roi_luma_s = box_blur_2d(&roi_luma, rw, rh, ((0.014 * iod) as usize).clamp(1, 5));

    let mut refl_raw = vec![0.0f32; n];
    let mut text_raw = vec![0.0f32; n];
    let mut spec_raw = vec![0.0f32; n];
    let mut dark_struct = vec![0.0f32; n];
    let mut dark_glare_buf = vec![0.0f32; n];
    let mut corr = vec![[0.0f32; 3]; n];
    let mut t_sub = vec![[0.0f32; 3]; n];

    for ry in 0..rh {
        let row_off = (y0 + ry) * w * 3;
        let ry_up = ry.saturating_sub(1);
        let ry_dn = (ry + 1).min(rh - 1);
        for rx in 0..rw {
            let idx = ry * rw + rx;
            if m_lens[idx] <= 0.001 { continue; }
            let rx_lt = rx.saturating_sub(1);
            let rx_rt = (rx + 1).min(rw - 1);
            let off = row_off + (x0 + rx) * 3;
            let r0 = frame[off] as f32;
            let g0 = frame[off + 1] as f32;
            let b0 = frame[off + 2] as f32;
            let luma0 = roi_luma[idx];
            let l_exp = (0.299 * rim_field[0][idx] + 0.587 * rim_field[1][idx] + 0.114 * rim_field[2][idx]).max(25.0);

            // Safe, floor-clamped eye-region diffuse veil removal (never crushes dark pixels to black!)
            let er = (r0 - v_min * 0.65).max(r0 * 0.55) * eye_gain;
            let mut eg = (g0 - v_min * 0.65 - v_g_ex * 0.52).max(g0 * 0.50) * eye_gain;
            let mut eb = (b0 - v_min * 0.65 - v_b_ex * 0.56).max(b0 * 0.48) * eye_gain;
            let ex_g_eye = (eg - er * 1.04).max(0.0);
            let ex_b_eye = (eb - er * 1.02).max(0.0);
            eg = (eg - ex_g_eye * 0.45).max(er * g_over_r * 0.96).max(g0 * 0.45);
            eb = (eb - ex_b_eye * 0.55).max(er * b_over_r * 0.96).max(b0 * 0.42);
            corr[idx] = [clamp_f32(er, 0.0, 255.0), clamp_f32(eg, 0.0, 255.0), clamp_f32(eb, 0.0, 255.0)];

            // Dark real-world structure weight (glasses temple arm, dark lashes/hair)
            let r_exp = rim_field[0][idx].max(25.0);
            let w_dark_r = smoothstep(r_exp * 0.74, r_exp * 0.46, r0);
            let w_dark_l = smoothstep(l_exp * 0.90, l_exp * 0.60, luma0);
            let ds = (w_dark_r * w_dark_l).clamp(0.0, 1.0);
            dark_struct[idx] = ds;

            let ex_g_skin = (g0 - r0 * g_over_r).max(0.0);
            let ex_b_skin = (b0 - r0 * b_over_r).max(0.0);
            let ex_g_dark = (g0 - r0 * 1.04).max(0.0);
            let ex_b_dark = (b0 - r0 * 1.05).max(0.0);
            dark_glare_buf[idx] = smoothstep(2.0, 10.0, ex_g_dark.max(ex_b_dark));

            let sub_r = v_min * (0.42 + 0.28 * ds);
            let sub_g = sub_r + ex_g_skin * (1.0 - ds) * 0.78 + ex_g_dark * ds * 0.92;
            let sub_b = sub_r + ex_b_skin * (1.0 - ds) * 0.85 + ex_b_dark * ds * 0.95;
            t_sub[idx] = [
                clamp_f32(r0 - sub_r, 0.0, 255.0),
                clamp_f32(g0 - sub_g, 0.0, 255.0),
                clamp_f32(b0 - sub_b, 0.0, 255.0),
            ];

            // Screen emission cues: cool cyan/blue/green + luminance lift + desaturation + neon red/green glyphs
            let cool_anom = ex_b_skin.max(0.5 * (ex_g_skin + ex_b_skin));
            let lift = (luma0 - l_exp * 1.05).max(0.0);
            let desat = if luma0 > l_exp * 0.78 {
                (skin_rb * 0.58 - (r0 - b0)).max(0.0)
            } else {
                0.0
            };
            let neon_red = (r0 - g0.max(b0) - skin_rb * 1.35).max(0.0);
            let neon_grn = (g0 - r0 * g_over_r * 1.20).max(0.0);
            let screen_chroma = cool_anom.max(neon_red * 0.85).max(neon_grn * 0.95);

            // Oriented stroke + local high-frequency text evidence
            let gx_abs = (roi_luma[ry * rw + rx_rt] - roi_luma[ry * rw + rx_lt]).abs() * 0.5;
            let gy_abs = (roi_luma[ry_dn * rw + rx] - roi_luma[ry_up * rw + rx]).abs() * 0.5;
            let hf_dev = (luma0 - roi_luma_s[idx]).abs();
            let stroke = gx_abs.max(gy_abs).max(hf_dev * 1.15);

            let text_boost = if (screen_chroma > 3.0 || lift > 3.5 || desat > 4.0) && stroke > 3.0 {
                (stroke - 3.0).min(16.0) * 0.80
            } else {
                0.0
            };

            let score = (cool_anom * 1.15 + lift * 0.90 + desat * 0.55 + neon_red * 0.75 + neon_grn * 0.80 + text_boost).max(0.0);
            refl_raw[idx] = (score / (score + 11.0)).powf(1.25);

            // High-contrast Text/UI stroke evidence for redaction-first override
            let scr_sig = screen_chroma.max(lift).max(desat);
            text_raw[idx] = if scr_sig > 12.0 && stroke > 11.0 {
                smoothstep(11.0, 26.0, stroke) * smoothstep(12.0, 30.0, scr_sig)
            } else {
                0.0
            };

            // Bright opaque specular bar (e.g. white/neutral monitor glare bar crossing eye,
            // NOT diffuse cyan veil over a bright eye!)
            let spec_thr = (l_exp * 1.65).clamp(172.0, 228.0);
            let min_ch = r0.min(g0).min(b0);
            let max_ch = r0.max(g0).max(b0);
            let sat_ok = smoothstep(75.0, 42.0, max_ch - min_ch);
            let min_thr = (l_exp * 1.32).clamp(142.0, 202.0);
            spec_raw[idx] = smoothstep(spec_thr, spec_thr + 32.0, luma0)
                * smoothstep(min_thr, min_thr + 28.0, min_ch)
                * sat_ok;
        }
    }

    // Spatial smoothing of continuous reflection, text-stroke density, and specular-bar density fields
    let refl_s = {
        let rr = ((0.014 * iod) as usize).clamp(2, 12);
        let b1 = box_blur_2d(&refl_raw, rw, rh, rr);
        box_blur_2d(&b1, rw, rh, rr)
    };
    let text_dens = {
        let tr_rad = ((0.032 * iod) as usize).clamp(2, 14);
        let b1 = box_blur_2d(&text_raw, rw, rh, tr_rad);
        box_blur_2d(&b1, rw, rh, tr_rad)
    };
    let spec_dens = {
        let sr_rad = ((0.042 * iod) as usize).clamp(3, 16);
        let b1 = box_blur_2d(&spec_raw, rw, rh, sr_rad);
        box_blur_2d(&b1, rw, rh, sr_rad)
    };
    let dark_s = {
        let dr = ((0.006 * iod) as usize).clamp(1, 5);
        box_blur_2d(&dark_struct, rw, rh, dr)
    };

    // 4. Tight Eye-Protection Mask + Redaction-First Eye Override
    let d_eye_poly = chamfer_dist(&eye_bin, rw, rh);
    let expand = (0.040 * iod).clamp(3.0, 24.0);
    let feather = (0.032 * iod).clamp(2.5, 18.0);
    let lash_expand = (0.085 * iod).clamp(5.0, 42.0);

    let mut lash_like = vec![false; n];
    let mut lash_conn = vec![false; n];
    let mut lq: VecDeque<usize> = VecDeque::new();
    for i in 0..n {
        if interior[i] && d_eye_poly[i] <= lash_expand {
            if eye_bin[i] {
                lash_conn[i] = true;
                lq.push_back(i);
            } else if roi_luma[i] < l_skin_lens * 0.68 {
                lash_like[i] = true;
            }
        }
    }
    while let Some(cur) = lq.pop_front() {
        let ry = cur / rw;
        let rx = cur % rw;
        let nbrs = [
            if rx > 0 { Some(cur - 1) } else { None },
            if rx + 1 < rw { Some(cur + 1) } else { None },
            if ry > 0 { Some(cur - rw) } else { None },
            if ry + 1 < rh { Some(cur + rw) } else { None },
        ];
        for opt in nbrs.iter().flatten() {
            let ni = *opt;
            if !lash_conn[ni] && lash_like[ni] && d_eye_poly[ni] <= lash_expand {
                lash_conn[ni] = true;
                lq.push_back(ni);
            }
        }
    }

    let mut prot = vec![false; n];
    for i in 0..n {
        if eye_bin[i] || lash_conn[i] {
            prot[i] = true;
        } else if d_eye_poly[i] <= expand {
            if refl_s[i] < 0.26 && !lash_like[i] {
                prot[i] = true;
            }
        }
    }
    let d_prot = chamfer_dist(&prot, rw, rh);
    let mut w_eye_buf = vec![0.0f32; n];
    for i in 0..n {
        w_eye_buf[i] = if prot[i] { 1.0 } else { raised_cosine(d_prot[i] / feather) };
    }

    // Eye override: triggers on sustained text clusters OR elongated specular bars (ignores tiny catchlights!)
    let mut eye_ov_raw = vec![0.0f32; n];
    let mut has_eye_ov = false;
    for i in 0..n {
        if !interior[i] || w_eye_buf[i] <= 0.02 { continue; }
        let spec_bar = spec_raw[i] * smoothstep(0.10, 0.25, spec_dens[i]);
        let text_ov = smoothstep(0.32, 0.58, text_dens[i]);
        let ov = spec_bar.max(text_ov);
        if ov > 0.04 { has_eye_ov = true; }
        eye_ov_raw[i] = ov;
    }
    let eye_ov = if has_eye_ov {
        let ov_rad = ((0.018 * iod) as usize).clamp(1, 7);
        let b1 = box_blur_2d(&eye_ov_raw, rw, rh, ov_rad);
        let b2 = box_blur_2d(&b1, rw, rh, ov_rad);
        b2.into_iter().map(|v| (v * 1.75).clamp(0.0, 1.0)).collect::<Vec<f32>>()
    } else {
        vec![0.0f32; n]
    };

    // Normalized-convolution local eye/socket inpaint field (only computed when eye_ov is active!)
    let mut eye_inpaint = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    let mut eye_cov = vec![0.0f32; n];
    if has_eye_ov {
        let mut eye_clean_w = vec![0.0f32; n];
        for i in 0..n {
            if interior[i] && m_lens[i] > 0.2 {
                let cw = (1.0 - eye_ov[i]).powf(2.0) * (1.0 - smoothstep(0.50, 0.88, refl_s[i]) * 0.60);
                eye_clean_w[i] = cw;
            }
        }
        let rad_ei = ((0.042 * iod) as usize).clamp(3, 18);
        eye_cov = eye_clean_w.clone();
        for _ in 0..3 { eye_cov = box_blur_2d(&eye_cov, rw, rh, rad_ei); }
        for ch in 0..3 {
            let vals: Vec<f32> = corr.iter().map(|c| c[ch]).collect();
            eye_inpaint[ch] = norm_blur(&vals, &eye_clean_w, rw, rh, rad_ei, 3);
        }
    }

    // 5. Fine Multi-Scale Localized Ambient-Skin Field
    let mut anchor_w = vec![0.0f32; n];
    let mut anchor_src = vec![[0.0f32; 3]; n];
    for ry in 0..rh {
        let row_off = (y0 + ry) * w * 3;
        for rx in 0..rw {
            let i = ry * rw + rx;
            let off = row_off + (x0 + rx) * 3;
            let orig = [frame[off] as f32, frame[off + 1] as f32, frame[off + 2] as f32];
            let l0 = roi_luma[i];

            if interior[i] && m_lens[i] > 0.35 && !prot[i] && dark_s[i] < 0.25 {
                if refl_s[i] < 0.32 && text_dens[i] < 0.14 && l0 > l_skin_lens * 0.42 && l0 < l_skin_lens * 1.55 {
                    let w_clean = ((0.32 - refl_s[i]) / 0.32).clamp(0.0, 1.0);
                    anchor_w[i] = w_clean;
                    anchor_src[i] = orig;
                } else if d_prot[i] > 0.008 * iod && d_prot[i] < feather * 1.15 && eye_ov[i] < 0.15 {
                    let c = corr[i];
                    let lc = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    let w_l = smoothstep(l_skin_lens * 0.45, l_skin_lens * 0.68, lc)
                        * smoothstep(l_skin_lens * 1.45, l_skin_lens * 1.22, lc);
                    anchor_w[i] = 0.55 * w_l;
                    anchor_src[i] = c;
                }
            } else if !interior[i] && !is_rim[i] && d_outside[i] > 1.5 && d_outside[i] <= out_sample_rad {
                if l0 > l_skin_lens * 0.38 && l0 < l_skin_lens * 1.60 {
                    anchor_w[i] = 0.65;
                    anchor_src[i] = orig;
                }
            }
        }
    }

    let rad_fine = ((0.025 * iod) as usize).clamp(2, 22);
    let rad_med = ((0.055 * iod) as usize).clamp(4, 44);
    let mut fine_field = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    let mut med_field = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    let mut fine_cov = anchor_w.clone();
    let mut med_cov = anchor_w.clone();
    for _ in 0..2 { fine_cov = box_blur_2d(&fine_cov, rw, rh, rad_fine); }
    for _ in 0..3 { med_cov = box_blur_2d(&med_cov, rw, rh, rad_med); }
    for ch in 0..3 {
        let vals: Vec<f32> = anchor_src.iter().map(|c| c[ch]).collect();
        fine_field[ch] = norm_blur(&vals, &anchor_w, rw, rh, rad_fine, 2);
        med_field[ch] = norm_blur(&vals, &anchor_w, rw, rh, rad_med, 3);
    }

    // 6. v6.0 Strict Reflection- & Text-Only Composite
    let mut non_eye_w = vec![0.0f32; n];
    let veil_level = smoothstep(2.0, 10.0, v_min + v_g_ex + v_b_ex);
    for ry in 0..rh {
        let gy = y0 + ry;
        let row_off = gy * w * 3;
        let rel_y = (gy as f32 - cy).round() as i32;
        for rx in 0..rw {
            let idx = ry * rw + rx;
            let ml = m_lens[idx];
            if ml <= 0.001 { continue; }
            let gx = x0 + rx;
            let off = row_off + gx * 3;

            let wf = smoothstep(0.015, 0.14, fine_cov[idx]);
            let wm = smoothstep(0.015, 0.18, med_cov[idx]);
            let rel_x = (gx as f32 - cx).round() as i32;
            let grain = coherent_grain(rel_x, rel_y);

            let mut rec = [0.0f32; 3];
            for ch in 0..3 {
                let gsc = if ch == 0 { 1.0 } else if ch == 1 { 0.85 } else { 0.70 };
                let base_med = rim_field[ch][idx] * (1.0 - wm) + med_field[ch][idx] * wm;
                let loc = base_med * (1.0 - wf * 0.78) + fine_field[ch][idx] * (wf * 0.78);
                rec[ch] = clamp_f32(loc + grain * gsc, 0.0, 255.0);
            }

            let we = w_eye_buf[idx];
            let rs = refl_s[idx];
            let td = text_dens[idx];
            let ds = dark_s[idx];
            let eo = eye_ov[idx];

            // Strict touch-nothing-else gate S(x,y): clean pixels stay 100% original!
            let s_total = rs.max(td * 1.45).max(eo).clamp(0.0, 1.0);
            let touch_gate = smoothstep(0.05, 0.14, s_total);

            let w_sub = ((rs * 1.45 + ds * dark_glare_buf[idx] * 0.85).clamp(0.0, 1.0)) * touch_gate;
            let w_fill = smoothstep(0.14, 0.56, rs.max(td * 1.55)) * (1.0 - ds);

            non_eye_w[idx] = ml * (1.0 - we * (1.0 - eo)).powf(1.2) * (0.20 + 0.80 * (w_fill.max(rs * 0.75).max(eo))) * touch_gate;

            let ec = smoothstep(0.02, 0.16, eye_cov[idx]);
            let eye_touch = veil_level.max(touch_gate).max(eo);

            for ch in 0..3 {
                let o = frame[off + ch] as f32;
                let after_sub = o + (t_sub[idx][ch] - o) * w_sub;
                let non_eye_val = after_sub + (rec[ch] - after_sub) * w_fill;
                let ei_val = rec[ch] * (1.0 - ec) + eye_inpaint[ch][idx] * ec;
                let eye_val = corr[idx][ch] + (ei_val - corr[idx][ch]) * eo;
                let eye_final = o + (eye_val - o) * eye_touch;
                let l = non_eye_val + (eye_final - non_eye_val) * we;
                frame[off + ch] = clamp_f32(o + (l - o) * ml, 0.0, 255.0).round() as u8;
            }
        }
    }

    Some(LensRoiMask { x0, y0, rw, rh, cx, cy, roll, scale: iod, non_eye_w })
}

fn apply_eye_aligned_ema(
    frame: &mut [u8],
    w: usize,
    mask: &LensRoiMask,
    state: &mut LensEmaState,
) {
    let mut new_rgb = vec![0.0f32; mask.rw * mask.rh * 3];
    // Exponentially decaying temporal kernel over up to 5 similarity-aligned past frames
    const HIST_W: [f32; 5] = [0.42, 0.26, 0.16, 0.10, 0.06];

    for ry in 0..mask.rh {
        let gy = mask.y0 + ry;
        let row_off = gy * w * 3;
        let rel_y = (gy as f32) - mask.cy;
        for rx in 0..mask.rw {
            let idx = ry * mask.rw + rx;
            let gx = mask.x0 + rx;
            let off = row_off + gx * 3;
            let cur = [frame[off] as f32, frame[off + 1] as f32, frame[off + 2] as f32];
            let nw = mask.non_eye_w[idx];
            let mut out = cur;

            if nw > 0.02 && state.valid && !state.hist.is_empty() {
                let rel_x = (gx as f32) - mask.cx;
                let mut acc = [0.0f32; 3];
                let mut w_sum = 0.0f32;
                for (hi, entry) in state.hist.iter().rev().take(5).enumerate() {
                    if let Some(prev) = entry.sample_sim(rel_x, rel_y, mask.roll, mask.scale) {
                        let diff = (cur[0] - prev[0]).abs()
                            .max((cur[1] - prev[1]).abs())
                            .max((cur[2] - prev[2]).abs());
                        let guard = smoothstep(34.0, 10.0, diff);
                        let wt = HIST_W[hi] * guard;
                        if wt > 1e-4 {
                            acc[0] += prev[0] * wt;
                            acc[1] += prev[1] * wt;
                            acc[2] += prev[2] * wt;
                            w_sum += wt;
                        }
                    }
                }
                if w_sum > 1e-4 {
                    let alpha = (0.52 * nw * w_sum.min(1.0)).clamp(0.0, 0.62);
                    for ch in 0..3 {
                        let hist_val = acc[ch] / w_sum;
                        out[ch] = cur[ch] * (1.0 - alpha) + hist_val * alpha;
                        frame[off + ch] = clamp_f32(out[ch], 0.0, 255.0).round() as u8;
                    }
                }
            }
            let d = idx * 3;
            new_rgb[d] = out[0];
            new_rgb[d + 1] = out[1];
            new_rgb[d + 2] = out[2];
        }
    }

    state.valid = true;
    if state.hist.len() >= 5 {
        state.hist.pop_front();
    }
    state.hist.push_back(SimFrameEntry {
        x0: mask.x0,
        y0: mask.y0,
        rw: mask.rw,
        rh: mask.rh,
        cx: mask.cx,
        cy: mask.cy,
        roll: mask.roll,
        scale: mask.scale,
        rgb: new_rgb,
    });
}

fn write_ppm(path: &Path, rgb: &[u8], w: usize, h: usize) {
    let mut f = File::create(path).expect("create ppm");
    write!(f, "P6\n{} {}\n255\n", w, h).unwrap();
    f.write_all(rgb).unwrap();
}

fn extract_raw_params(frame: &[u8], w: usize, h: usize, tr: &FrameTrack) -> RawLensParams {
    if !tr.valid || tr.iod < 5.0 {
        return RawLensParams {
            l_norm_rays: [0.35; N_RAYS],
            r_norm_rays: [0.35; N_RAYS],
            l_ring: [[120.0, 76.0, 52.0]; N_RAYS],
            r_ring: [[120.0, 76.0, 52.0]; N_RAYS],
            l_veil: [0.0; 3],
            r_veil: [0.0; 3],
        };
    }
    let gskin = compute_global_skin(frame, w, h, tr);
    let skin_luma = 0.299 * gskin[0] + 0.587 * gskin[1] + 0.114 * gskin[2];
    let lc = (tr.l_iris.0, tr.l_iris.1 + 0.08 * tr.iod);
    let rc = (tr.r_iris.0, tr.r_iris.1 + 0.08 * tr.iod);
    let le_ext = extend_eye_poly_for_lashes(&tr.l_eye, tr.iod);
    let re_ext = extend_eye_poly_for_lashes(&tr.r_eye, tr.iod);
    let (li, lo) = cast_lens_rays(frame, w, h, lc, &le_ext, tr.iod, skin_luma, false);
    let (ri, ro) = cast_lens_rays(frame, w, h, rc, &re_ext, tr.iod, skin_luma, true);
    let mut l_norm = [0.0f32; N_RAYS];
    let mut r_norm = [0.0f32; N_RAYS];
    let inv_iod = 1.0 / tr.iod.max(1.0);
    for k in 0..N_RAYS {
        l_norm[k] = li[k] * inv_iod;
        r_norm[k] = ri[k] * inv_iod;
    }
    let l_ring = sample_outer_ring_skin(frame, w, h, lc, &lo, gskin, tr.iod);
    let r_ring = sample_outer_ring_skin(frame, w, h, rc, &ro, gskin, tr.iod);
    let l_veil = estimate_eye_veil(frame, w, h, &tr.l_eye);
    let r_veil = estimate_eye_veil(frame, w, h, &tr.r_eye);
    RawLensParams {
        l_norm_rays: l_norm,
        r_norm_rays: r_norm,
        l_ring,
        r_ring,
        l_veil,
        r_veil,
    }
}


// ---------------------------------------------------------------------------
// v5.1: Orphan reflection-lens rescue.
// When one eye is hidden behind an opaque screen reflection, face landmarks can
// place both eye tracks on the other lens, leaving the reflection-filled lens
// (and any readable text in it) untouched. Detect such lens interiors directly
// from pixels: a large, solid, rim-enclosed bright/screen-coloured region far
// from both tracked eyes. Then destroy all spatial detail inside it with a
// strong mask-normalized low-pass, keeping the lens colour and lighting.
// ---------------------------------------------------------------------------

fn morph_fast(src: &[u8], w: usize, h: usize, rad: usize, dilate: bool) -> Vec<u8> {
    if rad == 0 || w == 0 || h == 0 { return src.to_vec(); }
    let r = rad as i32;
    let mut tmp = vec![0u8; w * h];
    let mut dst = vec![0u8; w * h];
    // Horizontal 1D distance sweep: O(W*H) independent of radius
    for y in 0..h {
        let row = y * w;
        if dilate {
            let mut last = -(i32::MAX / 4);
            let mut dist = vec![i32::MAX / 2; w];
            for x in 0..w { if src[row + x] > 0 { last = x as i32; } dist[x] = x as i32 - last; }
            let mut last = i32::MAX / 4;
            for x in (0..w).rev() { if src[row + x] > 0 { last = x as i32; } dist[x] = dist[x].min(last - x as i32); }
            for x in 0..w { tmp[row + x] = if dist[x] <= r { 1 } else { 0 }; }
        } else {
            let mut last = -(i32::MAX / 4);
            let mut dist = vec![i32::MAX / 2; w];
            for x in 0..w { if src[row + x] == 0 { last = x as i32; } dist[x] = x as i32 - last; }
            let mut last = i32::MAX / 4;
            for x in (0..w).rev() { if src[row + x] == 0 { last = x as i32; } dist[x] = dist[x].min(last - x as i32); }
            for x in 0..w {
                let db = (x as i32 + 1).min(w as i32 - x as i32);
                tmp[row + x] = if dist[x].min(db) > r { 1 } else { 0 };
            }
        }
    }
    // Vertical 1D distance sweep: O(W*H) independent of radius
    for x in 0..w {
        if dilate {
            let mut last = -(i32::MAX / 4);
            let mut dist = vec![i32::MAX / 2; h];
            for y in 0..h { if tmp[y * w + x] > 0 { last = y as i32; } dist[y] = y as i32 - last; }
            let mut last = i32::MAX / 4;
            for y in (0..h).rev() { if tmp[y * w + x] > 0 { last = y as i32; } dist[y] = dist[y].min(last - y as i32); }
            for y in 0..h { dst[y * w + x] = if dist[y] <= r { 1 } else { 0 }; }
        } else {
            let mut last = -(i32::MAX / 4);
            let mut dist = vec![i32::MAX / 2; h];
            for y in 0..h { if tmp[y * w + x] == 0 { last = y as i32; } dist[y] = y as i32 - last; }
            let mut last = i32::MAX / 4;
            for y in (0..h).rev() { if tmp[y * w + x] == 0 { last = y as i32; } dist[y] = dist[y].min(last - y as i32); }
            for y in 0..h {
                let db = (y as i32 + 1).min(h as i32 - y as i32);
                dst[y * w + x] = if dist[y].min(db) > r { 1 } else { 0 };
            }
        }
    }
    dst
}

struct UF { p: Vec<usize> }
impl UF {
    fn new(n: usize) -> Self { UF { p: (0..n).collect() } }
    fn find(&mut self, mut a: usize) -> usize {
        while self.p[a] != a { self.p[a] = self.p[self.p[a]]; a = self.p[a]; }
        a
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a); let rb = self.find(b);
        if ra != rb { self.p[rb] = ra; }
    }
}

fn label_components(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, usize) {
    let mut lab = vec![0u32; w * h];
    let mut uf = UF::new(1);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] == 0 { continue; }
            let l = if x > 0 { lab[i - 1] } else { 0 };
            let u = if y > 0 { lab[i - w] } else { 0 };
            if l == 0 && u == 0 {
                let id = uf.p.len();
                uf.p.push(id);
                lab[i] = id as u32;
            } else if l != 0 && u == 0 {
                lab[i] = l;
            } else if l == 0 && u != 0 {
                lab[i] = u;
            } else {
                lab[i] = l.min(u);
                if l != u { uf.union(l as usize, u as usize); }
            }
        }
    }
    let mut map = vec![0u32; uf.p.len()];
    let mut next = 0u32;
    for v in &mut lab {
        if *v == 0 { continue; }
        let r = uf.find(*v as usize);
        if map[r] == 0 { next += 1; map[r] = next; }
        *v = map[r];
    }
    (lab, next as usize)
}

fn fill_holes(mask: &mut [u8], w: usize, h: usize) {
    let mut vis = vec![false; w * h];
    let mut q: VecDeque<usize> = VecDeque::new();
    for x in 0..w {
        if mask[x] == 0 { vis[x] = true; q.push_back(x); }
        let b = (h - 1) * w + x;
        if mask[b] == 0 { vis[b] = true; q.push_back(b); }
    }
    for y in 0..h {
        let l = y * w;
        if mask[l] == 0 && !vis[l] { vis[l] = true; q.push_back(l); }
        let r = y * w + w - 1;
        if mask[r] == 0 && !vis[r] { vis[r] = true; q.push_back(r); }
    }
    while let Some(i) = q.pop_front() {
        let x = i % w; let y = i / w;
        let nbrs = [
            if x > 0 { Some(i - 1) } else { None },
            if x + 1 < w { Some(i + 1) } else { None },
            if y > 0 { Some(i - w) } else { None },
            if y + 1 < h { Some(i + w) } else { None },
        ];
        for n in nbrs.into_iter().flatten() {
            if mask[n] == 0 && !vis[n] { vis[n] = true; q.push_back(n); }
        }
    }
    for i in 0..w * h {
        if mask[i] == 0 && !vis[i] { mask[i] = 1; }
    }
}

fn convex_hull(pts: &mut Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    pts.sort_unstable();
    pts.dedup();
    if pts.len() <= 2 { return pts.clone(); }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| -> i64 {
        (a.0 - o.0) as i64 * (b.1 - o.1) as i64 - (a.1 - o.1) as i64 * (b.0 - o.0) as i64
    };
    let mut lo: Vec<(i32, i32)> = Vec::new();
    for &p in pts.iter() {
        while lo.len() >= 2 && cross(lo[lo.len() - 2], lo[lo.len() - 1], p) <= 0 { lo.pop(); }
        lo.push(p);
    }
    let mut hi: Vec<(i32, i32)> = Vec::new();
    for &p in pts.iter().rev() {
        while hi.len() >= 2 && cross(hi[hi.len() - 2], hi[hi.len() - 1], p) <= 0 { hi.pop(); }
        hi.push(p);
    }
    lo.pop(); hi.pop();
    lo.extend(hi);
    lo
}

fn fill_polygon(poly: &[(i32, i32)], w: usize, h: usize) -> Vec<u8> {
    let mut m = vec![0u8; w * h];
    if poly.len() < 3 { return m; }
    let miny = poly.iter().map(|p| p.1).min().unwrap().max(0) as usize;
    let maxy = poly.iter().map(|p| p.1).max().unwrap().min(h as i32 - 1) as usize;
    let mut xs: Vec<f32> = Vec::new();
    for y in miny..=maxy {
        xs.clear();
        let yf = y as f32 + 0.5;
        let mut j = poly.len() - 1;
        for i in 0..poly.len() {
            let (x1, y1) = (poly[i].0 as f32, poly[i].1 as f32);
            let (x2, y2) = (poly[j].0 as f32, poly[j].1 as f32);
            if (y1 > yf) != (y2 > yf) {
                xs.push(x1 + (yf - y1) * (x2 - x1) / (y2 - y1));
            }
            j = i;
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for pair in xs.chunks(2) {
            if pair.len() < 2 { break; }
            let x0 = (pair[0].ceil() as i32).max(0) as usize;
            let x1 = (pair[1].floor() as i32).min(w as i32 - 1) as usize;
            for x in x0..=x1 { m[y * w + x] = 1; }
        }
    }
    m
}

// Detect when MediaPipe collapses both eye points onto the SAME lens (e.g. when the other lens is
// occluded by an opaque screen reflection). Returns (keep_left, keep_right).
fn detect_collapsed_eyes(frame: &[u8], w: usize, h: usize, tr: &FrameTrack) -> (bool, bool) {
    if !tr.valid || tr.iod < 20.0 { return (true, true); }
    let (x1, y1) = (tr.l_iris.0, tr.l_iris.1);
    let (x2, y2) = (tr.r_iris.0, tr.r_iris.1);
    let dx = x2 - x1;
    let dy = y2 - y1;
    let dist = (dx * dx + dy * dy).sqrt().max(1.0);
    let nx = -dy / dist;
    let ny = dx / dist;

    let sample_luma = |fx: f32, fy: f32| -> f32 {
        let xi = (fx.round() as i32).clamp(0, w as i32 - 1) as usize;
        let yi = (fy.round() as i32).clamp(0, h as i32 - 1) as usize;
        let off = (yi * w + xi) * 3;
        0.299 * frame[off] as f32 + 0.587 * frame[off + 1] as f32 + 0.114 * frame[off + 2] as f32
    };

    let patch_mean = |cx: f32, cy: f32| -> f32 {
        let mut s = 0.0f32; let mut c = 0.0f32;
        for oy in -3..=3 {
            for ox in -3..=3 {
                s += sample_luma(cx + ox as f32, cy + oy as f32);
                c += 1.0;
            }
        }
        s / c.max(1.0)
    };

    let ends_mean = 0.5 * (patch_mean(x1, y1) + patch_mean(x2, y2));
    let mut mid_min = f32::MAX;
    for k in 0..32 {
        let t = 0.18 + 0.64 * (k as f32 / 31.0);
        let bx = x1 + dx * t;
        let by = y1 + dy * t;
        let v = (sample_luma(bx - nx * 3.0, by - ny * 3.0)
            + sample_luma(bx, by)
            + sample_luma(bx + nx * 3.0, by + ny * 3.0)) / 3.0;
        if v < mid_min { mid_min = v; }
    }
    let valley = (ends_mean - mid_min) / ends_mean.max(1.0);
    if valley >= 0.36 {
        return (true, true);
    }

    let eye_evidence = |cx: f32, cy: f32| -> (f32, f32) {
        let rad = (0.24 * tr.iod).clamp(8.0, 60.0) as i32;
        let x0 = (cx as i32 - rad).max(0) as usize;
        let x1b = (cx as i32 + rad).min(w as i32 - 1) as usize;
        let y0 = (cy as i32 - rad).max(0) as usize;
        let y1b = (cy as i32 + rad).min(h as i32 - 1) as usize;
        let mut hist = [0u32; 256];
        let mut tot = 0u32;
        let mut scl = 0u32;
        for yy in (y0..=y1b).step_by(2) {
            let row = yy * w * 3;
            for xx in (x0..=x1b).step_by(2) {
                let off = row + xx * 3;
                let r = frame[off] as f32; let g = frame[off + 1] as f32; let b = frame[off + 2] as f32;
                let lum = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0) as usize;
                hist[lum] += 1;
                tot += 1;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                if mx > 110.0 && (mx - mn) < 70.0 { scl += 1; }
            }
        }
        if tot == 0 { return (0.0, 0.0); }
        let contrast = percentile_from_hist(&hist, tot, 0.95) - percentile_from_hist(&hist, tot, 0.05);
        let scl_frac = scl as f32 / tot as f32;
        (contrast + 80.0 * scl_frac, contrast)
    };

    let (sl, cl) = eye_evidence(x1, y1);
    let (sr, cr) = eye_evidence(x2, y2);
    let (min_s, max_s) = (sl.min(sr), sl.max(sr).max(1.0));
    let (min_c, max_c) = (cl.min(cr), cl.max(cr));
    if min_s < 0.58 * max_s || (min_c < 48.0 && max_c > 62.0) {
        // Both eye points collapsed onto a single eye socket; skip invalid MediaPipe lens passes
        // so the visible eye stays 100% clean while orphan-lens redaction wipes the reflection lens.
        (false, false)
    } else {
        (true, true)
    }
}

// Fast 1/4-res orphan reflection-lens detector + cropped-ROI O(1) separable 3-pass box blur
fn redact_orphan_reflection_lenses_fast(frame: &mut [u8], w: usize, h: usize, tr: &FrameTrack, keep_l: bool, keep_r: bool) {
    if !tr.valid || tr.iod < 20.0 { return; }
    let ds: usize = if w >= 640 && h >= 360 { 4 } else { 2 };
    let dw = (w / ds).max(1);
    let dh = (h / ds).max(1);
    let dn = dw * dh;
    let iod_d = tr.iod / ds as f32;

    let mut mx_d = vec![0u8; dn];
    let mut scr_d = vec![0f32; dn];
    let mut hist = [0u32; 256];
    for dy in 0..dh {
        let sy = (dy * ds + ds / 2).min(h - 1);
        let row = sy * w * 3;
        for dx in 0..dw {
            let sx = (dx * ds + ds / 2).min(w - 1);
            let off = row + sx * 3;
            let r = frame[off]; let g = frame[off + 1]; let b = frame[off + 2];
            let m = r.max(g).max(b);
            mx_d[dy * dw + dx] = m;
            hist[m as usize] += 1;
            let br = b as f32 - r as f32;
            let gr = g as f32 - r as f32;
            let rb = r as f32 - b as f32 - 22.0;
            scr_d[dy * dw + dx] = br.max(gr * 0.95).max(rb * 0.7);
        }
    }

    let p60 = percentile_from_hist(&hist, dn as u32, 0.60);
    let thr = (0.9 * p60).max(28.0);
    let bin: Vec<u8> = mx_d.iter().map(|&v| if (v as f32) > thr { 1 } else { 0 }).collect();
    let k_rad = ((0.06 * iod_d).round() as usize).max(2);
    let closed = {
        let d = morph_fast(&bin, dw, dh, k_rad, true);
        morph_fast(&d, dw, dh, k_rad, false)
    };
    let (lab, count) = label_components(&closed, dw, dh);
    if count == 0 { return; }

    let mut eyes_d: Vec<(f32, f32)> = Vec::new();
    let mut eyes_full: Vec<(f32, f32)> = Vec::new();
    if keep_l || (!keep_l && !keep_r) { eyes_d.push((tr.l_iris.0 / ds as f32, tr.l_iris.1 / ds as f32)); eyes_full.push((tr.l_iris.0, tr.l_iris.1)); }
    if keep_r || (!keep_l && !keep_r) { eyes_d.push((tr.r_iris.0 / ds as f32, tr.r_iris.1 / ds as f32)); eyes_full.push((tr.r_iris.0, tr.r_iris.1)); }
    if eyes_d.is_empty() { return; }

    let mut area = vec![0usize; count + 1];
    let mut sx_acc = vec![0f64; count + 1];
    let mut sy_acc = vec![0f64; count + 1];
    let mut bb = vec![(dw, dh, 0usize, 0usize); count + 1];
    for y in 0..dh {
        for x in 0..dw {
            let l = lab[y * dw + x] as usize;
            if l == 0 { continue; }
            area[l] += 1; sx_acc[l] += x as f64; sy_acc[l] += y as f64;
            let b = &mut bb[l];
            b.0 = b.0.min(x); b.1 = b.1.min(y); b.2 = b.2.max(x); b.3 = b.3.max(y);
        }
    }

    let iod_d2 = iod_d * iod_d;
    for l in 1..=count {
        let a = area[l] as f32;
        if a < 1.5 * iod_d2 || a > 40.0 * iod_d2 { continue; }
        let (x0, y0, x1, y1) = bb[l];
        if x0 == 0 || y0 == 0 || x1 == dw - 1 || y1 == dh - 1 { continue; }
        let cx = (sx_acc[l] / area[l] as f64) as f32;
        let cy = (sy_acc[l] / area[l] as f64) as f32;
        let dmin = eyes_d.iter().map(|&(ex, ey)| ((cx - ex).powi(2) + (cy - ey).powi(2)).sqrt()).fold(f32::MAX, f32::min);
        if dmin < 1.3 * iod_d { continue; }

        let mut seed: Vec<u8> = lab.iter().map(|&v| if v as usize == l { 1 } else { 0 }).collect();
        fill_holes(&mut seed, dw, dh);

        let mut pts: Vec<(i32, i32)> = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = y * dw + x;
                if seed[i] == 0 { continue; }
                let edge = x == 0 || y == 0 || x + 1 == dw || y + 1 == dh
                    || seed[i - 1] == 0 || seed[i + 1] == 0 || seed[i - dw] == 0 || seed[i + dw] == 0;
                if edge { pts.push((x as i32, y as i32)); }
            }
        }
        let hull = convex_hull(&mut pts);
        let hull_mask = fill_polygon(&hull, dw, dh);
        let hull_area = hull_mask.iter().filter(|&&v| v > 0).count().max(1) as f32;
        let seed_area = seed.iter().filter(|&&v| v > 0).count() as f32;
        let solidity = seed_area / hull_area;
        let extent = seed_area / (((x1 - x0 + 1) * (y1 - y0 + 1)) as f32);

        let k1 = ((0.03 * iod_d).round() as usize).max(1);
        let k2 = ((0.09 * iod_d).round() as usize).max(k1 + 1);
        let d1 = morph_fast(&seed, dw, dh, k1, true);
        let d2 = morph_fast(&seed, dw, dh, k2, true);
        let inner = morph_fast(&seed, dw, dh, k1, false);
        let mut in_vals: Vec<u8> = (0..dn).filter(|&i| inner[i] > 0).map(|i| mx_d[i]).collect();
        if in_vals.is_empty() { continue; }
        in_vals.sort_unstable();
        let in_med = in_vals[in_vals.len() / 2] as f32;
        let mut ring_n = 0usize; let mut ring_dark = 0usize;
        for i in 0..dn {
            if d2[i] > 0 && d1[i] == 0 {
                ring_n += 1;
                if (mx_d[i] as f32) < 0.6 * in_med { ring_dark += 1; }
            }
        }
        let rim_dark_frac = if ring_n > 0 { ring_dark as f32 / ring_n as f32 } else { 0.0 };
        if std::env::var("LR_DEBUG").is_ok() {
            eprintln!("orphan cand bbox=({},{},{},{}) area={} solid={:.2} ext={:.2} rimdark={:.2} dmin={:.1} iod_d={:.1}", x0, y0, x1, y1, area[l], solidity, extent, rim_dark_frac, dmin, iod_d);
        }
        if solidity < 0.82 || extent < 0.58 || rim_dark_frac < 0.38 { continue; }

        // Grow seed on 1/4-res grid to full lens interior
        let scr_s = box_blur_2d(&scr_d, dw, dh, ((0.025 * iod_d) as usize).max(1));
        let mxf: Vec<f32> = mx_d.iter().map(|&v| v as f32).collect();
        let mx_s = box_blur_2d(&mxf, dw, dh, 1);
        let cand: Vec<u8> = (0..dn).map(|i| if scr_s[i] > 11.0 && mx_s[i] > 24.0 { 1 } else { 0 }).collect();
        let kc = ((0.05 * iod_d).round() as usize).max(2);
        let cand = {
            let d = morph_fast(&cand, dw, dh, kc, true);
            morph_fast(&d, dw, dh, kc, false)
        };
        let (clab, ccount) = label_components(&cand, dw, dh);
        let mut overlap = vec![0usize; ccount + 1];
        for i in 0..dn {
            if seed[i] > 0 && clab[i] > 0 { overlap[clab[i] as usize] += 1; }
        }
        let best = (1..=ccount).max_by_key(|&c| overlap[c]).unwrap_or(0);
        let kd = ((0.45 * iod_d).round() as usize).max(4);
        let lim = morph_fast(&seed, dw, dh, kd, true);
        let mut comp = seed.clone();
        if best > 0 && overlap[best] > 0 {
            for i in 0..dn {
                if clab[i] as usize == best && lim[i] > 0 { comp[i] = 1; }
            }
        }
        fill_holes(&mut comp, dw, dh);
        let mut bpts: Vec<(i32, i32)> = Vec::new();
        for yu in 0..dh {
            for xu in 0..dw {
                if comp[yu * dw + xu] == 0 { continue; }
                let edge = xu == 0 || yu == 0 || xu + 1 == dw || yu + 1 == dh
                    || comp[yu * dw + xu - 1] == 0 || comp[yu * dw + xu + 1] == 0
                    || comp[(yu - 1) * dw + xu] == 0 || comp[(yu + 1) * dw + xu] == 0;
                if edge { bpts.push((xu as i32, yu as i32)); }
            }
        }
        let chull = convex_hull(&mut bpts);
        let lens_d = fill_polygon(&chull, dw, dh);

        // Full-res cropped ROI bounding box for fast O(bw*bh) separable blur!
        let pad_d = ((0.12 * iod_d).ceil() as usize).max(3);
        let (mut lx0, mut ly0, mut lx1, mut ly1) = (dw, dh, 0usize, 0usize);
        for y in 0..dh {
            for x in 0..dw {
                if lens_d[y * dw + x] > 0 {
                    lx0 = lx0.min(x); ly0 = ly0.min(y); lx1 = lx1.max(x); ly1 = ly1.max(y);
                }
            }
        }
        if lx1 < lx0 || ly1 < ly0 { continue; }
        let rx0 = lx0.saturating_sub(pad_d) * ds;
        let ry0 = ly0.saturating_sub(pad_d) * ds;
        let rx1 = ((lx1 + 1 + pad_d) * ds).min(w);
        let ry1 = ((ly1 + 1 + pad_d) * ds).min(h);
        let bw = rx1 - rx0;
        let bh = ry1 - ry0;
        let bn = bw * bh;

        // Upsample lens_d into cropped ROI + smooth outward alpha with rim guard
        let mut lens_roi = vec![0u8; bn];
        for y in 0..bh {
            let dy = ((ry0 + y) / ds).min(dh - 1);
            for x in 0..bw {
                let dx = ((rx0 + x) / ds).min(dw - 1);
                lens_roi[y * bw + x] = lens_d[dy * dw + dx];
            }
        }
        let ke = ((0.03 * tr.iod) as usize).max(2);
        let grown = morph_fast(&lens_roi, bw, bh, ke, true);
        let grown_f: Vec<f32> = grown.iter().map(|&v| v as f32).collect();
        let mut alpha = box_blur_2d(&grown_f, bw, bh, ((0.025 * tr.iod) as usize).max(2));
        let rim_cut = (0.55 * in_med).max(18.0);
        for y in 0..bh {
            let row_off = (ry0 + y) * w * 3;
            for x in 0..bw {
                let i = y * bw + x;
                let off = row_off + (rx0 + x) * 3;
                let mx = frame[off].max(frame[off + 1]).max(frame[off + 2]) as f32;
                if lens_roi[i] == 0 && mx < rim_cut { alpha[i] = 0.0; }
                alpha[i] = alpha[i].clamp(0.0, 1.0);
            }
        }

        // Normalized 3-pass separable box blur ONLY inside cropped ROI (O(bw*bh) independent of radius!)
        let rad = ((0.20 * tr.iod) as usize).clamp(4, 64);
        let wgt: Vec<f32> = lens_roi.iter().map(|&v| v as f32).collect();
        let mut wb = wgt.clone();
        for _ in 0..3 { wb = box_blur_2d(&wb, bw, bh, rad); }
        let mut low = [vec![0f32; bn], vec![0f32; bn], vec![0f32; bn]];
        for ch in 0..3 {
            let mut ch_buf = vec![0f32; bn];
            for y in 0..bh {
                let row_off = (ry0 + y) * w * 3;
                for x in 0..bw {
                    let i = y * bw + x;
                    ch_buf[i] = frame[row_off + (rx0 + x) * 3 + ch] as f32 * wgt[i];
                }
            }
            for _ in 0..3 { ch_buf = box_blur_2d(&ch_buf, bw, bh, rad); }
            for i in 0..bn { low[ch][i] = ch_buf[i] / wb[i].max(1e-4); }
        }

        let guard_r = 0.75 * tr.iod;
        for y in 0..bh {
            let gy = (ry0 + y) as f32;
            let row_off = (ry0 + y) * w * 3;
            for x in 0..bw {
                let i = y * bw + x;
                let mut a = alpha[i];
                if a <= 0.002 { continue; }
                let gx = (rx0 + x) as f32;
                for &(ex, ey) in &eyes_full {
                    let d = ((gx - ex).powi(2) + (gy - ey).powi(2)).sqrt();
                    if d < guard_r { a = 0.0; }
                }
                if a <= 0.002 { continue; }
                let off = row_off + (rx0 + x) * 3;
                for ch in 0..3 {
                    let o = frame[off + ch] as f32;
                    frame[off + ch] = (o + (low[ch][i] - o) * a).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}
fn main() {
    let t0 = Instant::now();
    let cfg = parse_args();
    let (meta, tracks) = load_tracks(&cfg.tracks);

    let start_f = if cfg.full { 0 } else { cfg.start_frame.unwrap_or(meta.seg_start) };
    let end_f = if cfg.full { meta.n_frames - 1 } else { cfg.end_frame.unwrap_or(meta.seg_end).min(meta.n_frames - 1) };
    let n_out = end_f - start_f + 1;

    if let Some(ref d) = cfg.dump_dir {
        fs::create_dir_all(d).expect("mkdir dump_dir");
    }

    let trim_filter = format!("trim=start_frame={}:end_frame={},setpts=PTS-STARTPTS", start_f, end_f + 1);
    let mut dec = Command::new("ffmpeg")
        .args([
            "-v", "error",
            "-i", &cfg.input,
            "-vf", &trim_filter,
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .expect("Failed to spawn ffmpeg decoder");
    let mut dec_out = dec.stdout.take().unwrap();

    let size_str = format!("{}x{}", meta.width, meta.height);
    let crf_str = cfg.crf.to_string();
    let mut enc_args: Vec<String> = vec![
        "-y".into(), "-v".into(), "error".into(),
        "-f".into(), "rawvideo".into(),
        "-pix_fmt".into(), "rgb24".into(),
        "-s".into(), size_str,
        "-r".into(), meta.fps_str.clone(),
        "-i".into(), "-".into(),
    ];
    if meta.has_audio {
        if !cfg.full {
            let ss = format!("{:.6}", (start_f as f64) / meta.fps);
            let dur = format!("{:.6}", (n_out as f64) / meta.fps);
            enc_args.extend(["-ss".into(), ss, "-t".into(), dur]);
        }
        enc_args.extend([
            "-i".into(), cfg.input.clone(),
            "-map".into(), "0:v:0".into(),
            "-map".into(), "1:a:0".into(),
            "-c:a".into(), "copy".into(),
        ]);
    }
    enc_args.extend([
        "-c:v".into(), "libx264".into(),
        "-preset".into(), cfg.preset.clone(),
        "-crf".into(), crf_str,
        "-pix_fmt".into(), "yuv420p".into(),
        "-movflags".into(), "+faststart".into(),
        cfg.output.clone(),
    ]);

    let mut enc = Command::new("ffmpeg")
        .args(&enc_args)
        .stdin(Stdio::piped())
        .spawn()
        .expect("Failed to spawn ffmpeg encoder");
    let mut enc_in = enc.stdin.take().unwrap();

    let frame_bytes = meta.width * meta.height * 3;
    let batch_size = (cfg.threads * 2).clamp(4, 12);

    let mut frame_q: VecDeque<(usize, Vec<u8>)> = VecDeque::new();
    let mut param_q: VecDeque<RawLensParams> = VecDeque::new();
    let mut param_q_base: usize = 0;
    let mut read_count: usize = 0;
    let mut emitted_count: usize = 0;
    let mut eof = false;

    let mut l_ema = LensEmaState::empty();
    let mut r_ema = LensEmaState::empty();

    while emitted_count < n_out {
        let want_read = (emitted_count + batch_size + PARAM_RAD).min(n_out);
        if !eof && read_count < want_read {
            let to_read = want_read - read_count;
            let mut new_frames: Vec<(usize, Vec<u8>)> = Vec::with_capacity(to_read);
            for _ in 0..to_read {
                let mut buf = vec![0u8; frame_bytes];
                if dec_out.read_exact(&mut buf).is_err() {
                    eof = true;
                    break;
                }
                let fidx = start_f + read_count;
                if let Some(ref d) = cfg.dump_dir {
                    if cfg.dump_frames.contains(&fidx) {
                        write_ppm(&Path::new(d).join(format!("before_{}.ppm", fidx)), &buf, meta.width, meta.height);
                    }
                }
                new_frames.push((fidx, buf));
                read_count += 1;
            }
            if !new_frames.is_empty() {
                let m = new_frames.len();
                let mut new_params: Vec<Option<RawLensParams>> = vec![None; m];
                thread::scope(|s| {
                    let nf_ref = &new_frames;
                    let tracks_ref = &tracks;
                    let w = meta.width;
                    let h = meta.height;
                    let mut handles = Vec::new();
                    for (idx, slot) in new_params.iter_mut().enumerate() {
                        handles.push(s.spawn(move || {
                            let (fidx, ref fbuf) = nf_ref[idx];
                            *slot = Some(extract_raw_params(fbuf, w, h, &tracks_ref[fidx]));
                        }));
                    }
                    for hnd in handles { hnd.join().unwrap(); }
                });
                for (nf, np) in new_frames.into_iter().zip(new_params.into_iter()) {
                    frame_q.push_back(nf);
                    param_q.push_back(np.unwrap());
                }
            }
        }

        let ready = if eof || read_count >= n_out {
            frame_q.len().min(batch_size)
        } else if frame_q.len() > PARAM_RAD {
            (frame_q.len() - PARAM_RAD).min(batch_size)
        } else {
            0
        };
        if ready == 0 {
            if eof { break; }
            continue;
        }

        let mut batch_frames: Vec<(usize, Vec<u8>)> = Vec::with_capacity(ready);
        let mut batch_stab: Vec<StabLensParams> = Vec::with_capacity(ready);
        for _ in 0..ready {
            let (fidx, buf) = frame_q.pop_front().unwrap();
            let rel_t = fidx - start_f;
            let pos = rel_t - param_q_base;
            let tr = &tracks[fidx];
            let stab = stabilize_params(&param_q, pos, tr.iod.max(1.0));
            batch_frames.push((fidx, buf));
            batch_stab.push(stab);
        }

        let mut batch_masks: Vec<(Option<LensRoiMask>, Option<LensRoiMask>)> =
            (0..ready).map(|_| (None, None)).collect();
        thread::scope(|s| {
            let tracks_ref = &tracks;
            let stab_ref = &batch_stab;
            let w = meta.width;
            let h = meta.height;
            let mut handles = Vec::new();
            for ((idx, (fidx, fbuf)), mask_slot) in batch_frames.iter_mut().enumerate().zip(batch_masks.iter_mut()) {
                let fidx_val = *fidx;
                handles.push(s.spawn(move || {
                    let tr = &tracks_ref[fidx_val];
                    if !tr.valid { return; }
                    let st = &stab_ref[idx];
                    let (keep_l, keep_r) = detect_collapsed_eyes(fbuf, w, h, tr);
                    let lc = (tr.l_iris.0, tr.l_iris.1 + 0.08 * tr.iod);
                    let rc = (tr.r_iris.0, tr.r_iris.1 + 0.08 * tr.iod);
                    let roll = (tr.r_iris.1 - tr.l_iris.1).atan2(tr.r_iris.0 - tr.l_iris.0);
                    let lm = if keep_l {
                        process_single_lens(fbuf, w, h, lc, tr.l_iris, &tr.l_eye, &st.l_rays, &st.l_ring, st.l_veil, tr.iod, roll)
                    } else { None };
                    let rm = if keep_r {
                        process_single_lens(fbuf, w, h, rc, tr.r_iris, &tr.r_eye, &st.r_rays, &st.r_ring, st.r_veil, tr.iod, roll)
                    } else { None };
                    redact_orphan_reflection_lenses_fast(fbuf, w, h, tr, keep_l, keep_r);
                    *mask_slot = (lm, rm);
                }));
            }
            for hnd in handles { hnd.join().unwrap(); }
        });

        for ((fidx, mut fbuf), (lm, rm)) in batch_frames.into_iter().zip(batch_masks.into_iter()) {
            if let Some(ref m) = lm {
                apply_eye_aligned_ema(&mut fbuf, meta.width, m, &mut l_ema);
            } else {
                l_ema.reset();
            }
            if let Some(ref m) = rm {
                apply_eye_aligned_ema(&mut fbuf, meta.width, m, &mut r_ema);
            } else {
                r_ema.reset();
            }

            if let Some(ref d) = cfg.dump_dir {
                if cfg.dump_frames.contains(&fidx) {
                    write_ppm(&Path::new(d).join(format!("after_{}.ppm", fidx)), &fbuf, meta.width, meta.height);
                }
            }
            enc_in.write_all(&fbuf).expect("write to ffmpeg");
            emitted_count += 1;
        }

        while param_q_base + PARAM_RAD < emitted_count && !param_q.is_empty() {
            param_q.pop_front();
            param_q_base += 1;
        }
    }

    drop(enc_in);
    drop(dec_out);
    let _ = dec.kill();
    let _ = dec.wait();
    let status = enc.wait().expect("wait ffmpeg enc");
    assert!(status.success(), "ffmpeg encoder failed");

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{{\"version\": \"{}\", \"frames_processed\": {}, \"start_frame\": {}, \"end_frame\": {}, \"engine_seconds\": {:.3}, \"engine_fps\": {:.2}}}",
        VERSION, emitted_count, start_f, end_f, dt, (emitted_count as f64) / dt.max(1e-6)
    );
}
