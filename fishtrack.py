#!/usr/bin/env python3
"""
fishtrack - track zebrafish larvae (or other small animals) in a multi-well plate.

Three commands, run from anywhere:

  1. python fishtrack.py setup  VIDEO --plate 96
        Click the centre of three corner wells (A1, the last well of row A,
        and the first well of the last row). Saves VIDEO_plate.json and a
        preview image with every well outlined and labelled.

  2. python fishtrack.py track  VIDEO
        Finds the fish in every well in every frame. Saves
        VIDEO_positions.csv     (frame, time, x, y for every well)
        VIDEO_activity_60s.csv  (distance moved per well per bin, tidy format)
        VIDEO_qc.png            (detection rate and total distance per well)

  3. python fishtrack.py report VIDEO --groups groups.csv
        groups.csv has two columns, "well,group" (e.g. A1,control).
        Makes a time plot (mean +/- SEM per group) and a box plot of total
        distance per group with a Kruskal-Wallis test.

How detection works: a background image is built from the median of frames
sampled across the video. Because the larvae move, the median "erases" them,
leaving the empty plate. Each frame is compared with that background; dark
spots that differ by more than --threshold grey levels are candidate fish, and
in each well the largest spot is taken as the fish. If no spot is found, the
position is left blank for that frame (it is not guessed).

Requires: opencv-python, numpy, pandas, matplotlib, scipy
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Standard well centre-to-centre spacing (mm) for SBS-format plates
PLATES = {
    6: (2, 3, 39.12),
    12: (3, 4, 26.01),
    24: (4, 6, 19.30),
    48: (6, 8, 13.08),
    96: (8, 12, 9.00),
}
ROW_LETTERS = "ABCDEFGHIJKLMNOP"


# ----------------------------------------------------------------- utilities

def stem(video):
    p = Path(video)
    return p.with_suffix("")  # outputs sit next to the video


def plate_file(video):
    return Path(str(stem(video)) + "_plate.json")


def open_video(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return cap, fps, n


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def read_frame_at(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return to_gray(frame) if ok else None


def median_background(cap, start, stop, samples=60):
    """Median of frames sampled evenly between start and stop."""
    idxs = np.unique(np.linspace(start, max(start, stop - 1), samples).astype(int))
    frames = [f for f in (read_frame_at(cap, i) for i in idxs) if f is not None]
    if not frames:
        sys.exit("Could not read frames to build the background.")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def segment_backgrounds(video, n, seg_len, samples=60, warn_px=None):
    """One sequential pass through the video (much faster than seeking):
    median of `samples` evenly spaced frames in each segment of seg_len frames."""
    cap, fps, _ = open_video(video)
    bgs, buf = [], []
    ref, shifts = None, []                      # how far the plate has moved since the start
    for start in range(0, n, seg_len):
        stop = min(start + seg_len, n)
        want = set(np.linspace(start, stop - 1, min(samples, stop - start)).astype(int))
        for f in range(start, stop):
            if not cap.grab():
                break
            if f in want:
                ok, fr = cap.retrieve()
                if ok:
                    g = to_gray(fr)
                    buf.append(g)
                    small = cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4)).astype(np.float32)
                    if ref is None:
                        ref = small
                    else:
                        (dx, dy), _ = cv2.phaseCorrelate(ref, small)
                        shifts.append((f, 4 * float(np.hypot(dx, dy))))
        if buf:
            bgs.append(np.median(np.stack(buf), axis=0).astype(np.uint8))
        elif bgs:
            bgs.append(bgs[-1])
        buf = []
        print(f"  background {len(bgs)} built (frames {start}-{stop})")
    cap.release()
    if not bgs:
        sys.exit("Could not read frames to build the background.")
    if warn_px and shifts:
        moved = [(f, d) for f, d in shifts if d > warn_px]
        if moved:
            f, d = moved[0]
            print(f"\n  WARNING: the plate moved about {max(d for _, d in moved):.0f} pixels during the video,"
                  f" first seen around {f / fps:.0f} s.\n  Wells will be misplaced after that point."
                  " Split the video at the bump and track each part separately.\n")
    return bgs


def well_names(rows, cols):
    return [f"{ROW_LETTERS[r]}{c + 1}" for r in range(rows) for c in range(cols)]


def grid_from_corners(a1, a_last, last_first, rows, cols):
    """Well centres from three corner wells. Handles a tilted plate."""
    a1, a_last, last_first = map(np.asarray, (a1, a_last, last_first))
    col_step = (a_last - a1) / max(cols - 1, 1)
    row_step = (last_first - a1) / max(rows - 1, 1)
    centres = [a1 + r * row_step + c * col_step for r in range(rows) for c in range(cols)]
    pitch_px = float(np.mean([np.linalg.norm(col_step) if cols > 1 else np.linalg.norm(row_step),
                              np.linalg.norm(row_step) if rows > 1 else np.linalg.norm(col_step)]))
    return np.array(centres), pitch_px


def label_image(shape, centres, radius):
    """Image where each pixel holds its well number (1..N), 0 = outside wells."""
    lab = np.zeros(shape, np.int32)
    for i, (x, y) in enumerate(centres):
        cv2.circle(lab, (int(round(x)), int(round(y))), int(radius), i + 1, -1)
    return lab


def draw_plate(img, plate, positions=None):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    r = int(plate["radius_px"])
    for name, (x, y) in zip(plate["wells"], plate["centres"]):
        c = (int(round(x)), int(round(y)))
        cv2.circle(out, c, r, (0, 220, 0), max(1, r // 50), cv2.LINE_AA)
        scale = max(0.4, r / 90)
        cv2.putText(out, name, (c[0] - int(r * 0.95), c[1] - int(r * 0.75)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 120, 255), max(1, int(scale * 2)), cv2.LINE_AA)
    if positions is not None:
        for x, y in positions:
            if np.isfinite(x):
                cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1)
    return out


# --------------------------------------------------------------------- setup

def cmd_setup(a):
    rows, cols, pitch_mm = PLATES[a.plate]
    cap, fps, n = open_video(a.video)
    bg = median_background(cap, 0, n if n > 0 else 300, samples=30)
    frame = read_frame_at(cap, n // 2 if n > 0 else 0)  # a real frame, so the larvae show in the preview
    cap.release()

    if a.corners:
        pts = [tuple(map(float, p.split(","))) for p in a.corners]
        if len(pts) != 3:
            sys.exit("--corners needs three x,y points: A1, last well of row A, first well of last row")
    else:
        fits = [(auto_corners(bg, rows, cols), rows, cols)]
        if rows != cols:                                    # plate may be filmed turned 90 degrees
            fits.append((auto_corners(bg, cols, rows), cols, rows))
        fits = [f for f in fits if f[0] is not None]
        pts = None
        if fits:
            (pts, score), rows, cols = max(fits, key=lambda f: f[0][1])
            print(f"Found the wells automatically ({score:.0%} matched), {rows} rows x {cols} columns"
                  " as seen in the image.")
        if pts is None:
            print("Could not find the wells automatically - please click them.")
        if pts is None or not a.no_confirm:
            pts = click_corners(bg, rows, cols, proposal=pts)

    rim_centres, pitch_px = grid_from_corners(*pts, rows, cols)
    centres, radius, k = rim_centres, pitch_px * 0.45, 1.0
    if a.roi == "bottom":
        found = find_bottoms(bg, rim_centres, pitch_px)
        if found is None:
            print("Could not find the well bottoms; using the rims instead (check the preview).")
        else:
            k, r_bottom, score = found
            if a.bottom_radius:
                r_bottom = a.bottom_radius * pitch_px
            G = rim_centres.mean(0)
            centres = G + k * (rim_centres - G)
            radius = r_bottom * a.radius
            print(f"Well bottoms found: radius {r_bottom:.0f} px, {100 * (1 - k):.1f}% perspective shrink"
                  f" (edge match {score:.2f}). Tracking inside {a.radius:.0%} of the bottom.")
    elif a.radius != 1.08:
        radius = pitch_px * a.radius
    plate = {
        "video": str(Path(a.video).name),
        "plate": a.plate, "rows": rows, "cols": cols,
        "wells": well_names(rows, cols),
        "centres": np.round(centres, 2).tolist(),
        "rim_centres": np.round(rim_centres, 2).tolist(),
        "pitch_px": round(pitch_px, 2),
        "bottom_scale": round(k, 4),
        "radius_px": round(radius, 2),
        # larvae swim on the bottom, so measure distances at the bottom's scale
        "mm_per_px": round(pitch_mm / (pitch_px * k), 5),
        "roi": a.roi,
        "corners_clicked": [list(p) for p in pts],
    }
    plate_file(a.video).write_text(json.dumps(plate, indent=1))
    prev = Path(str(stem(a.video)) + "_plate.png")
    cv2.imwrite(str(prev), draw_plate(frame if frame is not None else bg, plate))
    print(f"Saved {plate_file(a.video)} and {prev}")
    print(f"Well spacing {pitch_px:.1f} px; at the well bottom {plate['mm_per_px']*1000:.1f} µm per pixel")
    print("Open the preview and check that every fish sits inside its circle.")


def auto_corners(img, rows, cols):
    """Try a couple of guesses for the well size; keep the best grid fit."""
    h, w = img.shape
    fits = [_fit_grid(img, rows, cols, g) for g in (min(w / (cols + 1), h / (rows + 1)),
                                                     max(w / (cols + 1), h / (rows + 1)))]
    fits = [f for f in fits if f is not None]
    return max(fits, key=lambda f: f[1]) if fits else None


def _fit_grid(img, rows, cols, guess):
    """Find wells with a circle detector and fit a regular grid to them.
    Returns (three corner-well centres, fraction of wells matched), or None."""
    blur = cv2.medianBlur(img, 5)
    found = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=guess * 0.6,
                             param1=60, param2=40,
                             minRadius=int(guess * 0.25), maxRadius=int(guess * 0.75))
    if found is None or len(found[0]) < max(4, rows * cols // 2):
        return None
    circ = found[0]
    # wells all have about the same radius; drop circles that don't (plate frame, labels)
    r_med = np.median(circ[:, 2])
    circ = circ[np.abs(circ[:, 2] - r_med) < 0.35 * r_med]
    pts = circ[:, :2]
    if len(pts) < 4:
        return None
    # spacing = typical distance to the nearest neighbouring circle
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    pitch0 = np.median(d.min(1))
    best = None
    for a1 in pts:                                       # try each circle as the top-left well
        res = _refine_grid(pts, a1, pitch0, rows, cols)
        if res is not None and (best is None or res[1] > best[1]):
            best = res
    if best is None or best[1] < 0.75:
        return None
    return best


def _refine_grid(pts, a1, pitch0, rows, cols):
    col_step = np.array([pitch0, 0.0])
    row_step = np.array([0.0, pitch0])
    for _ in range(6):
        basis = np.stack([col_step, row_step], 1)
        frac = np.linalg.solve(basis, (pts - a1).T).T
        rc = frac.round()                                 # (col, row) index of each circle
        ok = ((rc[:, 0] >= 0) & (rc[:, 0] < cols) & (rc[:, 1] >= 0) & (rc[:, 1] < rows)
              & (np.abs(frac - rc).max(1) < 0.25))         # close to a grid position
        if ok.sum() < 4 or len(np.unique(rc[ok, 0])) < min(2, cols) or len(np.unique(rc[ok, 1])) < min(2, rows):
            return None
        A = np.column_stack([np.ones(ok.sum()), rc[ok, 0], rc[ok, 1]])
        sol_x, *_ = np.linalg.lstsq(A, pts[ok, 0], rcond=None)
        sol_y, *_ = np.linalg.lstsq(A, pts[ok, 1], rcond=None)
        a1 = np.array([sol_x[0], sol_y[0]])
        col_step = np.array([sol_x[1], sol_y[1]])
        row_step = np.array([sol_x[2], sol_y[2]])
    # score: how many grid positions have a detected circle close to them
    corners = [tuple(a1), tuple(a1 + (cols - 1) * col_step), tuple(a1 + (rows - 1) * row_step)]
    centres, pitch = grid_from_corners(*corners, rows, cols)
    if pitch < 0.5 * pitch0:
        return None
    dist = np.linalg.norm(centres[:, None, :] - pts[None, :, :], axis=2).min(1)
    return corners, float((dist < 0.2 * pitch).mean())


def find_bottoms(img, centres, pitch):
    """Find the BOTTOM of the wells (where the larvae are), not the rims.
    Seen from above, each well bottom is a smaller circle than the rim, and with
    perspective all bottoms sit a little closer to the plate centre. Every well
    bottom has the same size, so we search, for the whole plate at once, for the
    shrink factor k and radius r whose circles best line up with edges in the
    image. Going outward from small radii, the score jumps at the bottom edge;
    the rim and walls only score higher further out.
    Returns (k, radius_px, score) or None."""
    e = cv2.Canny(cv2.GaussianBlur(img, (5, 5), 0), 30, 80)
    e = (cv2.dilate(e, np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
    h, w = e.shape
    C = np.asarray(centres, float)
    G = C.mean(0)
    ks = np.arange(0.88, 1.0001, 0.005)                 # perspective shrink seen so far: 1-8 %
    prof = []                                             # (r, score, k)
    step = max(1, int(pitch / 150))
    for r in range(int(0.2 * pitch), int(0.44 * pitch), step):
        ring = np.zeros((2 * r + 3, 2 * r + 3), np.float32)
        cv2.circle(ring, (r + 1, r + 1), r, 1, 1)
        S = cv2.filter2D(e, -1, ring / ring.sum(), borderType=cv2.BORDER_CONSTANT)
        best = (0.0, 1.0)
        for k in ks:
            B = (G + k * (C - G)).round().astype(int)
            sc = S[B[:, 1].clip(0, h - 1), B[:, 0].clip(0, w - 1)].mean()
            if sc > best[0]:
                best = (float(sc), float(k))
        prof.append((r, best[0], best[1]))
    scores = np.array([p[1] for p in prof])
    # a fit pinned at the largest allowed shrink is not a real circle
    valid = np.array([p[2] > ks[0] + 1e-6 for p in prof])
    lift = scores - np.median(scores)                     # score above the background texture
    lift[~valid] = -1
    if lift.max() < 0.03:
        return None
    first = int(np.argmax(lift >= 0.6 * lift.max()))      # first strong jump going outward
    window = [i for i in range(first, len(prof))
              if prof[i][0] <= prof[first][0] + 0.03 * pitch and valid[i]]
    i = max(window, key=lambda j: scores[j])
    r, sc, k = prof[i]
    return k, float(r), sc


def click_corners(img, rows, cols, proposal=None):
    last_row = ROW_LETTERS[rows - 1]
    prompts = ["A1", f"A{cols}", f"{last_row}1"]
    pts = [tuple(int(round(v)) for v in p) for p in proposal] if proposal else []
    view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    win = "Click centre of wells: " + ", ".join(prompts) + "  (r = redo, Enter = accept, Esc = quit)"

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 3:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        show = view.copy()
        for p, label in zip(pts, prompts):
            cv2.drawMarker(show, p, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(show, label, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) < 3:
            cv2.putText(show, f"Click the centre of {prompts[len(pts)]}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            centres, pitch = grid_from_corners(*pts, rows, cols)
            for x, y in centres:
                cv2.circle(show, (int(x), int(y)), int(pitch * 0.45), (0, 200, 0), 1)
            cv2.putText(show, "Enter = accept, r = redo", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        cv2.imshow(win, show)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 3:
            break
        elif k == 27:
            cv2.destroyAllWindows()
            sys.exit("Cancelled.")
    cv2.destroyAllWindows()
    return pts


# --------------------------------------------------------------------- track

def cmd_track(a):
    pf = plate_file(a.video)
    if not pf.exists():
        sys.exit(f"No {pf.name} found - run 'setup' first.")
    plate = json.loads(pf.read_text())
    cap, fps, n = open_video(a.video)
    if a.fps:
        fps = a.fps
    if not fps:
        sys.exit("Video has no frame rate in its metadata; give one with --fps")
    if n <= 0:
        sys.exit("Could not read the frame count; try converting the video to .mp4 first.")
    if a.max_frames:
        n = min(n, a.max_frames)

    ok, first = cap.read()
    shape = to_gray(first).shape
    wells = plate["wells"]
    nw = len(wells)
    centres = np.array(plate["centres"])
    labels = label_image(shape, centres, plate["radius_px"])
    inside = (labels > 0).astype(np.uint8)
    mm = plate["mm_per_px"]

    # area limits in pixels (defaults scale with the well size)
    well_area = np.pi * plate["radius_px"] ** 2
    # default: about 0.1 mm^2, roughly the dark head/eyes of a larva at this magnification
    min_area = a.min_area if a.min_area is not None else max(4, 0.1 / mm ** 2)
    max_area = well_area * 0.25

    seg_len = int(a.bg_minutes * 60 * fps) if a.bg_minutes else n
    seg_len = max(seg_len, 1)
    n_seg = max(1, int(round(n / seg_len)))          # equal segments, so the last one is never tiny
    seg_len = int(np.ceil(n / n_seg))
    xs = np.full((n, nw), np.nan, np.float32)
    ys = np.full((n, nw), np.nan, np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    print(f"{nw} wells, {n} frames at {fps:.2f} fps ({n / fps / 60:.1f} min)")
    print("Pass 1 of 2: building background images ...")
    bgs = segment_backgrounds(a.video, n, seg_len, warn_px=0.1 * plate["pitch_px"])
    print("Pass 2 of 2: tracking ...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for f in range(n):
        bg = bgs[min(f // seg_len, len(bgs) - 1)]
        ok, frame = cap.read()
        if not ok:
            n = f
            xs, ys = xs[:n], ys[:n]
            break
        g = cv2.GaussianBlur(to_gray(frame), (3, 3), 0)
        diff = cv2.subtract(bg, g) if not a.light_fish else cv2.subtract(g, bg)  # fish darker than background
        _, fg = cv2.threshold(diff, a.threshold, 1, cv2.THRESH_BINARY)
        fg = cv2.bitwise_and(fg, inside)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

        ncomp, comp, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if ncomp > 1:
            area = stats[1:, cv2.CC_STAT_AREA]
            cx, cy = cent[1:, 0], cent[1:, 1]
            well_of = labels[np.clip(cy.round().astype(int), 0, shape[0] - 1),
                             np.clip(cx.round().astype(int), 0, shape[1] - 1)]
            keep = (well_of > 0) & (area >= min_area) & (area <= max_area)
            # largest blob per well: sort by area so the largest is written last
            order = np.argsort(area[keep])
            w_idx = well_of[keep][order] - 1
            xs[f, w_idx] = cx[keep][order]
            ys[f, w_idx] = cy[keep][order]

        if f and f % 2000 == 0:
            print(f"  frame {f}/{n}  ({100 * f / n:.0f}%)")
    cap.release()
    if a.qc_video:
        write_qc_clip(a, plate, xs, ys, fps)

    # ---- save positions
    t = np.arange(n) / fps
    pos = pd.DataFrame({"frame": np.arange(n), "time_s": t.round(4)})
    pos = pd.concat([pos,
                     pd.DataFrame(xs, columns=[f"{w}_x" for w in wells]).round(1),
                     pd.DataFrame(ys, columns=[f"{w}_y" for w in wells]).round(1)], axis=1)
    pos_path = Path(str(stem(a.video)) + ("_positions.csv.gz" if a.compress else "_positions.csv"))
    pos.to_csv(pos_path, index=False)
    print(f"Saved {pos_path}")

    act = activity_table(xs, ys, fps, mm, wells, a.bin, a.min_move, a.max_jump, a.start)
    act_path = Path(str(stem(a.video)) + f"_activity_{a.bin:g}s.csv")
    act.to_csv(act_path, index=False)
    print(f"Saved {act_path}")
    qc_figure(a.video, plate, xs, act)


def write_qc_clip(a, plate, xs, ys, fps):
    """Video with the detections drawn on. For videos longer than --qc-max seconds,
    only a --qc-seconds window is written: the one with the most movement,
    unless --qc-start says where it should begin."""
    n = len(xs)
    clip = n
    if a.qc_full or n / fps <= a.qc_max:
        start = 0
    else:
        clip = min(n, int(round(a.qc_seconds * fps)))
        if a.qc_start is not None:
            start = int(round(a.qc_start * fps))
        else:
            fx = pd.DataFrame(xs).ffill().values
            fy = pd.DataFrame(ys).ffill().values
            step = np.nan_to_num(np.hypot(np.diff(fx, axis=0), np.diff(fy, axis=0)))
            step[step > a.max_jump] = 0
            movement = np.concatenate([[0], step.sum(1)])
            window = np.convolve(movement, np.ones(clip), mode="valid")   # movement in each possible clip
            start = int(np.argmax(window))
        start = max(0, min(start, n - clip))

    cap, _, _ = open_video(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    if not ok:
        print("Could not read the video for the tracking clip.")
        return
    h, w = frame.shape[:2]
    out = str(stem(a.video)) + "_tracked.mp4"
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    scale = max(0.6, h / 900)
    for f in range(start, start + clip):
        if f > start:
            ok, frame = cap.read()
            if not ok:
                break
        img = draw_plate(frame, plate, zip(xs[f], ys[f]))
        label = f"t = {f / fps:7.2f} s"
        cv2.putText(img, label, (12, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (12, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)
    writer.release()
    cap.release()
    if clip < n:
        print(f"Saved {out}  ({clip / fps:.0f} s clip from {start / fps:.1f} s to {(start + clip) / fps:.1f} s"
              f" of a {n / fps:.0f} s video; use --qc-full for the whole video)")
    else:
        print(f"Saved {out}")


def activity_table(xs, ys, fps, mm, wells, bin_s, min_move_px, max_jump_px, start):
    """Distance moved per well per time bin, in tidy (long) format.
    A fish that is not detected is assumed to be where it was last seen
    (a larva that stays still fades into the background image)."""
    det_raw = np.isfinite(xs)
    xs = pd.DataFrame(xs).ffill().values
    ys = pd.DataFrame(ys).ffill().values
    dx, dy = np.diff(xs, axis=0), np.diff(ys, axis=0)
    step = np.hypot(dx, dy)
    found = np.isfinite(step)
    step = np.where(found, step, 0.0)                 # missing frame -> no movement counted
    step[step < min_move_px] = 0.0                   # ignore jitter of the centroid
    step[step > max_jump_px] = 0.0                   # ignore jumps (mis-detections)
    moving = step > 0
    frames_per_bin = int(round(bin_s * fps))
    nbins = len(step) // frames_per_bin
    if nbins == 0:
        sys.exit(f"Video is shorter than one {bin_s:g} s bin; use a smaller --bin")
    cut = nbins * frames_per_bin
    shp = (nbins, frames_per_bin, len(wells))
    dist = step[:cut].reshape(shp).sum(1)
    frac_moving = moving[:cut].reshape(shp).mean(1)
    det = det_raw[1:cut + 1].reshape(shp).mean(1)

    t0 = datetime.fromisoformat(start) if start else None
    rows = []
    for b in range(nbins):
        for w, name in enumerate(wells):
            r = {"bin": b, "bin_start_s": b * bin_s, "well": name,
                 "distance_px": round(dist[b, w], 1),
                 "distance_mm": round(dist[b, w] * mm, 3),
                 "fraction_moving": round(frac_moving[b, w], 4),
                 "fraction_detected": round(det[b, w], 4)}
            if t0:
                r["clock_time"] = (t0 + timedelta(seconds=b * bin_s)).isoformat(sep=" ")
            rows.append(r)
    return pd.DataFrame(rows)


def qc_figure(video, plate, xs, act):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, cols = plate["rows"], plate["cols"]
    det = np.isfinite(xs).mean(0).reshape(rows, cols)
    tot = act.groupby("well", sort=False)["distance_mm"].sum().reindex(plate["wells"]).values
    fig, ax = plt.subplots(1, 2, figsize=(4 + cols, 1.2 + rows * 0.55))
    for axis, data, title, fmt, cmap in [
            (ax[0], det * 100, "Fish found (% of frames)", "{:.0f}", "viridis"),
            (ax[1], tot.reshape(rows, cols), "Total distance (mm)", "{:.0f}", "magma")]:
        im = axis.imshow(data, cmap=cmap)
        axis.set_title(title)
        axis.set_xticks(range(cols), [str(c + 1) for c in range(cols)])
        axis.set_yticks(range(rows), list(ROW_LETTERS[:rows]))
        for r in range(rows):
            for c in range(cols):
                v = data[r, c]
                axis.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7,
                          color="white" if v < np.nanmax(data) * 0.6 else "black")
        fig.colorbar(im, ax=axis, shrink=0.8)
    fig.tight_layout()
    out = str(stem(video)) + "_qc.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}  - wells with low '% found' need a look (empty well? threshold?)")


# -------------------------------------------------------------------- report

def cmd_report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    acts = sorted(Path(stem(a.video)).parent.glob(Path(stem(a.video)).name + "_activity_*s.csv"))
    if not acts:
        sys.exit("No activity file found - run 'track' first.")
    act = pd.read_csv(acts[-1] if not a.activity else a.activity)
    groups = pd.read_csv(a.groups, header=None, names=["well", "group"], comment="#")
    groups["well"] = groups["well"].str.strip().str.upper()
    groups = groups[groups["well"] != "WELL"]
    act = act.merge(groups, on="well")
    if a.exclude:
        act = act[~act["well"].isin([w.upper() for w in a.exclude])]
    if act.empty:
        sys.exit("No wells matched between the activity file and the groups file.")
    names = list(dict.fromkeys(groups["group"]))
    names = [g for g in names if g in set(act["group"])]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    colors = plt.cm.tab10.colors
    unit, uname = (60, "min") if act["bin_start_s"].max() > 300 else (1, "s")
    for i, g in enumerate(names):
        per_bin = act[act.group == g].groupby("bin_start_s")["distance_mm"]
        m, se = per_bin.mean(), per_bin.sem()
        tmin = m.index / unit
        ax[0].plot(tmin, m, color=colors[i % 10], label=f"{g} (n={act[act.group == g].well.nunique()})")
        ax[0].fill_between(tmin, m - se, m + se, color=colors[i % 10], alpha=0.25, lw=0)
    ax[0].set_xlabel(f"Time ({uname})")
    ax[0].set_ylabel("Distance per bin (mm), mean ± SEM")
    ax[0].legend(frameon=False)

    totals = act.groupby(["group", "well"])["distance_mm"].sum().reset_index()
    data = [totals[totals.group == g]["distance_mm"].values for g in names]
    ax[1].boxplot(data, showfliers=False)
    ax[1].set_xticks(range(1, len(names) + 1), names)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax[1].scatter(i + 1 + rng.uniform(-0.12, 0.12, len(d)), d, s=14,
                      color=colors[i % 10], alpha=0.7, zorder=3)
    ax[1].set_ylabel("Total distance (mm)")
    if len(data) >= 2 and all(len(d) > 1 for d in data):
        h, p = stats.kruskal(*data)
        ax[1].set_title(f"Kruskal-Wallis p = {p:.3g}", fontsize=10)
        print(f"Kruskal-Wallis across {len(data)} groups: H = {h:.2f}, p = {p:.3g}")
    fig.tight_layout()
    out = str(stem(a.video)) + "_report.png"
    fig.savefig(out, dpi=150)
    totals.to_csv(str(stem(a.video)) + "_totals_by_well.csv", index=False)
    print(f"Saved {out} and {stem(a.video)}_totals_by_well.csv")


# ---------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="define the plate layout")
    s.add_argument("video")
    s.add_argument("--plate", type=int, default=96, choices=sorted(PLATES))
    s.add_argument("--roi", choices=["bottom", "rim"], default="bottom",
                   help="track inside the well bottoms (default) or inside the rims")
    s.add_argument("--radius", type=float, default=1.08,
                   help="tracking circle as a fraction of the well bottom radius (default 1.08: a little"
                        " larger, to catch larvae swimming higher in the water);"
                        " with --roi rim, a fraction of the well spacing")
    s.add_argument("--bottom-radius", type=float, default=None,
                   help="override the detected bottom radius, as a fraction of the well spacing")
    s.add_argument("--corners", nargs=3, metavar="X,Y",
                   help="skip clicking: centres of A1, last well of row A, first well of last row")
    s.add_argument("--no-confirm", action="store_true",
                   help="accept the automatic well detection without showing the window")
    s.set_defaults(func=cmd_setup)

    t = sub.add_parser("track", help="track the fish")
    t.add_argument("video")
    t.add_argument("--threshold", type=int, default=15,
                   help="grey levels darker than background to count as fish (default 15)")
    t.add_argument("--min-area", type=float, default=None, help="smallest blob in pixels (default: auto)")
    t.add_argument("--bin", type=float, default=60, help="activity bin size in seconds (default 60)")
    t.add_argument("--min-move", type=float, default=1.0,
                   help="steps smaller than this many pixels count as no movement (default 1)")
    t.add_argument("--max-jump", type=float, default=None,
                   help="steps larger than this many pixels are ignored (default: half a well)")
    t.add_argument("--bg-minutes", type=float, default=10,
                   help="rebuild the background every N minutes to follow lighting drift (default 10, 0 = once)")
    t.add_argument("--fps", type=float, default=None, help="override the frame rate in the file")
    t.add_argument("--start", default=None,
                   help='real start time of the recording, e.g. "2026-11-25 14:30:00", adds clock times')
    t.add_argument("--light-fish", action="store_true", help="fish are brighter than the background")
    t.add_argument("--qc-video", action="store_true",
                   help="also save a video with the detections drawn on (a short clip if the video is long)")
    t.add_argument("--qc-seconds", type=float, default=15,
                   help="length of the clip for long videos (default 15 s)")
    t.add_argument("--qc-max", type=float, default=30,
                   help="videos longer than this many seconds get a clip instead of the whole video (default 30)")
    t.add_argument("--qc-start", type=float, default=None,
                   help="start the clip at this many seconds (default: the window with the most movement)")
    t.add_argument("--qc-full", action="store_true", help="draw the whole video, however long")
    t.add_argument("--compress", action="store_true",
                   help="save positions as .csv.gz (smaller, for very long videos)")
    t.add_argument("--max-frames", type=int, default=None, help="only track the first N frames (for testing)")
    t.set_defaults(func=cmd_track)

    r = sub.add_parser("report", help="plots and stats by group")
    r.add_argument("video")
    r.add_argument("--groups", required=True, help="CSV with well,group per line")
    r.add_argument("--exclude", nargs="*", help="wells to leave out, e.g. A3 H12")
    r.add_argument("--activity", default=None, help="a specific activity CSV (default: the newest)")
    r.set_defaults(func=cmd_report)

    a = p.parse_args(argv)
    if a.cmd == "track" and a.max_jump is None:
        plate = json.loads(plate_file(a.video).read_text()) if plate_file(a.video).exists() else None
        a.max_jump = plate["radius_px"] if plate else 1e9
    a.func(a)


if __name__ == "__main__":
    main()
