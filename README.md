# fishtrack

Tracks zebrafish larvae (one per well) in 6/12/24/48/96-well plates from a video file.
It replaces pytracker: a single script, three commands, and it finds the wells for you.

## Install (once)

```
pip install opencv-python numpy pandas matplotlib scipy
```

## Use

Put `fishtrack.py` anywhere (e.g. `~/Desktop/fishtrack/`) and run from the folder with your video.

```
# 1. find the wells (auto-detects them; a window lets you accept with Enter or re-click with r)
python ~/Desktop/fishtrack/fishtrack.py setup tap_at_30sec.mov --plate 24

# 2. track
python ~/Desktop/fishtrack/fishtrack.py track tap_at_30sec.mov --bin 1 --qc-video

# 3. compare groups
python ~/Desktop/fishtrack/fishtrack.py report tap_at_30sec.mov --groups groups.csv --exclude A5 A6
```

Setup places the tracking circles on the **bottoms** of the wells, not the rims: seen from above, each well bottom is a smaller circle, pulled slightly toward the plate centre by perspective, and tracking only there keeps reflections on the well walls out. The circle is 108% of the bottom (`--radius`), a little larger so larvae higher up in the water, which appear slightly outside the bottom edge, are still caught. If the bottoms can't be found it falls back to the rims and says so; `--roi rim` forces the old behaviour and `--bottom-radius 0.33` (fraction of the well spacing) overrides the size. Distances are converted to mm at the scale of the well bottom.

Setup tries both orientations, so a plate filmed turned 90° (e.g. a 12-well plate as 4 rows × 3 columns in a portrait video) is found too. Wells are then named as seen in the image: rows A, B, C… top to bottom, columns 1, 2, 3… left to right.

Check `*_plate.png` after setup (every larva inside a circle?) and `*_qc.png` after tracking
(wells with a low "% found" are empty, or hold a larva that barely moved).

## Output files (next to the video)

| File | What it is |
|---|---|
| `*_plate.json`, `*_plate.png` | Well positions; the preview image with wells labelled A1, A2, … |
| `*_positions.csv` | Every frame: `frame, time_s, A1_x, …, A1_y, …` (pixels; blank = not detected) |
| `*_activity_<bin>s.csv` | One row per well per time bin: `distance_mm`, `distance_px`, `fraction_moving`, `fraction_detected` (+ `clock_time` if you pass `--start`) |
| `*_qc.png` | Plate heat maps: detection rate and total distance |
| `*_tracked.mp4` | (with `--qc-video`) the video with a red dot on each detected larva and a time stamp; a 15 s clip for long videos |
| `*_report.png`, `*_totals_by_well.csv` | Group time course (mean ± SEM) and box plot with Kruskal–Wallis p |

The activity file is "tidy" (one row per observation), so it opens directly in Excel, R, Prism or pandas.

## Options worth knowing

| Option | Default | When to change |
|---|---|---|
| `--plate` | 96 | 6, 12, 24, 48 or 96 |
| `--bin` | 60 s | Short startle/tap videos: 0.2–1 s |
| `--threshold` | 15 | Larvae missed → lower (10). Specks/shadows picked up → raise (20–25) |
| `--min-area` | about 0.1 mm² | Smallest blob (pixels) accepted as a larva |
| `--max-jump` | well radius | Steps larger than this (pixels) are ignored as mis-detections |
| `--bg-minutes` | 10 | Background rebuilt this often to follow lighting drift |
| `--start "2026-11-25 14:30:00"` | none | Real start time → adds a `clock_time` column (for day/night) |
| `--light-fish` | off | Larvae brighter than the background (e.g. dark-field / IR) |
| `--qc-video` | off | Save the annotated video to check tracking. Videos longer than 30 s get a 15 s clip: the stretch with the most movement |
| `--qc-seconds` / `--qc-max` | 15 / 30 | Clip length, and the video length above which a clip is made |
| `--qc-start S` | auto | Start the clip at S seconds instead (e.g. just before a tap) |
| `--qc-full` | off | Draw the whole video, however long |
| `--compress` | off | Save positions as `.csv.gz` to save disk space on very long videos |
| `--max-frames N` | all | Quick test on the start of a long video |

`groups.csv` is just `well,group` per line (see `groups_example.csv`).

## How it works

1. **Background**: the median of 60 frames spread across each 10-minute segment. Moving larvae vanish
   from the median, leaving an image of the empty plate.
2. **Detection**: each frame is subtracted from the background; pixels more than `--threshold` grey levels
   darker are candidate larva. Inside each well the largest blob is the larva; its centre is the position.
   Anything outside the wells (plate edges, the tapper, labels) is ignored.
3. **Distance**: frame-to-frame steps, ignoring steps under 1 pixel (centroid jitter) and implausibly big jumps,
   summed per bin and converted to mm from the standard well spacing of the plate type.

A larva that stays perfectly still blends into the background and is not "found"; the tracker keeps its
last known position, so it correctly scores ~0 distance. A larva that never moves during a whole video
looks the same as an empty well — the `% found` map will show 0 for both.

If the plate is bumped during a recording, `track` prints a warning with the time of the bump: split the video there and track each part (the wells would be misplaced after it).

Speed: roughly the length of the video for 1080p (it reads the file twice).
