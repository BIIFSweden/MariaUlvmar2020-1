"""
Compute per-vessel area + R/G intensity sums and render an annotated overlay
(`<n>.png_filter_info.png`) for each crop, plus a CSV of all metrics so
thresholds can be picked from the plots / numbers.

Also writes `vesselCount_filtered.csv` with per-crop counts of vessels that
passed the filter, plus `vesselCount_filtered_0.9.csv` and
`vesselCount_filtered_1.1.csv` with additional R/G ratio cutoffs.

Usage:
    python filter_vessels.py                 # launch GUI (folder picker)
    python filter_vessels.py <results_dir>   # headless / CLI mode
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.draw import polygon as sk_polygon


# Filtering thresholds (kept here so the GUI build can be tweaked in one place).
AREA_T = 1200
RED_T = 20000
GREEN_T = 10000


def load_font(size=14):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def vessel_metrics(img_rgb, xs_local, ys_local):
    """Return (area_px, sum_R, sum_G) for one vessel polygon."""
    h, w = img_rgb.shape[:2]
    rr, cc = sk_polygon(ys_local, xs_local, shape=(h, w))
    if rr.size == 0:
        return 0, 0, 0
    area = int(rr.size)
    sum_r = int(img_rgb[rr, cc, 0].sum())
    sum_g = int(img_rgb[rr, cc, 1].sum())
    return area, sum_r, sum_g


# The mask PNGs are downsampled by 8 relative to the crop / vessel coordinate
# system used in qupath_rois.json. Same scale the legacy filterVessel.py uses.
MASK_SCALE = 8


def apply_mask_classes(rois, results_dir, log=print):
    """Reassign class 4/5/6 in-place using mask_CCL21 / mask_fat / mask_metastasis,
    matching the bbox-center lookup from the legacy filterVessel.py.

    Precedence is last-wins (metastasis > fat > CCL21-) — that matches how the
    legacy script overwrites the field with sequential `if` blocks.
    """
    masks = {}
    for name, key in (("mask_CCL21.png", "ccl21"),
                      ("mask_fat.png", "fat"),
                      ("mask_metastasis.png", "met")):
        p = results_dir / name
        if not p.is_file():
            log(f"[skip] {name} not found")
            continue
        arr = np.array(Image.open(p).convert("L"))
        masks[key] = arr
        log(f"[ok]   loaded {name} ({arr.shape[1]}x{arr.shape[0]})")

    if not masks:
        return masks

    def lookup(mask, gx, gy):
        cx = int((min(gx) + max(gx)) / 2.0 / MASK_SCALE)
        cy = int((min(gy) + max(gy)) / 2.0 / MASK_SCALE)
        if 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1]:
            return mask[cy, cx]
        return 0

    n_annot = len(rois["xCoords_crop"])
    for i in range(n_annot):
        n_vess = len(rois["classes"][i])
        for j in range(n_vess):
            gx = rois["xCoords_vessel"][i][j]
            gy = rois["yCoords_vessel"][i][j]
            if not gx or not gy:
                continue
            # Order matters: matches the legacy overwrite chain.
            if "ccl21" in masks and lookup(masks["ccl21"], gx, gy) == 0:
                rois["classes"][i][j] = 4  # CCL21 negative
            if "fat" in masks and lookup(masks["fat"], gx, gy) != 0:
                rois["classes"][i][j] = 5  # close to fat
            if "met" in masks and lookup(masks["met"], gx, gy) != 0:
                rois["classes"][i][j] = 6  # close to metastasis

    return masks


def ccl21_positive_ratio(mask_ccl21, x_crop, y_crop):
    """Fraction of CCL21+ pixels inside a crop's bounding box on the downsampled mask.
    Coordinate convention matches the legacy filterVessel.py (y -> rows, x -> cols)."""
    x1 = int(y_crop[0] / MASK_SCALE)
    x2 = int(y_crop[2] / MASK_SCALE)
    y1 = int(x_crop[0] / MASK_SCALE)
    y2 = int(x_crop[2] / MASK_SCALE)
    sub = mask_ccl21[x1:x2 + 1, y1:y2 + 1]
    if sub.size == 0:
        return 0.0
    return float(np.count_nonzero(sub)) / sub.size


def is_filtered_out(area, sr, sg, area_t=AREA_T, red_t=RED_T, green_t=GREEN_T):
    """True if the vessel should be drawn with a red contour (i.e. discarded)."""
    if area < area_t and (sr < red_t * 3 or sg < green_t * 3):
        return True
    if area < int(area_t * 1.2) and sr < red_t and sg < green_t:
        return True
    return False


def build_kept_per_crop(all_vessels, ratio_threshold=None):
    """Filter vessels and group kept classes by crop.
    all_vessels: list of (crop_idx, cls, area, sr, sg, ratio) tuples."""
    kept = {}
    for crop_idx, cls, area, sr, sg, ratio in all_vessels:
        kept.setdefault(crop_idx, [])
        if is_filtered_out(area, sr, sg):
            continue
        if ratio_threshold is not None and ratio < ratio_threshold:
            continue
        kept[crop_idx].append(cls)
    return kept


def render_overlay(img_rgb, polys_local, metrics, out_path):
    """polys_local: list of (xs, ys) in image coords. metrics: list of (area, R, G, ratio)."""
    overlay = Image.fromarray(img_rgb).convert("RGB")
    draw = ImageDraw.Draw(overlay)
    font = load_font(14)
    h, w = img_rgb.shape[:2]

    for j, ((xs, ys), (area, sr, sg, ratio)) in enumerate(zip(polys_local, metrics)):
        pts = list(zip(xs, ys))
        contour_red = is_filtered_out(area, sr, sg)

        if len(pts) >= 2:
            draw.line(pts + [pts[0]], fill=(255, 0, 0) if contour_red else (0, 255, 255), width=2)

        area_color = (255, 128, 128) if area < AREA_T else (255, 255, 0)
        red_color = (255, 128, 128) if sr < RED_T else (255, 255, 0)
        green_color = (255, 128, 128) if sg < GREEN_T else (255, 255, 0)
        ratio_color = (255, 128, 128) if ratio < 1.0 else (255, 255, 0)

        text_lines = [
            (f"#V{j}", (255, 255, 255)),
            (f"Area: {area}px", area_color),
            (f"Red: {sr}", red_color),
            (f"Green: {sg}", green_color),
            (f"R/G: {ratio:.2f}", ratio_color),
        ]
        tx = min(max(xs) + 4, w - 130)
        ty = min(max(min(ys), 0), h - 50)
        for idx, (line, color) in enumerate(text_lines):
            y_offset = ty + idx * 16
            for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                draw.text((tx + dx, y_offset + dy), line, fill=(0, 0, 0), font=font)
            draw.text((tx, y_offset), line, fill=color, font=font)

    overlay.save(out_path)


def write_vessel_count(results_dir, kept_per_crop, ccl21_ratios,
                       filename="vesselCount_filtered.csv"):
    """Header matches the legacy filterVessel.py output exactly so downstream
    tools can consume either CSV interchangeably."""
    header = [
        "annotation",
        "non dilated",
        "semi dilated",
        "fully dilated",
        "CCL21-",
        "close to fat",
        "close to metastasis",
        "CCL21+ ratio",
    ]
    rows = [header]
    for crop_idx in sorted(kept_per_crop):
        counts = [0] * 6
        for c in kept_per_crop[crop_idx]:
            if isinstance(c, int) and 1 <= c <= 6:
                counts[c - 1] += 1
        rows.append([crop_idx] + counts + [ccl21_ratios.get(crop_idx, 0)])
    csv_path = results_dir / filename
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    return csv_path


def main(results_dir, log=print):
    # PowerShell quirk: a trailing `\` before the closing quote escapes it, so
    # paths come in with a literal `"` tacked on. Strip stray quotes/whitespace.
    results_dir = Path(str(results_dir).strip().strip('"').strip("'"))
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results_dir not found: {results_dir}")
    rois_path = results_dir / "qupath_rois.json"
    if not rois_path.is_file():
        raise FileNotFoundError(f"qupath_rois.json not found in: {results_dir}")
    with open(rois_path) as f:
        rois = json.load(f)

    masks = apply_mask_classes(rois, results_dir, log=log) or {}

    xs_crop = rois["xCoords_crop"]
    ys_crop = rois["yCoords_crop"]
    xs_vessel = rois["xCoords_vessel"]
    ys_vessel = rois["yCoords_vessel"]
    classes = rois["classes"]
    scores = rois["scores"]

    csv_rows = [("crop", "vessel_id", "class", "score", "area_px",
                 "sum_R", "sum_G", "ratio_R_G", "kept")]
    all_vessels = []       # (crop_idx, cls, area, sr, sg, ratio) for ratio-filtered counts
    kept_per_crop = {}     # default filter (no ratio cutoff)
    ccl21_ratios = {}

    for i, (cx, cy, vxs, vys, cls, scs) in enumerate(
        zip(xs_crop, ys_crop, xs_vessel, ys_vessel, classes, scores)
    ):
        crop_idx = i + 1
        crop_name = f"{crop_idx}.png"
        img_path = results_dir / crop_name
        kept_per_crop.setdefault(crop_idx, [])
        if "ccl21" in masks:
            ccl21_ratios[crop_idx] = ccl21_positive_ratio(masks["ccl21"], cx, cy)
        else:
            ccl21_ratios[crop_idx] = 0
        if not img_path.exists():
            log(f"[skip] {crop_name} not found")
            continue

        img_rgb = np.array(Image.open(img_path).convert("RGB"))
        ox, oy = cx[0], cy[0]  # top-left of the crop in global qptiff coords

        polys_local, metrics = [], []
        for j, (gx, gy) in enumerate(zip(vxs, vys)):
            xs_l = [x - ox for x in gx]
            ys_l = [y - oy for y in gy]
            area, sr, sg = vessel_metrics(img_rgb, xs_l, ys_l)
            ratio = round(sr / sg, 4) if sg > 0 else float("inf")
            polys_local.append((xs_l, ys_l))
            metrics.append((area, sr, sg, ratio))
            kept = not is_filtered_out(area, sr, sg)
            if kept:
                kept_per_crop[crop_idx].append(cls[j])
            all_vessels.append((crop_idx, cls[j], area, sr, sg, ratio))
            csv_rows.append((crop_idx, f"V{j}", cls[j], f"{scs[j]:.4f}",
                             area, sr, sg, ratio, int(kept)))

        out_img = results_dir / f"{crop_name}_filter_info.png"
        render_overlay(img_rgb, polys_local, metrics, out_img)
        log(f"[ok]   {out_img.name}  ({len(polys_local)} vessels, "
            f"{len(kept_per_crop[crop_idx])} kept)")

    # ---- CSV with per-vessel metrics ----------------------------------------
    csv_path = results_dir / "vessel_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    log(f"[ok]   {csv_path.name}")

    # ---- Vessel counts: default filter (no ratio cutoff) --------------------
    count_path = write_vessel_count(
        results_dir, kept_per_crop, ccl21_ratios, "vesselCount_filtered.csv")
    log(f"[ok]   {count_path.name}")

    # ---- Vessel counts: with R/G ratio cutoffs --------------------------------
    for ratio_t in (0.9, 1.1):
        kept = build_kept_per_crop(all_vessels, ratio_threshold=ratio_t)
        # Ensure every crop is present even if all vessels were filtered out
        for crop_idx in ccl21_ratios:
            kept.setdefault(crop_idx, [])
        fname = f"vesselCount_filtered_{ratio_t}.csv"
        count_path = write_vessel_count(results_dir, kept, ccl21_ratios, fname)
        log(f"[ok]   {count_path.name}")


def run_gui():
    """Tiny tkinter UI: pick a folder, run the filter, stream logs to a text box."""
    import threading
    import queue
    import tkinter as tk
    from tkinter import filedialog, scrolledtext

    root = tk.Tk()
    root.title("Vessel Filter")
    root.geometry("700x460")

    folder_var = tk.StringVar()

    top = tk.Frame(root, padx=10, pady=10)
    top.pack(fill=tk.X)
    tk.Label(top, text="Results folder:").pack(side=tk.LEFT)
    entry = tk.Entry(top, textvariable=folder_var)
    entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

    def browse():
        d = filedialog.askdirectory(title="Select folder containing qupath_rois.json")
        if d:
            folder_var.set(d)

    tk.Button(top, text="Browse...", command=browse).pack(side=tk.LEFT)

    log_box = scrolledtext.ScrolledText(root, height=20, font=("Consolas", 9))
    log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 5))

    log_q = queue.Queue()

    def gui_log(msg):
        log_q.put(str(msg))

    def drain_log():
        try:
            while True:
                msg = log_q.get_nowait()
                log_box.insert(tk.END, msg + "\n")
                log_box.see(tk.END)
        except queue.Empty:
            pass
        root.after(100, drain_log)

    bottom = tk.Frame(root, padx=10, pady=5)
    bottom.pack(fill=tk.X)

    def worker(folder):
        try:
            main(Path(folder), log=gui_log)
            gui_log("\nDone.")
        except Exception as e:
            import traceback
            gui_log(f"Error: {e}")
            gui_log(traceback.format_exc())
        finally:
            root.after(0, lambda: run_btn.config(state=tk.NORMAL))

    def run():
        folder = folder_var.get().strip().strip('"').strip("'")
        if not folder:
            gui_log("Please select a folder first.")
            return
        log_box.delete(1.0, tk.END)
        run_btn.config(state=tk.DISABLED)
        threading.Thread(target=worker, args=(folder,), daemon=True).start()

    run_btn = tk.Button(bottom, text="Run filter", command=run,
                        bg="#2e7d32", fg="white", padx=20, pady=4)
    run_btn.pack(side=tk.LEFT)
    tk.Button(bottom, text="Quit", command=root.destroy, padx=15).pack(side=tk.RIGHT)

    drain_log()
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            main(Path(sys.argv[1]))
        except Exception as e:
            sys.exit(str(e))
    else:
        run_gui()