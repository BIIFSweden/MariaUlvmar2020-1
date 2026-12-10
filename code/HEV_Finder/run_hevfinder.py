"""Run HEV Finder on one qptiff without the GUI.

Does the same as the GUI's Run button with all three masks and QuPath export:
tile extraction and masks (qptiff.py), Mask R-CNN detection (vessel.py),
filterVessel.py, then the HEV-filter (code/scripts/filter_vessels.py).

Usage:
    python run_hevfinder.py <slide.qptiff> <output_folder> [allCCL21|random|all|annot]

The default tile mode is allCCL21 ("All tiles containing CCL21+" in the GUI).
The trained weights must be in code/HEV_Finder/maskrcnn_vessels/logs/.
"""
import os
import sys
import time

hev_dir = os.path.dirname(os.path.abspath(__file__))
qptiff_path, out_dir = sys.argv[1], sys.argv[2]
method = sys.argv[3] if len(sys.argv) > 3 else "allCCL21"
out_dir = os.path.abspath(out_dir).rstrip("/\\") + "/"
qptiff_path = os.path.abspath(qptiff_path)

sys.path.insert(0, hev_dir)
sys.path.insert(0, os.path.join(os.path.dirname(hev_dir), "scripts"))
os.chdir(hev_dir)  # vessel.py resolves its paths from the working directory

import qptiff
import filterVessel
import vessel
import filter_vessels

t0 = time.time()
q = qptiff.QPtiff(qptiff_path, out_dir)
q.extractAnnotationsFromQptiff(extractMethod=method, CCL21Mask=True, fatMask=True, metastasisMask=True)
q.saveCOCO()
print(f"Tiles and masks done ({time.time() - t0:.0f} s)", flush=True)

vessel.detect_images(
    q.cocoFilename,
    model_dir=os.path.join(hev_dir, "maskrcnn_vessels", "logs") + "/",
    render_qupath_ROIs=True,
    render_ImageJ_ROIs=True,
    render_RGB_labels=True,
)
print(f"Detection done ({time.time() - t0:.0f} s)", flush=True)

filterVessel.filterVessels(out_dir, 600)
filter_vessels.main(out_dir)
print(f"Done ({time.time() - t0:.0f} s): {out_dir}", flush=True)
