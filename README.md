# Cancer-induced vascular changes

Lymph node tumor metastasis is one of the most important prognostic factors in human cancer and correlate with an increased risk for further metastatic spread in several types of cancer, including breast cancer and pancreatic cancer, which are tumor types we focus on in our studies. We have identified cancer-induced vascular changes that can provide value as biomarkers. To evaluate this further we have developed HEV Finder, a new automated image analysis tool that recognizes and characterizes changes of the vasculature in biobank lymph node samples from patients with different types of cancer and invasiveness.

![Graphical abstract](../../blob/master/img/graphical_abstract.png?raw=true)

## Code

- HEV Finder is using a mask RCNN deep learning model, based on [BupyeongHealer/Mask_RCNN_tf_2.x](https://github.com/BupyeongHealer/Mask_RCNN_tf_2.x). The detail of the Mask-RCNN implementation can be found in [code/maskrcnn_vessels](https://github.com/BIIFSweden/MariaUlvmar2020-1/tree/master/code/maskrcnn_vessels) and a notebook inspecting the vessel classification in [code/maskrcnn_vessels/samples/vessels/inspect_vessels_model.ipynb](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/maskrcnn_vessels/samples/vessels/inspect_vessels_model.ipynb).

- The HEV Finder Graphical User Interface is built on PySimpleGUI and can be found in the [code/HEV_Finder](https://github.com/BIIFSweden/MariaUlvmar2020-1/tree/master/code/HEV_Finder) directory. To run it from source, start `DeepImageClassifier.py` from inside `code/HEV_Finder`, with the trained model weights in `code/HEV_Finder/maskrcnn_vessels/logs/`. Package versions are listed in [requirements.txt](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/HEV_Finder/requirements.txt). PySimpleGUI 4.30.0 is no longer available on PyPI, so the same pipeline can also be run without the GUI using [pixi](https://pixi.sh), from `code/HEV_Finder`:

  ```
  pixi run hevfinder <slide.qptiff> <output_folder>            # tiles in the CCL21+ region
  pixi run hevfinder <slide.qptiff> <output_folder> random     # random tiles
  ```

  This runs tile and mask extraction, vessel detection, `filterVessel.py` and the HEV-filter (below) in one go.

- The QuPath script used to import classification into QuPath is located in the [code/QuPath](https://github.com/BIIFSweden/MariaUlvmar2020-1/tree/master/code/QuPath) directory.

- The HEV-filter post-processing script is [code/scripts/filter_vessels.py](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/scripts/filter_vessels.py). See [HEV-filter](#hev-filter) below.

## HEV-filter

The HEV-filter runs on a results folder produced by HEV Finder. HEV Finder first runs its built-in [filterVessel.py](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/HEV_Finder/filterVessel.py), which removes vessels that touch a crop edge, overlapping vessels and vessels under 600 px², and writes `vesselCount.csv`. The HEV-filter then works on what remains.

The folder must contain `qupath_rois.json` and the crop images `1.png`, `2.png`, and so on. If `mask_CCL21.png`, `mask_fat.png` and `mask_metastasis.png` are present, they are used to set vessel classes (CCL21-, close to fat, close to metastasis) in the same way as `filterVessel.py`.

For each vessel, the HEV-filter:

- gives it an ID within its crop (`V0`, `V1`, ...);
- measures its area (pixels inside the vessel outline), its summed red (PNAd) and green (CLDN5) intensities, and the red/green ratio;
- flags it as a likely false detection if either of these holds:
  - area under 1,200 px², and summed red under 60,000 or summed green under 30,000;
  - area under 1,440 px², and summed red under 20,000 and summed green under 10,000.

The thresholds (`AREA_T = 1200`, `RED_T = 20000`, `GREEN_T = 10000`) are set at the top of the script.

It writes these files to the same folder:

| File | Content |
|---|---|
| `vessel_metrics.csv` | One row per vessel: crop, vessel ID, class, detection score, area, summed red, summed green, red/green ratio, and whether it was kept (1) or flagged (0). |
| `<n>.png_filter_info.png` | Quality-control image for each crop. Kept vessels are outlined in cyan and flagged ones in red, with ID, area, red, green and red/green ratio printed next to each. Area under 1,200 px², red under 20,000, green under 10,000 and red/green under 1.0 are shown in pink. |
| `vesselCount_filtered.csv` | Number of kept vessels per class for each crop, plus the CCL21+ ratio. Same columns as `vesselCount.csv`. |
| `vesselCount_filtered_0.9.csv`, `vesselCount_filtered_1.1.csv` | As above, also leaving out vessels with a red/green ratio below 0.9 or 1.1. |

To run it with Python 3.8, install the versions in [code/scripts/requirements.txt](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/scripts/requirements.txt) (`pip install -r code/scripts/requirements.txt`). scikit-image 0.17.2 reproduces the published measurements; newer versions give about 1% larger vessel areas.

```
python code/scripts/filter_vessels.py                 # opens a window to choose the results folder
python code/scripts/filter_vessels.py <results_folder> # runs without a window
```

To build a standalone Windows program (`VesselFilter.exe`), run [code/scripts/build_exe.bat](https://github.com/BIIFSweden/MariaUlvmar2020-1/blob/master/code/scripts/build_exe.bat) from `code/scripts` in a Python environment that also has `pyinstaller`.

## Acknowledgement

This project has support from the BioImage Informatics Facility, a unit of the National Bioinformatics Infrastructure Sweden NBIS, with funding from SciLifeLab, National Microscopy Infrastructure NMI (VR-RFI 2019-00217), and the Chan-Zuckerberg Initiative.
