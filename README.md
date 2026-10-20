# Grain tracking thesis

A small research workflow: select initial grain masks, run Native or Temporal tracking, and save predictions. Validation and physical analysis will be added separately later. All code uses functions, lists, dictionaries and NumPy.

## Input rules

Follow these rules; the code does not try to repair other formats.

1. Each dataset folder contains PNG images named exactly **frame_1.png, frame_2.png, ... frame_N.png**. Start at 1, with no missing numbers, padding or extra PNG images.
2. Every frame has the same height and width.
3. Select initialization on the first frame of the requested tracking range. Keep grain IDs unchanged when comparing methods. Initial masks must be nonempty and must not overlap.
4. Use a valid SAM3 checkpoint and an available NVIDIA CUDA GPU.
5. Use a new run folder for each experiment. A run is ready for later analysis only when run.json has `complete: true`.
6. `VIDEO_FPS` controls playback only. Physical growth rates require the original acquisition timestamps.

The full workspace and handover backup contain six datasets as physical image copies with the required names. Dataset files are not included in this Git repository. The original datasets remain unchanged. Copied annotation masks use matching names: datasets/S36/frame_100.png corresponds to annotations/S36/grain_N/frame_100.tif. The combined thermal sequence has 463 frames: 170 from 700anneal, followed by 293 from 700anneal2.

To extract a new video:

```bash
python scripts/video_to_frames.py --input recording.mp4 --output datasets/my_recording
```

Use an empty output folder. The converter writes the required frame names and video_info.json.

## Code

```text
scripts/
├── video_to_frames.py       # Video -> numbered PNG frames
├── native_tracker.py        # SAM3 native video propagation
├── temporal_tracker.py      # Our final V12 temporal selection
├── initial_interface.py     # Prompt controls, display and saving
├── sam3_image_model.py      # SAM3 initial-mask preview
└── tracking_utils.py        # Shared loading and output saving
```

Tracking algorithms and thresholds are unchanged. Temporal still uses mask areas internally for point counts, candidate selection and disappearance, but exports no area measurements or plots. The interface calls a prediction function; it does not load models itself.

## Your tracking experiments

Open **tracking_methods/tracking.ipynb** and choose:

```python
DATASET = '700anneal2'
TRACKING_MODEL = 'temporal'  # or 'native'
DIRECTION = 'forward'       # or 'backward'
START_FRAME = None
END_FRAME = None
```

Run the cells in order: load frames, load the preview, select/refine points, save initialization, close the preview, then track.

Full backward tracking: DIRECTION='backward', START_FRAME=None, END_FRAME=None. Select initial masks on the final dataset frame. To track from the final frame down to frame 90, use END_FRAME=90. Both methods receive the selected sequence in processing order.

Outputs go under tracking_methods/native/outputs or temporal/outputs.

## Shared initialization for controlled runs

Open validation/initialization/select_initial_masks.ipynb to select points and approve masks once. It saves:

```text
validation/initialization/DATASET/selection_0/
├── prompts.json
├── initial_masks.npz
└── initial_masks_prompts.png
```

In the full workspace, approved initializations for 700anneal2, S36, S40 and S43 are preserved in each dataset's selection_0 folder. These selections are not included in Git; create your own selection using the initialization notebook or copy a saved selection from the handover backup. The initialization notebook defaults to SELECTION_NAME='selection_1' for a new set of points and masks. Use selection_2, selection_3, etc. for further selections. The tracking runner defaults to selection_0; change its SELECTION_NAME to use your new selection. Do not overwrite a selection already used for an experiment.

Open validation/run_tracking.ipynb and run once with TRACKING_MODEL='native', then once with 'temporal', keeping the same DATASET, SELECTION_NAME and frame range. For a quick test set END_FRAME=2.

Both methods receive the same approved masks. Native resizes masks internally and may return a slightly different starting prediction; we retain its genuine output. This is a mask-conditioned Native workflow, different from the earlier point-conditioned Native baseline. Do not reuse old comparison scores for these new runs.

## Saved outputs

```text
run_.../
├── run.json
├── prompts.json
├── initial_masks.npz
├── initial_masks_prompts.png
├── predictions/000001.npz ...
├── tracking_status.csv
└── tracked_grains.mp4
```

Prediction filenames follow processing order. Each NPZ stores grain IDs, boolean masks at original resolution, source-frame number, status and global drift. run.json records method, paths, direction, GPU, playback FPS and frame mapping. There are no fingerprints or schema-version checks.

Temporal status is tracking, uncertain or disappeared. Native status is predicted or empty. Empty/uncertain predictions are not physical measurements of a vanished grain. Native does not apply our custom global drift correction; its saved drift is zero.

The output video shows boundaries, IDs and source-frame numbers. Validation will read predictions plus manual annotations. Analysis will calculate areas, diameters, consecutive IoU, area changes and physical quantities. validation/comparison/ is reserved for the final paired validation tables.

## Environment and local files

There is no virtual environment bundled in this folder. The completed runs used Python 3.12.3 from `playground/matsam/venv` on Turing. On another machine, recreate the environment rather than copying that server environment.

Tested configuration: Linux, NVIDIA A100 GPU, PyTorch 2.10.0+cu128, torchvision 0.25.0 and CUDA 12.8 runtime. The supplied notebooks require an NVIDIA CUDA GPU; CPU-only and macOS/MPS execution are not implemented. A compatible NVIDIA driver, Python 3.12 with venv support, Git and internet access are needed for installation. Git is needed to install the upstream dependency even if this downloaded folder has no Git history.

From the downloaded grain_tracking_thesis directory:

```bash
bash setup.sh
source .venv/bin/activate
jupyter lab
```

Select the **Grain Tracking Thesis** notebook kernel. setup.sh creates .venv, installs the CUDA 12.8 PyTorch wheels, installs requirements.txt and registers that kernel. The requirements file records the direct dependencies at the versions installed in the working environment; it is not a complete lockfile of all transitive dependencies. The dependency update was checked against the existing environment, not a fresh environment installation.

SAM3 is installed automatically from its upstream Git repository at revision `660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7`. The source used for the runs was at this exact revision with no local changes; no code from the old playground folder is needed after installing this dependency. There is no vendor clone in this project.

This Git repository contains code, notebooks and documentation. It excludes checkpoints, datasets, annotations, saved selections and run outputs. The full personal and handover backups contain those files as physical copies. For a fresh clone, obtain the checkpoint following the [upstream SAM3 instructions](https://github.com/facebookresearch/sam3), place it at checkpoints/sam3.pt, and add numbered PNG frames under datasets/DATASET/. You can then create initial masks and run tracking. For controlled runs, create or copy a saved selection before opening validation/run_tracking.ipynb.

Tracking is implemented here. Calculation of validation metrics, comparison tables and physical analysis remains future work; the corresponding folders currently document their intended purpose.

Annotation filenames retain their actual frame numbers: frame_1.tif, frame_100.tif, frame_200.tif, etc. Missing files mean no manual annotation, not an absent grain. Original annotations outside this workspace are unchanged.
