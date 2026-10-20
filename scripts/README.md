# Python code

- video_to_frames.py: video to numbered PNG frames.
- native_tracker.py: native video propagation from approved masks.
- temporal_tracker.py: final V12 temporal tracking.
- initial_interface.py: point controls, mask display, initialization saving; no model-loading or GPU code. It calls a supplied prediction function.
- sam3_image_model.py: SAM3 image-model loading, preview predictions and memory cleanup.
- tracking_utils.py: shared input checks and prediction/status/video export.

Only functions are used. Notebooks add scripts/ to their import path. Example extraction: `python scripts/video_to_frames.py --input recording.mp4 --output datasets/my_recording`.
