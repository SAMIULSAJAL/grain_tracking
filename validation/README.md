# Controlled tracking first; validation metrics later

1. Use initialization/select_initial_masks.ipynb to select and approve initial masks once. Four existing approved selections are available under DATASET/selection_0. Set SELECTION_NAME='selection_1' in the initialization notebook to save a new selection.
2. Run run_tracking.ipynb with TRACKING_MODEL='native' or 'temporal'. Choose SELECTION_NAME='selection_0' for existing masks, or your new selection name. Keep initialization, frames and range the same for a comparison.
3. Later, a separate validation notebook will read the saved predictions and manual annotations. No validation metrics are implemented in this runner.

native_tracker.py uses the native video model conditioned on saved masks. temporal_tracker.py retains the V12 candidate selection, drift, recent-mask prompt redistribution and disappearance rules. initial_interface.py provides the prompt interface; sam3_image_model.py loads the image model and generates masks. tracking_utils.py only handles input checks, provenance and output export. All code uses functions, not custom classes.
