"""SAM3 native video propagation, conditioned on the approved initial masks."""
from pathlib import Path
import tempfile
import numpy as np
import torch


def track(frames, initial_masks, checkpoint, gpu=0, source_frames=None):
    from sam3.model_builder import build_sam3_video_model
    if not torch.cuda.is_available():
        raise RuntimeError('An NVIDIA CUDA GPU is required.')
    torch.cuda.set_device(gpu)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = build_sam3_video_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                  device=f'cuda:{gpu}', compile=False)
    model.eval()
    predictor = model.tracker
    predictor.backbone = model.detector.backbone
    state = None
    try:
        with tempfile.TemporaryDirectory(prefix='sam3_native_') as temporary:
            for index, frame in enumerate(frames):
                (Path(temporary) / f'{index:05d}.jpg').symlink_to(Path(frame).resolve())
            with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
                state = predictor.init_state(video_path=temporary, offload_video_to_cpu=True,
                                             offload_state_to_cpu=True, async_loading_frames=False)
                # Seed the video model from the exact approved masks, not a second set of clicks.
                for object_id, mask in initial_masks.items():
                    predictor.add_new_mask(state, frame_idx=0, obj_id=object_id,
                                           mask=torch.from_numpy(mask.copy()))
                for frame_index, object_ids, _, logits, _ in predictor.propagate_in_video(
                    state, start_frame_idx=0, max_frame_num_to_track=len(frames) - 1,
                    reverse=False, propagate_preflight=True,
                ):
                    arrays = (logits > 0).squeeze(1).cpu().numpy().astype(bool)
                    masks = {int(i): mask for i, mask in zip(object_ids, arrays)}
                    statuses = {i: 'predicted' if mask.any() else 'empty' for i, mask in masks.items()}
                    yield {'frame_index': frame_index, 'masks': masks,
                           'statuses': statuses, 'drift_xy': np.zeros(2)}
    finally:
        if state is not None:
            predictor.clear_all_points_in_video(state)
        # The model and state leave scope when the generator closes. The runner collects memory.
