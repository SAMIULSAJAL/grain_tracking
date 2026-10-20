"""SAM3 image model: load a frame, generate preview masks, release GPU memory."""
from pathlib import Path
import gc
import numpy as np
import cv2
import torch
from PIL import Image as PILImage

def load_preview(frame, checkpoint, gpu=0):
    """Load the image model and encode the starting frame once."""
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    if not torch.cuda.is_available() or not 0 <= gpu < torch.cuda.device_count():
        raise ValueError('Select an available NVIDIA CUDA GPU.')
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    image = cv2.imread(str(frame))
    if image is None:
        raise ValueError(f'Cannot read image: {frame}')
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    torch.cuda.set_device(gpu)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                  enable_inst_interactivity=True, device='cuda')
    processor = Sam3Processor(model)
    with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
        state = processor.set_image(PILImage.fromarray(image))
    return {'model': model, 'processor': processor, 'state': state,
            'image': image, 'dtype': dtype, 'gpu': gpu}



@torch.inference_mode()
def predict_masks(preview, grains):
    masks = {}
    torch.cuda.set_device(preview['gpu'])
    with torch.autocast('cuda', dtype=preview['dtype']):
        for grain in grains:
            if not grain['points']:
                continue
            candidates, scores, _ = preview['model'].predict_inst(
                preview['state'], point_coords=np.asarray(grain['points'], np.float32),
                point_labels=np.asarray(grain['labels'], np.int32), multimask_output=True)
            masks[grain['id']] = candidates[int(np.argmax(scores))].astype(bool)
    return masks



def release_preview(preview):
    """Call after closing the selector and before loading either tracker."""
    gpu = preview.get('gpu', 0)
    preview.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)
        torch.cuda.empty_cache()

