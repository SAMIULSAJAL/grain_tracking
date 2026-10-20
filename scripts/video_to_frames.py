# Extract a video into numbered PNG frames and record its metadata.
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def extract_frames(input_path, output_dir):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_dir.exists() and any(file.name != '.gitkeep' for file in output_dir.iterdir()):
        raise ValueError('Choose an empty output folder to avoid mixing recordings.')

    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        video.release()
        raise ValueError(f'Cannot open video: {input_path}')
    fps = video.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        video.release()
        raise ValueError('Video FPS could not be read.')
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    width = height = 0
    try:
        while True:
            success, image = video.read()
            if not success:
                break
            count += 1
            height, width = image.shape[:2]
            filename = output_dir / f'frame_{count}.png'
            if not cv2.imwrite(str(filename), image):
                raise OSError(f'Cannot save {filename}')
    finally:
        video.release()
    if count == 0:
        raise ValueError('No video frames could be decoded.')

    metadata = {
        'source_video': str(input_path), 'fps': fps, 'frame_count': count,
        'width': width, 'height': height,
    }
    (output_dir / 'video_info.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved {count} frames ({fps:g} FPS) to {output_dir}')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract every video frame as a numbered PNG.')
    parser.add_argument('--input', required=True, type=Path, help='Input video file')
    parser.add_argument('--output', required=True, type=Path, help='Empty output frame folder')
    arguments = parser.parse_args()
    extract_frames(arguments.input, arguments.output)
