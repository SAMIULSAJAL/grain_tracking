"""Shared frame loading and tracking output. Input rules are in README.md."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import gc
import json
import shutil
import subprocess
import numpy as np
import cv2
import torch
import imageio_ffmpeg


def select_frames(folder, direction='forward', start_frame=None, end_frame=None):
    # Required names: frame_1.png, frame_2.png, ... with no gaps.
    folder = Path(folder)
    count = len(list(folder.glob('frame_*.png')))
    if direction not in ['forward', 'backward']:
        raise ValueError("Use 'forward' or 'backward'.")
    start = start_frame if start_frame is not None else (1 if direction == 'forward' else count)
    end = end_frame if end_frame is not None else (count if direction == 'forward' else 1)
    step = 1 if direction == 'forward' else -1
    numbers = list(range(start, end + step, step))
    frames = [folder / f'frame_{number}.png' for number in numbers]
    shape = cv2.imread(str(frames[0])).shape[:2]
    return frames, numbers, shape


def load_initialization(folder):
    folder = Path(folder)
    prompts = json.loads((folder / 'prompts.json').read_text())
    with np.load(folder / 'initial_masks.npz') as saved:
        masks = {int(i): mask.copy() for i, mask in zip(saved['object_ids'], saved['masks'])}
    return prompts, masks


def grain_color(object_id):
    colors = [(0, 255, 255), (255, 70, 255), (80, 255, 80),
              (255, 190, 40), (80, 170, 255), (255, 80, 80)]
    return colors[(object_id - 1) % len(colors)]

def render_video_frame(image, masks, output_width=900):
    height, width = image.shape[:2]
    output_height = round(height * output_width / width)
    output = cv2.resize(image, (output_width, output_height), interpolation=cv2.INTER_AREA)

    for object_id, mask in masks.items():
        small_mask = cv2.resize(
            mask.astype(np.uint8), (output_width, output_height),
            interpolation=cv2.INTER_NEAREST,
        )
        contours, _ = cv2.findContours(
            small_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        color = grain_color(object_id)
        cv2.drawContours(output, contours, -1, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.drawContours(output, contours, -1, color, 1, cv2.LINE_AA)

        yy, xx = np.where(small_mask)
        if len(xx):
            position = int(xx.mean()), int(yy.mean())
            cv2.putText(output, str(object_id), position,
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(output, str(object_id), position,
                        cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return output


def run_tracking(frame_dir, initialization_dir, output_dir, checkpoint, method='temporal',
                 direction='forward', start_frame=None, end_frame=None, gpu=0,
                 video_fps=10, run_folder=None):
    # Both trackers expose the same track(...) function.
    if method == 'native':
        from native_tracker import track
    elif method == 'temporal':
        from temporal_tracker import track
    else:
        raise ValueError("Use 'native' or 'temporal'.")

    frames, numbers, shape = select_frames(frame_dir, direction, start_frame, end_frame)
    prompts, initial_masks = load_initialization(initialization_dir)
    if prompts['source_frame'] != numbers[0] or prompts['dataset'] != Path(frame_dir).name:
        raise ValueError('Choose the initialization for this dataset and starting frame.')
    run = Path(run_folder) if run_folder else Path(output_dir) / datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=True)
    (run / 'predictions').mkdir()  # Use a new folder for every experiment.
    for name in ['prompts.json', 'initial_masks.npz', 'initial_masks_prompts.png']:
        source = Path(initialization_dir) / name
        if source.resolve() != (run / name).resolve():
            shutil.copy2(source, run / name)
    settings = {
        'method': method, 'frame_dir': str(frame_dir), 'checkpoint': str(checkpoint),
        'initialization_dir': str(initialization_dir), 'direction': direction,
        'gpu': gpu, 'video_fps': video_fps, 'complete': False,
        'source_frames': [{'tracking_frame': i + 1, 'source_frame': n, 'filename': frame.name}
                          for i, (n, frame) in enumerate(zip(numbers, frames))],
    }
    (run / 'run.json').write_text(json.dumps(settings, indent=2) + '\n')
    width = 900
    height = round(shape[0] * width / shape[1])
    height += height % 2
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
               '-r', str(video_fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(run / 'tracked_grains.mp4')]
    records = track(frames, initial_masks, checkpoint, gpu=gpu, source_frames=numbers)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    completed = 0
    try:
        with (run / 'tracking_status.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['frame', 'source_frame', 'object_id', 'status'])
            for record in records:
                index = record['frame_index']
                ids = sorted(record['masks'])
                masks = np.stack([record['masks'][i] for i in ids])
                statuses = [record['statuses'][i] for i in ids]
                np.savez_compressed(run / 'predictions' / f'{index + 1:06d}.npz',
                                    object_ids=np.asarray(ids), masks=masks,
                                    source_frame=numbers[index], statuses=np.asarray(statuses),
                                    drift_xy=record['drift_xy'])
                for i, status in zip(ids, statuses):
                    writer.writerow([index + 1, numbers[index], i, status])
                image = cv2.cvtColor(cv2.imread(str(frames[index])), cv2.COLOR_BGR2RGB)
                video_frame = render_video_frame(image, record['masks'], width)
                text = f'Frame {numbers[index]}'
                cv2.putText(video_frame, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(video_frame, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
                if video_frame.shape[0] != height:
                    video_frame = cv2.copyMakeBorder(video_frame, 0, height-video_frame.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                process.stdin.write(video_frame.tobytes())
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == len(frames):
                    print(f'{method}: saved {completed}/{len(frames)} frames', flush=True)
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video export failed. See the FFmpeg message above.')
        if completed != len(frames):
            raise RuntimeError('Tracking stopped before all selected frames were returned.')
        settings['complete'] = True
    finally:
        if not process.stdin.closed:
            process.stdin.close()
        process.wait()
        records.close()
        gc.collect()
        torch.cuda.empty_cache()
        settings['prediction_frames'] = completed
        (run / 'run.json').write_text(json.dumps(settings, indent=2) + '\n')
    return run
