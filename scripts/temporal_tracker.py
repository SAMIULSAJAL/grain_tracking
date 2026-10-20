from pathlib import Path
import gc
import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from scipy.ndimage import distance_transform_edt

def track(frames, initial_masks, checkpoint, gpu=0, source_frames=None, use_drift=True):
    """Yield final masks and status. No validation or area exports."""
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    if not torch.cuda.is_available():
        raise RuntimeError('An NVIDIA CUDA GPU is required.')
    torch.cuda.set_device(gpu)
    INFERENCE_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    IMAGE_SHAPE = next(iter(initial_masks.values())).shape
    FRAMES = frames
    chronological_numbers = source_frames if source_frames is not None else list(range(1, len(frames) + 1))
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                  enable_inst_interactivity=True, device='cuda')
    processor = Sam3Processor(model)
    # Automatic tracking points generated from the approved initial mask.
    MIN_POSITIVE_POINTS = 1
    MAX_POSITIVE_POINTS = 20
    POINT_AREA_FRACTION = .001  # One point per 0.1% of image area.

    USE_DRIFT = use_drift  # Shift prompts and reference with measured image translation.
    # Recent accepted masks are used only to update the tracking points.
    HISTORY_LENGTH = 5
    MIN_HISTORY_MASKS = 3
    HISTORY_MIN_IOU = .65
    MAX_HISTORY_AGE = 10
    TRIPLET_GROUPS = 6
    RANDOM_SEED = 42

    # Disappearance needs a small, shrinking grain and repeated unreliable predictions.
    MIN_CANDIDATE_IOU = .2
    MAX_AREA_GROWTH = 1.8
    MAX_NEIGHBOUR_OVERLAP = .8
    SHRINK_HISTORY = 30
    SMALL_AREA_FRACTION = .25
    SHRINK_RATIO = .8
    MISSING_PATIENCE = 5

    # Spread points inside the approved mask and outside its boundary.
    def spread_points(region, count):
        yy, xx = np.where(region)
        if len(xx) < count:
            raise ValueError(f'Only {len(xx)} eligible pixels for {count} points.')
        coordinates = np.column_stack([xx, yy])
        # Sample a regular grid first to keep the distance calculations small.
        step = max(1, int(np.sqrt(region.size / 12000)))
        grid = (xx % step == 0) & (yy % step == 0)
        if grid.sum() >= count:
            coordinates = coordinates[grid]
        center = coordinates.mean(axis=0)
        chosen = int(np.argmin(((coordinates - center) ** 2).sum(axis=1)))
        distances = np.full(len(coordinates), np.inf)
        points = []
        for _ in range(count):
            point = coordinates[chosen]
            points.append(point.tolist())
            distances = np.minimum(distances, ((coordinates - point) ** 2).sum(axis=1))
            chosen = int(np.argmax(distances))
        return points


    def automatic_points(mask):
        count = int(np.clip(np.ceil(mask.sum() / (mask.size * POINT_AREA_FRACTION)),
                            MIN_POSITIVE_POINTS, MAX_POSITIVE_POINTS))
        count = min(count, int(mask.sum()))
        if count == 0:
            raise ValueError('The approved initial mask is empty.')
        inside_distance = distance_transform_edt(mask)
        interior = inside_distance >= max(1, .15 * inside_distance.max())
        if interior.sum() < count:
            interior = mask
        return spread_points(interior, count), []


    def overlap(first, second):
        union = np.count_nonzero(first | second)
        return float(np.count_nonzero(first & second) / union) if union else 0.0


    def pick_candidate(candidates, scores, negative_points, initial, previous,
                       counts=None, neighbours=None):
        if counts is None:
            counts = {}
        counts.update(empty=0, negative=0, no_overlap=0, valid=0,
                      area_jump=0, low_overlap=0, duplicate=0)
        valid = []
        for index, candidate in enumerate(candidates):
            reason = candidate_rejection(candidate, previous, neighbours or [])
            if reason:
                counts[reason] += 1
                continue
            initial_iou = overlap(candidate, initial)
            previous_iou = overlap(candidate, previous)
            counts['valid'] += 1
            valid.append((.5 * initial_iou + .5 * previous_iou,
                          float(scores[index]), index, initial_iou, previous_iou))
        if not valid:
            return np.zeros_like(initial), -1, np.nan, np.nan, np.nan
        _, _, index, initial_iou, previous_iou = max(valid)
        return candidates[index], index, float(scores[index]), initial_iou, previous_iou


    def candidate_rejection(candidate, previous, neighbours):
        area = np.count_nonzero(candidate)
        previous_area = np.count_nonzero(previous)
        if not area:
            return 'empty'
        if area > MAX_AREA_GROWTH * previous_area:
            return 'area_jump'
        if overlap(candidate, previous) < MIN_CANDIDATE_IOU:
            return 'low_overlap'
        for other in neighbours:
            other_area = np.count_nonzero(other)
            if other_area and overlap(candidate, other) > MAX_NEIGHBOUR_OVERLAP:
                return 'duplicate'
        return ''


    def shrinking_grain(areas, initial_area):
        # Compare medians, so one unusually small mask cannot trigger disappearance.
        values = np.asarray(areas[-SHRINK_HISTORY:], float)
        if len(values) < 6:
            return False
        third = max(2, len(values) // 3)
        earlier = np.median(values[:third])
        recent = np.median(values[-third:])
        return bool(recent <= SMALL_AREA_FRACTION * initial_area
                    and recent <= SHRINK_RATIO * earlier)


    def next_status(status, failures, reliable, shrinking):
        if status == 'disappeared':
            return status, failures
        if reliable:
            return 'tracking', 0
        failures += 1
        if shrinking and failures >= MISSING_PATIENCE:
            return 'disappeared', failures
        return 'uncertain', failures


    def drift_gray(frame):
        image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        # Exclude the fixed timestamp and scale bar at the bottom.
        image = image[:int(image.shape[0] * .88)]
        scale = min(1., 640 / max(image.shape))
        image = cv2.resize(image, None, fx=scale, fy=scale).astype(np.float32)
        image -= image.mean()
        return image, scale


    def measure_drift(frames):
        cumulative = np.zeros(2)
        shifts = [cumulative.copy()]
        rows = [{'frame': 1, 'source_frame': chronological_numbers[0], 'dx_px': 0., 'dy_px': 0., 'response': 1., 'accepted': True}]
        previous, scale = drift_gray(frames[0])
        window = cv2.createHanningWindow((previous.shape[1], previous.shape[0]), cv2.CV_32F)
        for index, frame in enumerate(frames[1:], 1):
            current, current_scale = drift_gray(frame)
            if current.shape != previous.shape or current_scale != scale:
                raise ValueError('All input images must have the same dimensions.')
            step, response = cv2.phaseCorrelate(previous, current, window)
            step = np.asarray(step) / scale
            accepted = bool(np.isfinite(step).all() and np.isfinite(response) and response >= .02 and np.linalg.norm(step) <= .025 * np.hypot(*IMAGE_SHAPE))
            if accepted:
                cumulative += step
            shifts.append(cumulative.copy())
            rows.append({'frame': index + 1, 'source_frame': chronological_numbers[index],
                         'dx_px': cumulative[0], 'dy_px': cumulative[1],
                         'response': response, 'accepted': accepted})
            previous = current
        return np.asarray(shifts), rows


    def translate_mask(mask, shift):
        transform = np.asarray([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32)
        return cv2.warpAffine(mask.astype(np.uint8), transform, (mask.shape[1], mask.shape[0]),
                             flags=cv2.INTER_NEAREST).astype(bool)


    def translate_points(points, shift):
        shifted = np.asarray(points, dtype=float).reshape(-1, 2) + shift
        height, width = IMAGE_SHAPE
        # Drop points that leave the image rather than clipping them onto a boundary.
        valid = (shifted[:, 0] >= 0) & (shifted[:, 0] <= width - 1) & (shifted[:, 1] >= 0) & (shifted[:, 1] <= height - 1)
        return shifted[valid]

    def recent_mask(history, shift, frame_index):
        aligned = [translate_mask(mask, shift - old_shift)
                   for old_frame, mask, old_shift in history
                   if frame_index - old_frame <= MAX_HISTORY_AGE]
        if len(aligned) < MIN_HISTORY_MASKS:
            return None
        # A pixel must occur in more than half of the recent aligned masks.
        combined = np.sum(aligned, axis=0) > len(aligned) / 2
        if not combined.any():
            return None
        if min(overlap(mask, combined) for mask in aligned) < HISTORY_MIN_IOU:
            return None
        return combined


    def accept_for_history(mask, reference):
        if not mask.any() or not reference.any():
            return False
        area_ratio = mask.sum() / reference.sum()
        # Do not let an abrupt area jump or a fragmented mask move the points.
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        largest_fraction = stats[1:, cv2.CC_STAT_AREA].max() / mask.sum()
        return bool(.6 <= area_ratio <= 1.6 and largest_fraction >= .9
                    and overlap(mask, reference) >= HISTORY_MIN_IOU)


    def random_triplets(points, rng):
        count = min(TRIPLET_GROUPS, len(points) * (len(points) - 1) * (len(points) - 2) // 6)
        groups = set()
        while len(groups) < count:
            groups.add(tuple(sorted(rng.choice(len(points), 3, replace=False).tolist())))
        return np.asarray([points[list(group)] for group in sorted(groups)], np.float32)

    positive_points = {}
    negative_points = {}
    for object_id, mask in initial_masks.items():
        positive_points[object_id], negative_points[object_id] = automatic_points(mask)

    # Process each image once, sharing its image features across grains.
    drifts = np.zeros((len(FRAMES), 2))
    if USE_DRIFT:
        drifts, drift_rows = measure_drift(FRAMES)
    previous_shifts = {i: np.zeros(2) for i in initial_masks}
    selected_tracks = {i: [initial_masks[i].copy()] for i in initial_masks}
    previous_selected = {i: mask.copy() for i, mask in initial_masks.items()}
    point_tracks = {i: [] for i in initial_masks}
    point_shifts = {i: np.zeros(2) for i in initial_masks}
    histories = {i: [(0, mask.copy(), np.zeros(2))] for i, mask in initial_masks.items()}
    rng = np.random.default_rng(RANDOM_SEED)
    statuses = {i: 'tracking' for i in initial_masks}
    failures = {i: 0 for i in initial_masks}
    accepted_areas = {i: [int(mask.sum())] for i, mask in initial_masks.items()}
    status_tracks = {i: [] for i in initial_masks}
    for frame_index, frame in enumerate(FRAMES):
        # Freeze the references before processing this frame: grain order cannot change them.
        frame_references = {i: translate_mask(previous_selected[i], drifts[frame_index] - previous_shifts[i])
                            for i in initial_masks if statuses[i] != 'disappeared'}
        with torch.inference_mode(), torch.autocast('cuda', dtype=INFERENCE_DTYPE):
            if frame_index > 0 and frame_references:
                image = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
                state = processor.set_image(PILImage.fromarray(image))
            for object_id, initial in initial_masks.items():
                counts = dict(empty=0, negative=0, no_overlap=0, valid=0, area_jump=0, low_overlap=0, duplicate=0)
                current_positive = translate_points(positive_points[object_id], drifts[frame_index] - point_shifts[object_id])
                history_reference = recent_mask(histories[object_id], drifts[frame_index], frame_index)
                redistributed = history_reference is not None and statuses[object_id] == 'tracking'
                if redistributed:
                    positive_points[object_id], _ = automatic_points(history_reference)
                    point_shifts[object_id] = drifts[frame_index].copy()
                    current_positive = np.asarray(positive_points[object_id], float)
                if statuses[object_id] == 'disappeared':
                    current_positive = np.empty((0, 2))
                point_tracks[object_id] = [current_positive.copy()]
                history_accepted = False
                triplet_count = 0
                if frame_index == 0:
                    selected, index, confidence, initial_iou, previous_iou = initial, -1, np.nan, 1., 1.
                elif statuses[object_id] == 'disappeared':
                    selected, index, confidence, initial_iou, previous_iou = np.zeros_like(initial), -1, np.nan, np.nan, np.nan
                    selected_tracks[object_id] = [selected.copy()]
                else:
                    current_negative = translate_points(negative_points[object_id], drifts[frame_index])
                    reference = translate_mask(initial, drifts[frame_index])
                    previous_reference = frame_references[object_id]
                    if not len(current_positive):
                        raise ValueError(f'All positive points left the image for grain {object_id}.')
                    coordinates = current_positive.astype(np.float32)[:, None, :]
                    labels = np.ones((len(coordinates), 1), np.int32)
                    predicted_masks, scores, _ = model.predict_inst(
                        state, point_coords=coordinates, point_labels=labels,
                        multimask_output=True,
                    )
                    candidates = predicted_masks.reshape(-1, *initial.shape).astype(bool)
                    assert len(candidates) == 3 * len(current_positive), predicted_masks.shape
                    # Keep the independent candidates, then add groups of three points.
                    candidate_scores = scores.reshape(-1)
                    groups = random_triplets(current_positive, rng)
                    triplet_count = len(groups)
                    if triplet_count:
                        group_masks, group_scores, _ = model.predict_inst(
                            state, point_coords=groups,
                            point_labels=np.ones(groups.shape[:2], np.int32),
                            multimask_output=True,
                        )
                        assert group_masks.reshape(-1, *initial.shape).shape[0] == 3 * triplet_count, group_masks.shape
                        candidates = np.concatenate([candidates, group_masks.reshape(-1, *initial.shape).astype(bool)])
                        candidate_scores = np.concatenate([candidate_scores, group_scores.reshape(-1)])
                    selected, index, confidence, initial_iou, previous_iou = pick_candidate(
                        candidates, candidate_scores, [], reference, previous_reference, counts,
                        neighbours=[mask for i, mask in frame_references.items() if i != object_id])
                    selected_tracks[object_id] = [selected.copy()]
                    # Always fall back to an accepted history mask, never to an uncertain prediction.
                    old_frame, old_mask, old_shift = histories[object_id][-1]
                    acceptance_reference = history_reference if history_reference is not None else translate_mask(old_mask, drifts[frame_index] - old_shift)
                    history_accepted = index >= 0 and accept_for_history(selected, acceptance_reference)
                    if history_accepted:
                        histories[object_id].append((frame_index, selected.copy(), drifts[frame_index].copy()))
                        histories[object_id] = histories[object_id][-HISTORY_LENGTH:]
                    shrinking = shrinking_grain(accepted_areas[object_id], int(initial.sum()))
                    statuses[object_id], failures[object_id] = next_status(
                        statuses[object_id], failures[object_id], index >= 0, shrinking)
                    if index >= 0:
                        accepted_areas[object_id].append(int(selected.sum()))
                        previous_selected[object_id] = selected.copy()
                        previous_shifts[object_id] = drifts[frame_index].copy()
                    else:
                        print(f'Frame {chronological_numbers[frame_index]}, grain {object_id}: no valid candidate.')
                status_tracks[object_id].append(statuses[object_id])
        if frame_index == 0 or (frame_index + 1) % 25 == 0 or frame_index + 1 == len(FRAMES):
            print(f'Segmented {frame_index + 1}/{len(FRAMES)} frames', flush=True)
        yield {'frame_index': frame_index,
               'masks': {i: selected_tracks[i][-1].copy() for i in initial_masks},
               'statuses': statuses.copy(), 'drift_xy': drifts[frame_index].copy()}
