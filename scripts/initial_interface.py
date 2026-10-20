"""Prompt controls, mask display and saving. No model loading or GPU inference code."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from tracking_utils import grain_color

def check_prompts(grains):
    if not grains:
        raise ValueError('Select at least one grain.')
    for grain in grains:
        points = np.asarray(grain['points'], dtype=float)
        labels = np.asarray(grain['labels'])
        if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(labels):
            raise ValueError('Each point needs an x/y coordinate and a label.')
        if not np.isfinite(points).all() or not np.isin(labels, [0, 1]).all() or not np.any(labels == 1):
            raise ValueError('Each grain needs at least one positive point; labels must be 0 or 1.')



def create_selector(image, predict_function, frame, source_frame, dataset, output_folder, direction='forward'):
    """Display the shared interface; return its save/close functions and controls."""
    first_image = image
    IMAGE_SHAPE = first_image.shape[:2]
    RUN = Path(output_folder)
    PROMPT_FILE = RUN / 'prompts.json'
    FRAMES = [Path(frame)]
    DATASET = dataset
    start = source_frame
    DIRECTION = direction
    # Build the point-selection interface with functions and simple lists.
    grains = []
    history = []
    preview_masks = {}
    interface_busy = False
    changing_dropdown = False

    mode = widgets.ToggleButtons(options=['New grain', 'Refine grain'])
    grain_menu = widgets.Dropdown(options=[], description='Grain:')
    point_type = widgets.ToggleButtons(
        options=[('Include (+)', 1), ('Exclude (-)', 0)], value=1
    )
    undo_button = widgets.Button(description='Undo')
    clear_button = widgets.Button(description='Clear points')
    remove_button = widgets.Button(description='Remove grain')
    save_button = widgets.Button(description='Save prompts', button_style='success')
    status = widgets.Label(value='Select a grain, then refine with positive or negative points.')

    with plt.ioff():
        selector_figure, selector_axis = plt.subplots(figsize=(6.5, 5))
    selector_figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    selector_figure.canvas.header_visible = False
    selector_figure.canvas.footer_visible = False
    selector_figure.canvas.toolbar_position = 'bottom'
    selector_figure.canvas.layout.width = '700px'
    selector_figure.canvas.layout.height = '550px'


    def selected_grain():
        return next(grain for grain in grains if grain['id'] == grain_menu.value)


    def refresh_grain_menu(selected_id=None):
        nonlocal changing_dropdown
        changing_dropdown = True
        grain_menu.options = [(f'grain_{grain["id"]}', grain['id']) for grain in grains]
        if selected_id in [grain['id'] for grain in grains]:
            grain_menu.value = selected_id
        changing_dropdown = False


    def set_buttons():
        has_grain = grain_menu.value is not None
        point_type.disabled = interface_busy or mode.value == 'New grain' or not has_grain
        undo_button.disabled = interface_busy or not history
        clear_button.disabled = interface_busy or not has_grain
        remove_button.disabled = interface_busy or not has_grain
        ready = bool(grains) and all(len(grain['points']) == len(grain['labels']) and 1 in grain['labels'] for grain in grains)
        save_button.disabled = interface_busy or not ready


    def draw_selector():
        selector_axis.clear()
        selector_axis.imshow(first_image)

        for object_id, mask in preview_masks.items():
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            color = np.asarray(grain_color(object_id)) / 255
            for contour in contours:
                points = contour[:, 0]
                if len(points) > 1:
                    points = np.vstack([points, points[0]])
                    selector_axis.plot(points[:, 0], points[:, 1], color='black', linewidth=2.1)
                    selector_axis.plot(points[:, 0], points[:, 1], color=color, linewidth=.8)

        if grain_menu.value is not None:
            grain = selected_grain()
            for (x, y), label in zip(grain['points'], grain['labels']):
                selector_axis.scatter(
                    [x], [y], s=16, marker='o' if label else 'x',
                    c='#00dd55' if label else '#ff3333', linewidths=.8,
                )
            status.value = (
                f'grain_{grain["id"]}: {grain["labels"].count(1)} positive, '
                f'{grain["labels"].count(0)} negative'
            )
        elif not grains:
            status.value = 'Select a grain, then refine with positive or negative points.'

        selector_axis.axis('off')
        selector_figure.canvas.draw_idle()
        set_buttons()


    def change_prompts(action):
        nonlocal grains, history, preview_masks, interface_busy
        if interface_busy:
            return
        old_grains = deepcopy(grains)
        interface_busy = True
        set_buttons()
        try:
            selected_id = action()
            preview_masks = predict_function(grains)
            history.append(old_grains)
            history = history[-100:]
            refresh_grain_menu(selected_id)
            draw_selector()
        except Exception as error:
            grains = old_grains
            status.value = str(error)
        finally:
            interface_busy = False
            set_buttons()


    def click_image(event):
        if interface_busy or event.inaxes != selector_axis or event.button != 1 or event.dblclick:
            return
        if selector_axis.get_navigate_mode() or event.xdata is None or event.ydata is None:
            return

        height, width = IMAGE_SHAPE
        x = int(np.clip(round(event.xdata), 0, width - 1))
        y = int(np.clip(round(event.ydata), 0, height - 1))

        if mode.value == 'New grain':
            def add_grain():
                object_id = max([grain['id'] for grain in grains], default=0) + 1
                grains.append({'id': object_id, 'points': [[x, y]], 'labels': [1]})
                return object_id
            change_prompts(add_grain)
        elif grain_menu.value is not None:
            def add_point():
                selected_grain()['points'].append([x, y])
                selected_grain()['labels'].append(point_type.value)
                return grain_menu.value
            change_prompts(add_point)


    def undo(_=None):
        nonlocal grains, preview_masks
        if history:
            grains = history.pop()
            preview_masks = predict_function(grains)
            refresh_grain_menu()
            draw_selector()


    def clear_points(_=None):
        if grain_menu.value is not None:
            def clear_selected():
                selected_grain()['points'].clear()
                selected_grain()['labels'].clear()
            change_prompts(clear_selected)


    def remove_grain(_=None):
        if grain_menu.value is not None:
            object_id = grain_menu.value
            change_prompts(lambda: grains.__setitem__(
                slice(None), [grain for grain in grains if grain['id'] != object_id]
            ))


    def save_prompt_image(saved_grains):
        # Export all user prompts, not only the grain selected in the interface.
        image = cv2.cvtColor(first_image.copy(), cv2.COLOR_RGB2BGR)
        for object_id, mask in preview_masks.items():
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            color = tuple(reversed(grain_color(object_id)))
            cv2.drawContours(image, contours, -1, color, 2)
        scale = max(1.0, image.shape[1] / 800)
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, round(scale))
        entries = []
        occupied = []
        for grain in saved_grains:
            for index, ((x, y), label) in enumerate(zip(grain['points'], grain['labels']), 1):
                point = (int(round(x)), int(round(y)))
                color = (70, 220, 0) if label else (40, 40, 255)
                marker = cv2.MARKER_CROSS if label else cv2.MARKER_TILTED_CROSS
                entries.append((grain['id'], index, label, color))
                text = str(len(entries))
                radius = round(9 * scale)
                # Move only the number badge when crowded; the cross stays at the exact click.
                center = None
                for distance in (18, 30, 45, 65, 90):
                    for angle in (-45, 45, -135, 135, 0, 90, 180, 270):
                        theta = np.deg2rad(angle)
                        candidate = (int(point[0] + distance * scale * np.cos(theta)), int(point[1] + distance * scale * np.sin(theta)))
                        if radius <= candidate[0] < image.shape[1] - radius and radius <= candidate[1] < image.shape[0] - radius and all(np.hypot(candidate[0] - cx, candidate[1] - cy) > 2.5 * radius for cx, cy in occupied):
                            center = candidate
                            break
                    if center is not None:
                        break
                if center is None:
                    center = (int(np.clip(point[0], radius, image.shape[1] - radius - 1)), int(np.clip(point[1], radius, image.shape[0] - radius - 1)))
                occupied.append(center)
                cv2.line(image, point, center, color, thickness, cv2.LINE_AA)
                cv2.circle(image, center, radius, (25, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(image, center, radius, color, thickness, cv2.LINE_AA)
                (tw, th), _ = cv2.getTextSize(text, font, .4 * scale, thickness)
                cv2.putText(image, text, (center[0] - tw // 2, center[1] + th // 2), font, .4 * scale, (255, 255, 255), thickness, cv2.LINE_AA)
                cv2.drawMarker(image, point, (0, 0, 0), marker, round(10 * scale), thickness + 2)
                cv2.drawMarker(image, point, color, marker, round(10 * scale), thickness)
        sidebar_width = round(300 * scale)
        canvas_height = max(image.shape[0], round((120 + 32 * len(entries)) * scale))
        canvas = np.full((canvas_height, image.shape[1] + sidebar_width, 3), 255, dtype=np.uint8)
        canvas[:image.shape[0], :image.shape[1]] = image
        left = image.shape[1] + round(16 * scale)
        for row, text in enumerate(('Prompt points', f'Frame {start} | {DIRECTION}', 'Green + / Red x')):
            cv2.putText(canvas, text, (left, round((25 + 27 * row) * scale)), font, .6 * scale, (30, 30, 30), thickness, cv2.LINE_AA)
        for number, (grain_id, point_index, label, color) in enumerate(entries, 1):
            text = f'{number}: G{grain_id} P{point_index} | {"positive" if label else "negative"}'
            cv2.putText(canvas, text, (left, round((95 + 32 * number) * scale)), font, .5 * scale, (0, 120, 0) if label else (0, 0, 190), thickness, cv2.LINE_AA)
        path = RUN / 'initial_masks_prompts.png'
        if not cv2.imwrite(str(path), canvas):
            raise IOError(f'Could not save prompt image: {path}')
        return path


    def save_prompts(_=None):
        try:
            check_prompts(grains)
        except ValueError as error:
            status.value = str(error)
            return False
        if any(grain['id'] not in preview_masks or not preview_masks[grain['id']].any() for grain in grains):
            status.value = 'Each grain needs a nonempty preview mask.'
            return False
        if np.any(np.sum([preview_masks[grain['id']] for grain in grains], axis=0) > 1):
            status.value = 'Initial grain masks overlap. Refine them before saving.'
            return False
        RUN.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RUN / 'initial_masks.npz',
                            object_ids=np.asarray([grain['id'] for grain in grains]),
                            masks=np.stack([preview_masks[grain['id']].copy() for grain in grains]))
        saved = {'dataset': DATASET, 'source_frame': start,
                 'source_filename': FRAMES[0].name, 'image_shape': list(IMAGE_SHAPE),
                 'grains': grains}
        PROMPT_FILE.write_text(json.dumps(saved, indent=2) + '\n')
        prompt_image = save_prompt_image(grains)
        status.value = f'Saved: {PROMPT_FILE} and {prompt_image}'
        return True


    def change_mode(change):
        set_buttons()


    def change_grain(change):
        if not changing_dropdown and change['new'] is not None:
            mode.value = 'Refine grain'
        draw_selector()


    click_connection = selector_figure.canvas.mpl_connect('button_press_event', click_image)
    mode.observe(change_mode, names='value')
    grain_menu.observe(change_grain, names='value')
    undo_button.on_click(undo)
    clear_button.on_click(clear_points)
    remove_button.on_click(remove_grain)
    save_button.on_click(save_prompts)

    # Display the canvas separately so VS Code can render the controls independently.
    interface = widgets.VBox([
        widgets.HBox([mode, grain_menu]), point_type,
    ], layout=widgets.Layout(width='720px', max_width='100%'))
    selector_actions = widgets.VBox([
        widgets.HBox([undo_button, clear_button, remove_button, save_button]), status,
    ], layout=widgets.Layout(width='720px', max_width='100%'))

    draw_selector()
    display(interface)
    display(selector_figure.canvas)
    display(selector_actions)

    def close():
        selector_figure.canvas.mpl_disconnect(click_connection)
        for control in [mode, grain_menu, point_type, undo_button, clear_button, remove_button, save_button]:
            control.disabled = True
            control.close()
        interface.close()
        selector_actions.close()
        plt.close(selector_figure)

    return {'save': save_prompts, 'close': close, 'status': status,
            'figure': selector_figure, 'click': click_image,
            'mode': mode, 'point_type': point_type, 'grain_menu': grain_menu,
            'undo': undo, 'clear': clear_points, 'remove': remove_grain}



def close_selector(selector):
    selector['close']()
    selector.clear()

