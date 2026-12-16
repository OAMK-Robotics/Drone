"""Offline-only black-tape geometry audit for Tello downward-camera frames.

Run from the Drone repository root:
    python offline_path_geometry.py

No djitellopy import, network access, motor commands, or repository file changes.
This is a diagnostic baseline, NOT a flight controller.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

INPUT = Path('captures/final_dataset')
OUTPUT = Path('captures/offline_path_geometry')
EXPECTED_SHAPE = (240, 320)
MAX_CENTRE_DISTANCE = 60.0
LOCAL_RADIUS = 30.0
MIN_LOCAL_PIXELS = 10
MIN_LINEARITY = 3.0


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """OpenCV-only morphological skeleton; mask must be binary uint8."""
    work = mask.copy()
    result = np.zeros_like(mask)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(work):
        eroded = cv2.erode(work, element)
        opened = cv2.dilate(eroded, element)
        result = cv2.bitwise_or(result, cv2.subtract(work, opened))
        work = eroded
    return result


def analyze(frame: np.ndarray, *, expected_shape=EXPECTED_SHAPE) -> tuple[dict, np.ndarray]:
    """Return geometry candidates; default preserves the legacy dataset format."""
    if frame is None or frame.ndim != 3 or frame.shape[:2] != expected_shape:
        raise ValueError(f'Expected readable BGR camera image of shape {expected_shape}')

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
    )
    _, mask = cv2.threshold(
        blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    skeleton = skeletonize(mask)

    view = frame.copy()
    view[skeleton > 0] = (0, 255, 255)  # yellow: centreline candidates
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.drawMarker(view, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 15, 1)

    data = {
        'status': 'NO_PATH',
        'nearest_distance_px': None,
        'x_error_px': None,
        'y_error_px': None,
        'axis_angle_deg': None,
        'linearity_ratio': None,
        'skeleton_pixels': int(cv2.countNonZero(skeleton)),
    }

    ys, xs = np.where(skeleton > 0)
    if len(xs) == 0:
        return data, view

    points = np.column_stack((xs, ys)).astype(np.float64)
    distances = np.linalg.norm(points - [cx, cy], axis=1)
    nearest_index = int(np.argmin(distances))
    nearest = points[nearest_index]
    dist = float(distances[nearest_index])
    data['nearest_distance_px'] = round(dist, 2)
    if dist > MAX_CENTRE_DISTANCE:
        data['status'] = 'NO_PATH_NEAR_CENTRE'
        return data, view

    x, y = map(int, nearest)
    data['x_error_px'] = x - cx
    data['y_error_px'] = y - cy
    cv2.circle(view, (x, y), 5, (0, 0, 255), 2)

    local = points[np.linalg.norm(points - nearest, axis=1) <= LOCAL_RADIUS]
    if len(local) < MIN_LOCAL_PIXELS:
        data['status'] = 'INSUFFICIENT_LOCAL_PATH'
        return data, view

    covariance = np.cov(local.T)
    values, vectors = np.linalg.eigh(covariance)
    ratio = float(values[-1] / max(values[0], 1e-6))
    data['linearity_ratio'] = round(ratio, 2)
    if ratio < MIN_LINEARITY:
        data['status'] = 'AMBIGUOUS_JUNCTION_OR_CURVE'
        return data, view

    direction = vectors[:, -1]
    # Fix PCA's arbitrary sign only for consistent DISPLAY; this is NOT travel direction.
    if direction[1] > 0 or (abs(direction[1]) < 1e-9 and direction[0] < 0):
        direction = -direction
    angle = math.degrees(math.atan2(float(direction[0]), float(-direction[1])))
    data['status'] = 'AXIS_CANDIDATE'
    data['axis_angle_deg'] = round(angle, 2)
    p1 = nearest - direction * 35
    p2 = nearest + direction * 35
    cv2.line(view, tuple(p1.astype(int)), tuple(p2.astype(int)), (255, 255, 0), 2)
    return data, view


def analyze_direction(frame: np.ndarray, direction: str, *, expected_shape=(320, 240),
                      angle_tolerance=30.0, drift_deadband=7.0) -> tuple[dict, np.ndarray]:
    """Measure cross-axis drift on the FIXED mission axis, not travel direction.

    RIGHT and LEFT deliberately use the same horizontal axis. FORWARD and
    BACKWARD deliberately use the same vertical axis. Disconnected segments
    can supply one correction when their cross-axis estimates agree.
    No marker coordinate or outgoing-branch selection is used.
    """
    if direction not in ('RIGHT', 'LEFT', 'FORWARD', 'BACKWARD'):
        raise ValueError('Unknown body direction')
    if frame is None or frame.ndim != 3 or frame.shape[:2] != expected_shape:
        raise ValueError(f'Expected readable BGR camera image of shape {expected_shape}')
    if not 0 <= angle_tolerance < 90:
        raise ValueError('Invalid angle tolerance')
    horizontal = direction in ('RIGHT', 'LEFT')
    axis = 0 if horizontal else 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(gray)
    exclusion = np.zeros_like(gray)
    for corner in corners:
        cv2.fillConvexPoly(exclusion, np.rint(corner.reshape(-1, 2)).astype(np.int32), 255)
    # Experimental 5 px margin (previous image tests showed 2..10 px equivalent).
    exclusion = cv2.dilate(exclusion, np.ones((11, 11), np.uint8))
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[exclusion != 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skeleton = skeletonize(mask)
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    view = frame.copy()
    view[skeleton > 0] = (0, 255, 255)
    contours, _ = cv2.findContours(exclusion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, (255, 0, 0), 1)
    h, w = gray.shape
    centre = np.array([w // 2, h // 2], dtype=float)
    cv2.drawMarker(view, tuple(centre.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 15, 1)
    data = dict(status='NO_DIRECTIONAL_PATH', nearest_distance_px=None,
                x_error_px=None, y_error_px=None, axis_angle_deg=None,
                linearity_ratio=None, skeleton_pixels=int(cv2.countNonZero(skeleton)),
                masked_markers=[] if ids is None else list(map(int, ids.flatten())),
                candidate_components=0, direction=direction, cross_track_px=None,
                component_cross_track_px=[])
    candidates = []
    ys, xs = np.where(skeleton > 0)
    if not len(xs):
        data['status'] = 'NO_PATH'
        return data, view
    all_points = np.column_stack((xs, ys)).astype(float)
    nearest = float(np.min(np.linalg.norm(all_points - centre, axis=1)))
    data['nearest_distance_px'] = round(nearest, 2)
    if nearest > MAX_CENTRE_DISTANCE:
        data['status'] = 'NO_PATH_NEAR_CENTRE'
        return data, view
    # New experimental support requirements derived from LOCAL_RADIUS:
    # at least 60 px component span and 30 px local span in the desired axis.
    # These are not established physical tape/marker discrimination thresholds.
    for label in range(1, count):
        pts = all_points[labels[ys, xs] == label]
        if len(pts) < MIN_LOCAL_PIXELS or np.ptp(pts[:, axis]) < 2 * LOCAL_RADIUS:
            continue
        distances = np.linalg.norm(pts - centre, axis=1)
        for idx in np.argsort(distances):
            if distances[idx] > MAX_CENTRE_DISTANCE:
                break
            point = pts[idx]
            local = pts[np.linalg.norm(pts - point, axis=1) <= LOCAL_RADIUS]
            if len(local) < MIN_LOCAL_PIXELS or np.ptp(local[:, axis]) < LOCAL_RADIUS:
                continue
            values, vectors = np.linalg.eigh(np.cov(local.T))
            ratio = float(values[-1] / max(values[0], 1e-6))
            v = vectors[:, -1]
            if ratio < MIN_LINEARITY or abs(v[axis]) < math.cos(math.radians(angle_tolerance)):
                continue
            if v[1] > 0 or (abs(v[1]) < 1e-9 and v[0] < 0):
                v = -v
            angle = math.degrees(math.atan2(float(v[0]), float(-v[1])))
            candidates.append((float(distances[idx]), point, v, ratio, angle, label))
            break
    data['candidate_components'] = len(candidates)
    if not candidates:
        return data, view
    # Fit the cross-axis position at the camera centre's along-axis coordinate.
    # This is local line geometry, not an instruction to turn or select a branch.
    cross_axis = 1 - axis
    estimates = []
    for distance, point, v, ratio, angle, label in candidates:
        cross = ((point[cross_axis] - centre[cross_axis])
                 - (point[axis] - centre[axis]) * v[cross_axis] / v[axis])
        estimates.append(float(cross))
    data['component_cross_track_px'] = [round(e, 2) for e in estimates]
    # Reuse the controller's existing deadband, not a new outgoing-side gate.
    # Agreeing fragments supply the same drift signal; conflicting ones do not.
    if max(estimates) - min(estimates) > drift_deadband:
        data['status'] = 'AMBIGUOUS_DIRECTIONAL_COMPONENTS'
        return data, view
    distance, point, v, ratio, angle, label = min(candidates, key=lambda c: c[0])
    x, y = map(int, point)
    data.update(status='AXIS_CANDIDATE', nearest_distance_px=round(distance, 2),
                x_error_px=x-int(centre[0]), y_error_px=y-int(centre[1]),
                axis_angle_deg=round(angle, 2), linearity_ratio=round(ratio, 2),
                cross_track_px=round(float(np.median(estimates)), 2))
    for _, pt, vec, _, _, lab in candidates:
        view[(skeleton > 0) & (labels == lab)] = (0, 255, 0)
        cv2.circle(view, tuple(pt.astype(int)), 5, (0, 0, 255), 2)
        cv2.line(view, tuple((pt-vec*35).astype(int)), tuple((pt+vec*35).astype(int)), (255,255,0), 2)
    return data, view


def main() -> None:
    files = sorted(INPUT.glob('*.jpg'))
    if not files:
        raise SystemExit(f'No JPEG images found in {INPUT.resolve()}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = Counter()
    thumbnails = []
    for path in files:
        frame = cv2.imread(str(path))
        try:
            data, overlay = analyze(frame)
        except ValueError as exc:
            rows.append({'file': path.name, 'status': f'INVALID: {exc}'})
            counts['INVALID'] += 1
            continue
        rows.append({'file': path.name, **data})
        counts[data['status']] += 1
        label = f"{path.stem}  {data['status']}"
        tile = np.full((263, 320, 3), 245, dtype=np.uint8)
        tile[23:, :] = overlay
        cv2.putText(tile, label[:43], (3, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 0, 0), 1)
        thumbnails.append(tile)

    fields = ['file', 'status', 'nearest_distance_px', 'x_error_px',
              'y_error_px', 'axis_angle_deg', 'linearity_ratio', 'skeleton_pixels']
    with (OUTPUT / 'geometry_results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    if thumbnails:
        cols = 5
        nrows = (len(thumbnails) + cols - 1) // cols
        sheet = np.full((nrows * 263, cols * 320, 3), 235, dtype=np.uint8)
        for idx, tile in enumerate(thumbnails):
            row, col = divmod(idx, cols)
            sheet[row*263:(row+1)*263, col*320:(col+1)*320] = tile
        cv2.imwrite(str(OUTPUT / 'geometry_review.jpg'), sheet)

    print('Processed:', len(rows))
    for status, count in sorted(counts.items()):
        print(f'{status}: {count}')
    print('CSV:', OUTPUT / 'geometry_results.csv')
    print('Contact sheet:', OUTPUT / 'geometry_review.jpg')
    print('IMPORTANT: AXIS_CANDIDATE is not an identified travel direction or branch.')


if __name__ == '__main__':
    main()
