"""Experimental right-side hybrid navigation, replacing the old hover test.

Offline: python -B tello_m23_continuous_hold_5s.py --route-self-test
Audit:   python -B tello_m23_continuous_hold_5s.py --safety-audit
Flight:  python -B tello_m23_continuous_hold_5s.py --hybrid --branch-marker 25 --pad 3

35/45 cm describe the physical route, not measured odometry. Use a clear
floor-level course; this controller cannot detect table edges or obstacles.
"""

import argparse
import math
import time
from datetime import datetime

HOST = '192.168.1.63'
HOME = 23
CENTER_X, CENTER_Y = 120, 160
HEIGHT_CM = 30
HEIGHT_TOLERANCE = 3       # Control tolerance, not a mission abort.
DEADBAND_PX = 7
RC_PERIOD = 0.14
ARRIVAL_FRAMES = 3

# SAFETY: all application-level safety limits are listed here.
MIN_BATTERY = 35           # Abort below 35%, including during flight.
MAX_STATE_AGE = 0.6       # Abort stale or unavailable telemetry.
OPERATION_TIMEOUT = 25.0  # Descent / each leg / turn including verification.
LOW_HEIGHT_CM = 20        # Pause horizontal RC; recover height, do not abort.
ROTATION_TOLERANCE = 10    # Confirm commanded turn before return movement.
LINE_ANGLE_TOLERANCE = 30  # Reject a line that is not along the planned axis.
MIN_TAPE_WIDTH_PX = 10     # Real tape 11.0-14.8 px, false picks 1.9-8.5 px (25 saved frames).


def flight_orient(rgb):
    """Preserve legacy crop/rotation; add the verified 90-degree CCW rotation."""
    import cv2
    from motor_response_v11_m23_right_error_probe import orient
    return cv2.rotate(orient(rgb), cv2.ROTATE_90_COUNTERCLOCKWISE)


def flight_analyze(image):
    """Reuse the PCA geometry detector with the portrait flight image format."""
    from offline_path_geometry_work import analyze
    return analyze(image, expected_shape=(320, 240))


def usable_image(image):
    """Check 240x320 oriented camera format and reject blank frames."""
    return (image is not None and image.shape == (320, 240, 3)
            and image.std() > 10 and image.max() > 15)


def route_plan(branch, pad):
    """Define the right-side mission; distances are nominal waypoint spacing."""
    if branch not in (24, 25) or pad not in (1, 3):
        raise ValueError('Specify branch 24/25 and pad 1/3')
    return [('RIGHT', 35, branch), ('FORWARD', 45, pad),
            ('ROTATE', 180, None), ('FORWARD', 45, branch),
            ('ROTATE', 180, None), ('LEFT', 35, HOME)]


def altitude_rc(height):
    """Control altitude toward 30 cm; 15 cm is valid and requests ascent."""
    # SAFETY: zero/negative or invalid ToF cannot guide an airborne drone.
    if type(height) is not int or height <= 0:
        raise RuntimeError(f'INVALID_OR_ZERO_TOF {height}')
    if height > 45:
        return -20
    if height > HEIGHT_CM + HEIGHT_TOLERANCE:
        return -10
    if height < HEIGHT_CM - HEIGHT_TOLERANCE:
        return 10
    return 0


def correction_rc(error):
    """Large cross-track error gives stronger RC; no 30-pixel abort."""
    if not math.isfinite(error):
        raise RuntimeError('INVALID_VISUAL_ERROR')
    magnitude = abs(error)
    power = 0 if magnitude <= 7 else 12 if magnitude <= 15 else 16 if magnitude <= 25 else 20
    return power if error >= 0 else -power


def marker_centered(point, direction):
    """Arrival criterion, not a prerequisite for starting the mission."""
    return (point is not None and abs(point[1] - CENTER_Y if direction == 'FORWARD' else point[0] - CENTER_X) <= DEADBAND_PX
            )


def marker_errors(point, direction):
    """Portrait image: +X is right, -Y is forward; hand-carried verified."""
    lr_error = point[0] - CENTER_X
    fb_error = CENTER_Y - point[1]
    if direction == 'FORWARD':
        return lr_error, fb_error
    return fb_error, lr_error if direction == 'RIGHT' else -lr_error


def line_error(geometry, direction):
    """Reuse existing PCA line geometry; reject unusable or wrong-axis lines."""
    if geometry.get('status') != 'AXIS_CANDIDATE':
        return None
    try:
        angle = math.radians(float(geometry['axis_angle_deg']))
        error = (float(geometry['x_error_px']) if direction == 'FORWARD'
                 else -float(geometry['y_error_px']))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (angle, error)):
        return None
    width = geometry.get('tape_width_px')
    if width is not None and width < MIN_TAPE_WIDTH_PX:
        return None
    alignment = abs(math.cos(angle) if direction == 'FORWARD' else math.sin(angle))
    # SAFETY: do not follow a perpendicular/ambiguous path as the current leg.
    return error if alignment >= math.cos(math.radians(LINE_ANGLE_TOLERANCE)) else None


def travel_rc(direction, cross, along=None):
    """Travel along one axis; correct drift along the perpendicular axis."""
    correction = correction_rc(cross)
    speed = 12 if correction == 0 else 8
    if along is not None:
        # A visible destination permits slowing and correcting overshoot.
        if abs(along) <= DEADBAND_PX:
            speed = 0
        elif abs(along) <= 18:
            speed = min(speed, 8)
        if along < -DEADBAND_PX:
            speed = -speed
    if direction == 'FORWARD':
        return correction, speed
    return (speed if direction == 'RIGHT' else -speed), correction


def choose_guidance(markers, geometry, direction, target, origin):
    """Black line only; markers identify landmarks and never guide."""
    cross = line_error(geometry, direction)
    if cross is not None:
        return (*travel_rc(direction, cross), 'BLACK_LINE')
    # SAFETY: no blind movement or automatic searching if both references fail.
    raise RuntimeError('NO_USABLE_MARKER_OR_BLACK_LINE')


def validate_state(state, now=None):
    """SAFETY: validate state timestamp, battery and airborne ToF."""
    stamp = state.get('received_at')
    if not isinstance(stamp, datetime):
        raise RuntimeError('TELEMETRY_TIMESTAMP_MISSING')
    now = now if now is not None else datetime.now(stamp.tzinfo)
    if not 0 <= (now - stamp).total_seconds() <= MAX_STATE_AGE:
        raise RuntimeError('STALE_TELEMETRY')
    battery = state.get('bat')
    if type(battery) is not int or battery < MIN_BATTERY:
        raise RuntimeError(f'LOW_OR_INVALID_BATTERY {battery}')
    altitude_rc(state.get('tof'))
    return state


def angle_error(actual, expected):
    """Signed heading difference, including wraparound at +/-180 degrees."""
    return (actual - expected + 180) % 360 - 180


class HybridFlight:
    """Read vision, issue short feedback pulses, and execute the mission."""

    def __init__(self, drone, reader, detector, orient, analyze):
        self.drone = drone
        self.reader = reader
        self.detector = detector
        self.orient = orient
        self.analyze = analyze
        self.previous_frame = None

    def neutral(self):
        """SAFETY: cancel commanded motion (not a physical position lock)."""
        self.drone.send_rc_control(0, 0, 0, 0)

    def state(self):
        """Read the latest validated telemetry without a network query."""
        return validate_state(dict(self.drone.get_current_state()))

    def check_deadline(self, deadline, operation):
        """SAFETY: one operation budget, no independent 0.4/1.2s timeouts."""
        if time.monotonic() >= deadline:
            raise RuntimeError(f'OPERATION_TIMEOUT {operation}')

    def observe(self, deadline):
        """Wait at neutral for a distinct decoded frame and detect all markers."""
        while True:
            self.check_deadline(deadline, 'WAIT_FOR_VISION')
            self.state()
            raw = self.reader.frame
            if raw is not None and raw is not self.previous_frame:
                self.previous_frame = raw
                image = self.orient(raw)
                if not usable_image(image):
                    raise RuntimeError('UNUSABLE_CAMERA_IMAGE')
                corners, ids, _ = self.detector.detectMarkers(image)
                markers = {}
                if ids is not None:
                    for corner, ident in zip(corners, ids.flatten()):
                        ident = int(ident)
                        if ident in (23, 24, 25):
                            # SAFETY: duplicated waypoint IDs are ambiguous.
                            if ident in markers:
                                raise RuntimeError(f'DUPLICATE_MARKER {ident}')
                            markers[ident] = tuple(map(float, corner.reshape(-1, 2).mean(axis=0)))
                self.check_deadline(deadline, 'VISION_PROCESSING')
                return image, markers, self.state()
            time.sleep(0.025)

    def pulse(self, lr, fb, deadline, *, descending=False, level=False):
        """Apply one 0.14s RC pulse, then neutralize before reading vision."""
        self.check_deadline(deadline, 'BEFORE_RC')
        height = self.state()['tof']
        ud = 0 if level else altitude_rc(height)
        # SAFETY: recover low height, without driving horizontally near floor.
        # Above 45cm pause route travel, but allow descent marker correction.
        if height < LOW_HEIGHT_CM or (height > (95 if level else 45) and not descending):
            lr = fb = 0
        try:
            self.drone.send_rc_control(int(lr), int(fb), ud, 0)
            time.sleep(min(RC_PERIOD, max(0, deadline - time.monotonic())))
        finally:
            self.neutral()

    def descend(self, reference=HOME):
        """Descend to the 30cm working band; no initial centering or timed hold."""
        deadline = time.monotonic() + OPERATION_TIMEOUT
        while True:
            image, markers, state = self.observe(deadline)
            point = markers.get(reference)
            print("HOME POSITION:", point, "TOF:", state["tof"], flush=True)
            if point is not None:
                lr = correction_rc(point[0] - CENTER_X)
                fb = correction_rc(CENTER_Y - point[1])
            else:
                geometry, _ = self.analyze(image)
                cross = line_error(geometry, 'RIGHT')
                if cross is None:
                    raise RuntimeError('NO_HOME_MARKER_OR_USABLE_LINE')
                lr, fb = 0, correction_rc(cross)
            height = state['tof']
            if altitude_rc(height) == 0:
                print('DESCENT_COMPLETE', height, flush=True)
                return
            print('DESCEND', height, 'RC', (lr, fb, altitude_rc(height)), flush=True)
            self.pulse(lr, fb, deadline, descending=True)

    def follow(self, direction, nominal_cm, target, origin):
        """Follow a leg until its expected marker or Mission Pad is confirmed."""
        deadline = time.monotonic() + OPERATION_TIMEOUT
        count, last_stamp = 0, None
        is_pad = target in (1, 3)
        print('LEG_START', direction, nominal_cm, 'cm nominal', 'TARGET', target, flush=True)
        while True:
            image, markers, state = self.observe(deadline)
            if is_pad:
                # Detection by expected ID only; no x/y centre distance or z gate.
                mid = state.get('mid')
                if type(mid) is int and mid > 0 and mid != target:
                    raise RuntimeError(f'WRONG_MISSION_PAD {mid}')
                arrived = mid == target
                stamp = state['received_at']
            else:
                arrived = marker_centered(markers.get(target), direction)
                stamp = None  # observe() already guarantees a distinct frame.
            if arrived:
                self.neutral()
                if not is_pad or stamp != last_stamp:
                    count += 1
                    last_stamp = stamp
                if count >= ARRIVAL_FRAMES:
                    print('PAD_CONFIRMED' if is_pad else 'MARKER_CONFIRMED', target, flush=True)
                    return
                continue  # No motion during confirmation; uses leg budget.
            count, last_stamp = 0, None
            geometry = self.analyze(image)[0]
            lr, fb, source = choose_guidance(markers, geometry, direction, target, origin)
            print('GUIDE', direction, source, 'RC', (lr, fb), 'TOF', state['tof'], 'T', round(time.monotonic(), 3), 'LINE', geometry.get('y_error_px'), geometry.get('x_error_px'), geometry.get('tape_width_px'), 'V', state.get('vgx'), state.get('vgy'), state.get('vgz'), 'YAW', state.get('yaw'), flush=True)
            self.pulse(lr, fb, deadline)

    def rotate_180(self):
        """Turn using SDK ACK; confirm heading in fresh telemetry before moving."""
        self.neutral()
        deadline = time.monotonic() + OPERATION_TIMEOUT
        before = self.state().get('yaw')
        if type(before) is not int:
            raise RuntimeError('YAW_UNAVAILABLE')
        target = (before + 180) % 360
        self.drone.rotate_clockwise(180)
        # No 1.2s turn timeout or 15-degree in-leg heading abort.
        # SAFETY: confirm actual turn under the shared 25s operation budget.
        finished = datetime.now()
        while True:
            self.check_deadline(deadline, 'ROTATION_VERIFY')
            state = self.state()
            yaw = state.get('yaw')
            stamp = state['received_at']
            after = finished if stamp.tzinfo is None else finished.astimezone(stamp.tzinfo)
            if stamp >= after and type(yaw) is int and abs(angle_error(yaw, target)) <= ROTATION_TOLERANCE:
                print('ROTATION_CONFIRMED', yaw, flush=True)
                return
            time.sleep(0.05)

    def start_descent(self, approach_marker=None):
        # Proven Nov 26-27 SDK descent: two ACKed 20 cm moves, never a third.
        deadline = time.monotonic() + OPERATION_TIMEOUT
        count = misses = 0
        while count < ARRIVAL_FRAMES:
            image, markers, _ = self.observe(deadline)
            print('HOME_WAIT', markers.get(HOME), 'T', round(time.monotonic(), 3), flush=True)
            if HOME not in markers and misses < 10:
                import cv2
                misses += 1
                cv2.imwrite('home_miss_%d.png' % time.monotonic_ns(), image)
            count = count + 1 if HOME in markers else 0
            self.neutral()
        print('START_LANDMARK_CONFIRMED', HOME, flush=True)
        if approach_marker is not None:
            self.neutral()
            self.check_deadline(deadline, 'BEFORE_RIGHT20')
            self.drone.move_right(20)
            count = 0
            while count < ARRIVAL_FRAMES:
                _, markers, _ = self.observe(deadline)
                print('AFTER_RIGHT20', markers.get(approach_marker), flush=True)
                count = count + 1 if approach_marker in markers else 0
                self.neutral()
        if approach_marker is not None: return
        t0 = self.state()['tof']
        print('TAKEOFF_TOF', t0, flush=True)
        if not 70 <= t0 <= 95:
            print('SDK_COARSE_DESCENT_SKIPPED', t0, flush=True)
            return
        for step in (1, 2):
            self.neutral()
            now = self.state()['tof']
            if step == 2 and not (56 <= now <= 72 and 8 <= t0 - now <= 28):
                print('SDK_DOWN2_SKIPPED', now, flush=True)
                return
            self.check_deadline(deadline, 'BEFORE_SDK_DESCENT')
            self.drone.move_down(20)
            time.sleep(0.35)
            print('AFTER_DOWN%d_TOF' % step, self.state()['tof'], flush=True)
            if step == 2:
                for _ in range(8):
                    time.sleep(0.15)
                    s = self.state()
                    print('AFTER_DOWN2_BURST TOF', s['tof'], 'H', s.get('h'), 'BARO', s.get('baro'), 'VGZ', s.get('vgz'), 'PITCH', s.get('pitch'), 'ROLL', s.get('roll'), flush=True)

    def run(self, branch, pad, first_leg_only=False):
        self.neutral()
        self.start_descent(branch)
        deadline = time.monotonic() + OPERATION_TIMEOUT
        count = 0
        while count < ARRIVAL_FRAMES:
            _, markers, state = self.observe(deadline)
            point = markers.get(branch)
            if point is None: raise RuntimeError('TARGET_MARKER_LOST')
            lr, fb = marker_errors(point, 'FORWARD')
            lr, fb = correction_rc(lr), correction_rc(fb)
            print('CENTER', point, 'RC', (lr, fb), 'TOF', state['tof'], flush=True)
            if lr == 0 and fb == 0:
                self.neutral()
                count += 1
            else:
                count = 0
                self.pulse(lr, fb, deadline, level=True)
        print('MARKER_CENTERED', branch, flush=True)
        self.neutral()


def safety_audit():
    """Print every application-level safety gate; no network or flight."""
    print(f'Battery >= {MIN_BATTERY}% | telemetry age <= {MAX_STATE_AGE}s')
    print(f'ToF must be positive integer | horizontal RC paused below {LOW_HEIGHT_CM}cm')
    print('Route horizontal RC paused above 45cm; descent may correct drift')
    print(f'{OPERATION_TIMEOUT}s per descent, leg or turn; no 27s global timer')
    print('Expected raw preflight camera shape required within shared 25s budget')
    print('Distinct usable camera frame required; wait at neutral, no 0.4s abort')
    print('Invalid shape or blank image => abort during flight (240x320 BGR, std >10, max >15)')
    print('No usable target/departure marker or valid black line => abort')
    print(f'Line direction tolerance {LINE_ANGLE_TOLERANCE}deg; detector has its own quality criteria')
    print('Duplicate waypoint ID, wrong destination pad, invalid yaw before turn => abort')
    print(f'Turn verification +/-{ROTATION_TOLERANCE}deg within shared operation budget')
    print(f'Marker arrival +/-{DEADBAND_PX}px for {ARRIVAL_FRAMES} distinct frames; pad ID for {ARRIVAL_FRAMES} distinct state packets')
    print('No pad centre/z restriction; no 1.2s pad timeout; no RC response timer')
    print('No initial position/height gate, five-second hold, 30px abort, or 15deg heading abort')
    print('Explicit flight confirmation; neutral and landing attempts on exit')
    print('SDK command timeouts/retries still apply; no obstacle or edge detection')


def self_test():
    """Offline calculations and safety checks; does not import the drone SDK."""
    from datetime import timedelta
    assert altitude_rc(86) == -20 and altitude_rc(40) == -10
    assert altitude_rc(30) == 0 and altitude_rc(15) == 10
    assert correction_rc(54) == 20 and correction_rc(-54) == -20
    assert travel_rc('RIGHT', -28) == (8, -20)
    assert travel_rc('RIGHT', 28) == (8, 20)
    assert travel_rc('FORWARD', -28) == (-20, 8)
    assert travel_rc('FORWARD', 28) == (20, 8)
    assert travel_rc('LEFT', 0) == (-12, 0)
    assert travel_rc('RIGHT', 0, -20) == (-12, 0)
    g = {'status': 'AXIS_CANDIDATE', 'axis_angle_deg': 0, 'x_error_px': 40, 'y_error_px': 0}
    assert choose_guidance({}, g, 'FORWARD', 3, 25) == (20, 8, 'BLACK_LINE')
    assert line_error(g, 'RIGHT') is None
    assert line_error(dict(g, tape_width_px=1.9), 'FORWARD') is None
    assert line_error(dict(g, tape_width_px=12.0), 'FORWARD') == 40
    assert line_error(dict(g, x_error_px=-40), 'FORWARD') == -40
    h = dict(g, axis_angle_deg=90, x_error_px=0, y_error_px=40)
    assert choose_guidance({}, h, 'RIGHT', 25, 23) == (8, -20, 'BLACK_LINE')
    assert line_error(dict(h, y_error_px=-40), 'LEFT') == 40
    assert line_error(h, 'FORWARD') is None
    assert marker_centered((120, 200), 'RIGHT') and not marker_centered((140, 160), 'RIGHT') and marker_centered((60, 160), 'FORWARD') and not marker_centered((120, 190), 'FORWARD')
    # Regression: working altitude must NOT bypass actual waypoint arrival.
    class MockFlight(HybridFlight):
        def __init__(self, observations):
            self.observations = iter(observations)
            self.pulses = []
            self.neutrals = 0
        def observe(self, deadline):
            return next(self.observations)
        def pulse(self, lr, fb, deadline, **kwargs):
            self.pulses.append((lr, fb))
        def neutral(self):
            self.neutrals += 1
    at_height = {'tof': 30}
    probe = MockFlight([(None, {25: (150, 160)}, at_height)] +
                       [(None, {25: (120, 160)}, at_height)] * ARRIVAL_FRAMES)
    probe.analyze = lambda image: ({'status': 'AXIS_CANDIDATE', 'axis_angle_deg': 90, 'x_error_px': 0, 'y_error_px': 0}, None); probe.follow('RIGHT', 35, 25, 23)
    assert probe.pulses == [(12, 0)] and probe.neutrals == ARRIVAL_FRAMES
    probe = MockFlight([(None, {}, dict(at_height, mid=3, received_at=i))
                        for i in (1, 1, 2, 3)])
    probe.follow('FORWARD', 45, 3, 25)
    assert probe.neutrals == 4 and not probe.pulses
    probe = MockFlight([(None, {}, at_height)])
    probe.analyze = lambda image: ({}, None)
    try:
        probe.follow('RIGHT', 35, 25, 23)
    except RuntimeError as exc:
        assert str(exc) == 'NO_USABLE_MARKER_OR_BLACK_LINE'
    else:
        raise AssertionError('Working altitude bypassed reference-loss gate')
    assert not probe.pulses
    assert angle_error(-175, 175) == 10
    assert route_plan(25, 3)[-1] == ('LEFT', 35, 23)
    now = datetime.now()
    valid = {'received_at': now, 'bat': 35, 'tof': 15}
    assert validate_state(valid, now) == valid
    for bad in (dict(valid, bat=34), dict(valid, tof=0),
                dict(valid, received_at=now-timedelta(seconds=1))):
        try:
            validate_state(bad, now)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Invalid state accepted')
    try:
        choose_guidance({}, {}, 'RIGHT', 25, 23)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Blind navigation accepted')
    print('PASS: hybrid guidance, 30cm height, all four drift signs, route and safety checks; NO NETWORK, NO FLIGHT')


def run_flight(branch, pad, first_leg_only=False):
    """Connect, take off, execute mission, and attempt landing in all exits."""
    import cv2
    from djitellopy import Tello


    original_parse_state = Tello.parse_state
    def parse_state_with_timestamp(data):
        received_at = datetime.now()
        state = original_parse_state(data)
        if state:
            state['received_at'] = received_at
        return state
    Tello.parse_state = staticmethod(parse_state_with_timestamp)
    drone = Tello(host=HOST)

    connected = streaming = takeoff_attempted = False
    try:
        drone.connect()
        connected = True
        battery = drone.get_battery()
        print('BATTERY', battery, flush=True)
        if type(battery) is not int or battery < MIN_BATTERY:
            raise RuntimeError('LOW_OR_INVALID_BATTERY')
        drone.enable_mission_pads()
        drone.set_mission_pad_detection_direction(0)
        drone.set_video_direction(Tello.CAMERA_DOWNWARD)
        drone.streamon()
        streaming = True
        reader = drone.get_frame_read()
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        controller = HybridFlight(drone, reader, detector, flight_orient, flight_analyze)
        # SAFETY: verify video before takeoff; no requirement to see/center HOME.
        deadline = time.monotonic() + OPERATION_TIMEOUT
        while True:
            controller.check_deadline(deadline, 'PREFLIGHT_CAMERA')
            raw = reader.frame
            if getattr(raw, "shape", None) == (720, 320, 3):
                controller.previous_frame = raw
                break
            time.sleep(0.1)
        print('Verify right branch/pad, drone nose north, clear floor course and observer.')
        if input('Type SAFE-AREA-VERIFIED to fly: ').strip() != 'SAFE-AREA-VERIFIED':
            print('CANCELLED')
            return
        # No initial altitude or marker-centering gate. Firmware sets takeoff height.
        takeoff_attempted = True
        drone.takeoff()
        controller.run(branch, pad, first_leg_only)
    except KeyboardInterrupt:
        print('OPERATOR_STOP', flush=True)
    except Exception as exc:
        print('MISSION_ABORT', repr(exc), flush=True)
        raise
    finally:
        # SAFETY: independent attempts so a failed neutral does not skip landing.
        if takeoff_attempted:
            try:
                drone.send_rc_control(0, 0, 0, 0)
            except Exception as exc:
                print('NEUTRAL_FAILED', repr(exc), flush=True)
            try:
                drone.land()
                print('LAND_ACK: verify actual touchdown', flush=True)
            except Exception as exc:
                print('LAND_UNCONFIRMED', repr(exc), flush=True)
        if streaming:
            try:
                drone.streamoff()
            except Exception as exc:
                print('STREAM_STOP_FAILED', repr(exc), flush=True)
        if connected:
            try:
                drone.end()
            except Exception as exc:
                print('DISCONNECT_FAILED', repr(exc), flush=True)


def main():
    """Require explicit offline audit/test or live hybrid mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--hybrid', action='store_true')
    mode.add_argument('--route-self-test', '--self-test', dest='self_test', action='store_true')
    mode.add_argument('--safety-audit', action='store_true')
    parser.add_argument('--branch-marker', type=int, choices=(24, 25))
    parser.add_argument('--pad', type=int, choices=(1, 3))
    parser.add_argument('--first-leg-only', action='store_true')
    args = parser.parse_args()
    if args.hybrid:
        if args.branch_marker is None or args.pad is None:
            parser.error('--hybrid requires --branch-marker and --pad')
        run_flight(args.branch_marker, args.pad, args.first_leg_only)
    elif args.self_test:
        self_test()
    else:
        safety_audit()


if __name__ == '__main__':
    main()
