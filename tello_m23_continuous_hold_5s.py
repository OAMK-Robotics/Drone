"""Experimental right-side black-line navigation with landmark-ID mission states.

Offline: python -B tello_m23_continuous_hold_5s.py --route-self-test
Audit:   python -B tello_m23_continuous_hold_5s.py --safety-audit
Flight:  python -B tello_m23_continuous_hold_5s.py --hybrid --branch-marker 25 --pad 3
First leg: same flight command with --first-leg-only (land after marker 25).

40/45 cm describe the physical route, not measured odometry. Use a clear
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


def flight_orient(rgb):
    """Preserve legacy crop/rotation; add the verified 90-degree CCW rotation."""
    import cv2
    from motor_response_v11_m23_right_error_probe import orient
    return cv2.rotate(orient(rgb), cv2.ROTATE_90_COUNTERCLOCKWISE)


def flight_analyze(image, direction='RIGHT'):
    """Use the locally validated directional detector (portrait camera)."""
    from offline_path_geometry import analyze_direction
    return analyze_direction(image, direction, expected_shape=(320, 240),
                             angle_tolerance=LINE_ANGLE_TOLERANCE, drift_deadband=DEADBAND_PX)

def usable_image(image):
    """Check 240x320 oriented camera format and reject blank frames."""
    return (image is not None and image.shape == (320, 240, 3)
            and image.std() > 10 and image.max() > 15)


def route_plan(branch, pad):
    """Define the right-side mission; distances are nominal waypoint spacing."""
    if branch != 25 or pad not in (1, 3):
        raise ValueError('Right-side route requires branch 25 and pad 1/3; left route not implemented')
    return [('RIGHT', 40, branch), ('FORWARD', 45, pad),
            ('ROTATE', 180, None), ('FORWARD', 45, branch),
            ('ROTATE', 180, None), ('LEFT', 40, HOME)]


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




def line_error(geometry, direction):
    """Black tape supplies ONE drift axis; the mission supplies travel direction."""
    if geometry.get('status') != 'AXIS_CANDIDATE':
        return None
    if direction not in ('RIGHT', 'LEFT', 'FORWARD'):
        raise ValueError('Unsupported mission direction')
    try:
        cross = float(geometry['cross_track_px'])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(cross):
        return None
    # Camera +X = body right, camera +Y = body backward.
    return cross if direction == 'FORWARD' else -cross


def travel_rc(direction, geometry):
    """Fixed-axis movement. Never steer along the detected line tangent."""
    cross = line_error(geometry, direction)
    if cross is None:
        return (0, 0)
    correction = correction_rc(cross)
    speed = 12 if correction == 0 else 8 if abs(correction) == 12 else 0
    if direction == 'FORWARD':
        return correction, speed
    return (speed if direction == 'RIGHT' else -speed), correction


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

    def pulse(self, lr, fb, deadline, *, hold_altitude=False):
        """One short RC pulse; altitude and horizontal corrections are separate."""
        self.check_deadline(deadline, 'BEFORE_RC')
        height = self.state()['tof']
        ud = altitude_rc(height)
        if hold_altitude and height >= HEIGHT_CM - HEIGHT_TOLERANCE:
            ud = 0
        elif ud != 0 or height < LOW_HEIGHT_CM:
            lr = fb = 0
        try:
            self.drone.send_rc_control(int(lr), int(fb), ud, 0)
            time.sleep(min(RC_PERIOD, max(0, deadline - time.monotonic())))
        finally:
            self.neutral()
        return lr, fb, ud

    def coarse_descent(self, deadline):
        """Reuse the two ACKed 20 cm moves from the November 26–27 flights.

        The old ToF gates are eligibility conditions for the SDK moves, not
        additional mission-abort conditions. Below that envelope, retain
        the existing ToF/RC fine-height controller. Never send a third down 20.
        """
        self.check_deadline(deadline, 'SDK_DESCENT_START')
        t0 = self.state()['tof']
        print('TAKEOFF_TOF', t0, flush=True)
        if not 70 <= t0 <= 95:
            print('SDK_COARSE_DESCENT_SKIPPED', t0, flush=True)
            return False
        self.neutral()
        self.drone.move_down(20)
        time.sleep(0.35)
        self.check_deadline(deadline, 'SDK_DESCENT_1')
        t1 = self.state()['tof']
        print('AFTER_DOWN1_TOF', t1, flush=True)
        # Original verified second-descent eligibility from the old hover script.
        if 56 <= t1 <= 72 and 8 <= t0 - t1 <= 28:
            # Recheck current ToF before sending the second blocking SDK move.
            self.neutral()
            t1_live = self.state()['tof']
            if 56 <= t1_live <= 72 and 8 <= t0 - t1_live <= 28:
                self.check_deadline(deadline, 'BEFORE_SDK_DESCENT_2')
                self.drone.move_down(20)
                time.sleep(0.35)
                self.check_deadline(deadline, 'SDK_DESCENT_2')
                print('AFTER_DOWN2_TOF', self.state()['tof'], flush=True)
            else:
                print('SDK_DOWN2_SKIPPED', t1_live, flush=True)
        else:
            print('SDK_DOWN2_SKIPPED', t1, flush=True)
        return True

    def descend(self):
        """Verify HOME, restore proven coarse descent, then fine-adjust to 30 cm."""
        deadline = time.monotonic() + OPERATION_TIMEOUT
        home_count = 0
        confirmed = False
        while True:
            image, markers, state = self.observe(deadline)
            height = state['tof']
            if not confirmed:
                home_count = home_count + 1 if HOME in markers else 0
                if home_count < ARRIVAL_FRAMES:
                    self.neutral()
                    continue
                confirmed = True
                print('START_LANDMARK_CONFIRMED', HOME, flush=True)
                if self.coarse_descent(deadline):
                    # No reuse of an image from before a blocking movement.
                    continue
            geometry, _ = self.analyze(image, 'RIGHT')
            cross = line_error(geometry, 'RIGHT')
            print('DESCENT_DATA', 'IDS', sorted(markers), 'TOF', height,
                  'LINE', geometry, 'CROSS', cross, flush=True)
            if altitude_rc(height) == 0:
                if cross is None:
                    self.neutral()
                    print('WAIT_FOR_LINE', flush=True)
                    continue
                print('DESCENT_COMPLETE', height, flush=True)
                return
            if (cross is not None and height > HEIGHT_CM + HEIGHT_TOLERANCE
                    and abs(cross) > DEADBAND_PX):
                # Correct one axis at the current height, then descend one pulse.
                # No experimental response window, tangent or marker steering.
                self.pulse(0, correction_rc(cross), deadline, hold_altitude=True)
                # Reobserve before any next command; do not act on old vision.
                image, markers, state = self.observe(deadline)
                height = state['tof']
            if altitude_rc(height) != 0:
                print('DESCEND', height, 'RC', (0, 0, altitude_rc(height)), flush=True)
                self.pulse(0, 0, deadline)

    def follow(self, direction, nominal_cm, target, origin):
        """Hardcoded travel axis; tape corrects drift; IDs verify waypoints.

        Distances are nominal course spacing, not measured displacement.
        An early visible target is not an abort or arrival until origin clears
        and at least one actual along-axis command has been sent.
        """
        deadline = time.monotonic() + OPERATION_TIMEOUT
        count, last_stamp = 0, None
        is_pad = target in (1, 3)
        origin_absent = 0
        origin_cleared = origin is None
        progressed = False
        print('LEG_START', direction, nominal_cm, 'cm nominal', 'TARGET', target, flush=True)
        while True:
            image, markers, state = self.observe(deadline)
            if not origin_cleared:
                origin_absent = origin_absent + 1 if origin not in markers else 0
                origin_cleared = origin_absent >= ARRIVAL_FRAMES
            if is_pad:
                mid = state.get('mid')
                if type(mid) is int and mid > 0 and mid != target:
                    raise RuntimeError(f'WRONG_MISSION_PAD {mid}')
                arrived = mid == target
                stamp = state['received_at']
            else:
                arrived = target in markers
                stamp = None
            if arrived and progressed and origin_cleared:
                self.neutral()
                if not is_pad or stamp != last_stamp:
                    count += 1
                    last_stamp = stamp
                print('LANDMARK_CONFIRMATION', target, count, '/', ARRIVAL_FRAMES, flush=True)
                if count >= ARRIVAL_FRAMES:
                    print('PAD_CONFIRMED' if is_pad else 'MARKER_CONFIRMED', target, flush=True)
                    return
                continue
            count, last_stamp = 0, None
            geometry, _ = self.analyze(image, direction)
            cross = line_error(geometry, direction)
            lr, fb = travel_rc(direction, geometry)
            print('NAV DATA:', 'TARGET', target, 'IDS', sorted(markers),
                  'CROSS', cross, 'GEOMETRY', geometry, 'RC', (lr, fb), flush=True)
            if cross is None:
                # No blind travel. Reacquire within the existing leg timeout.
                self.neutral()
                if altitude_rc(state['tof']) != 0:
                    self.pulse(0, 0, deadline)
                print('WAIT_FOR_LINE', flush=True)
                continue
            sent_lr, sent_fb, _ = self.pulse(lr, fb, deadline)
            along = sent_fb if direction == 'FORWARD' else (sent_lr if direction == 'RIGHT' else -sent_lr)
            progressed = progressed or along > 0


    def test_settle(self, deadline, seconds):
        """Neutral between commands; verify live telemetry while settling."""
        self.neutral()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_deadline(deadline, 'TEST_SETTLING')
            self.state()
            time.sleep(min(0.05, max(0, end - time.monotonic())))

    def test_align(self, direction, deadline):
        """One correction, settle, reobserve. No blind descent after line loss."""
        while True:
            image, markers, state = self.observe(deadline)
            height = state['tof']
            geometry, _ = self.analyze(image, direction)
            cross = line_error(geometry, direction)
            print('TEST_ALIGN', direction, 'TOF', height, 'CROSS', cross,
                  'IDS', sorted(markers), 'MID', state.get('mid'), flush=True)
            if cross is None:
                self.neutral()
                continue
            # A known mission pad may contain false tape patterns. Do not
            # issue horizontal correction from an image with a detected pad.
            if state.get('mid', -1) in range(1, 9):
                raise RuntimeError('TEST_PAD_VISIBLE_STOP: tape identity not verified')
            if altitude_rc(height) > 0:
                self.pulse(0, 0, deadline)
                self.test_settle(deadline, 0.35)
                continue
            if abs(cross) > DEADBAND_PX:
                correction = correction_rc(cross)
                lr, fb = (correction, 0) if direction == 'FORWARD' else (0, correction)
                self.pulse(lr, fb, deadline, hold_altitude=True)
                # Reuse the old hover response window as a neutral settling
                # interval, not an abort-on-no-improvement gate.
                self.test_settle(deadline, 0.85)
                continue
            if altitude_rc(height) != 0:
                self.pulse(0, 0, deadline)
                self.test_settle(deadline, 0.35)
                continue
            print('TEST_ALIGNED', direction, 'TOF', height, 'CROSS', cross, flush=True)
            return

    def run_left_forward_test(self):
        """Fixed 40 cm LEFT and 40 cm FORWARD; correction between 20 cm moves."""
        self.neutral()
        deadline = time.monotonic() + OPERATION_TIMEOUT
        count = 0
        while count < ARRIVAL_FRAMES:
            image, markers, state = self.observe(deadline)
            count = count + 1 if HOME in markers else 0
        print('START_LANDMARK_CONFIRMED', HOME, flush=True)
        self.coarse_descent(deadline)
        self.test_align('LEFT', deadline)
        print('DESCENT_COMPLETE', self.state()['tof'], flush=True)
        for direction in ('LEFT', 'FORWARD'):
            deadline = time.monotonic() + OPERATION_TIMEOUT
            print('TEST_LEG_START', direction, 40, 'cm commanded', flush=True)
            for step in (1, 2):
                self.test_align(direction, deadline)
                self.check_deadline(deadline, 'BEFORE_TEST_SDK_MOVE')
                if altitude_rc(self.state()['tof']) != 0:
                    raise RuntimeError('TEST_HEIGHT_CHANGED_BEFORE_MOVE')
                self.neutral()
                move = self.drone.move_left if direction == 'LEFT' else self.drone.move_forward
                move(20)
                print('TEST_MOVE_ACK', direction, step * 20, 'cm commanded', flush=True)
                self.test_settle(deadline, 0.35)
            self.test_align(direction, deadline)
        self.neutral()
        print('LEFT_FORWARD_TEST_COMPLETE: LANDING NEXT', flush=True)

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

    def run(self, branch, pad, *, first_leg_only=False):
        """Execute selected route; caller handles landing on every exit."""
        plan = route_plan(branch, pad)
        self.neutral()
        self.descend()
        origin = HOME
        for direction, distance, target in (plan[:1] if first_leg_only else plan):
            if direction == 'ROTATE':
                self.rotate_180()
            else:
                self.follow(direction, distance, target, origin)
                origin = target if target not in (1, 3) else None
        if first_leg_only:
            self.neutral()
            print('FIRST_LEG_COMPLETE: MARKER 25 CONFIRMED; LANDING NEXT', flush=True)
            return
        print('MISSION_COMPLETE: HOME 23 CONFIRMED', flush=True)


def safety_audit():
    print('Fixed route: RIGHT 40, FORWARD 45, turn, FORWARD 45, turn, LEFT 40 (nominal cm)')
    print('Black tape: cross-axis correction only; no tangent travel or branch choice')
    print('Battery >=35%; fresh telemetry <=0.6s; positive ToF; valid video')
    print('30cm altitude (27-33cm band); RC pulses 0.14s; correction strengths 12/16/20')
    print('HOME confirmed once; restore up to two SDK down 20 moves inside historical ToF envelope, then RC fine descent')
    print('Conflicting or missing tape: neutral wait in travel, bounded by existing 25s operation timeout')
    print('Early target visibility not an abort; origin clearance and commanded progress before confirmation')
    print('Expected IDs confirmed in 3 observations; yaw check after turns; landing attempted on exit')
    print('No 0.85s response gate, tangent support gate, outgoing-side gate or extra altitude-abort gate')
    print('No measured odometry, obstacle/edge detection or proof of physical waypoint arrival')


def self_test():
    """Offline regression tests, no network, no motors."""
    from datetime import timedelta
    from unittest.mock import patch
    import cv2
    import numpy as np
    from offline_path_geometry import analyze_direction
    def rejects(fn, expected):
        try:
            fn()
        except (RuntimeError, ValueError) as exc:
            assert str(exc).startswith(expected), repr(exc)
        else:
            raise AssertionError('Expected failure: ' + expected)
    def g(cross=0, angle=90):
        return dict(status='AXIS_CANDIDATE', cross_track_px=cross, axis_angle_deg=angle)
    assert route_plan(25, 3) == [('RIGHT',40,25),('FORWARD',45,3),('ROTATE',180,None),('FORWARD',45,25),('ROTATE',180,None),('LEFT',40,23)]
    assert travel_rc('RIGHT',g(0,60)) == (12,0)
    assert travel_rc('LEFT',g(0,-60)) == (-12,0)
    assert travel_rc('RIGHT',g(10)) == (8,-12)
    assert travel_rc('LEFT',g(-10)) == (-8,12)
    assert travel_rc('RIGHT',g(30)) == (0,-20)
    assert travel_rc('FORWARD',g(20,0)) == (16,0)
    assert travel_rc('FORWARD',g(-10,0)) == (-12,8)
    assert travel_rc('FORWARD',g(0,25)) == (0,12)
    assert travel_rc('RIGHT',{}) == (0,0)
    print('PASS: hardcoded directions, correction signs, 12/16/20 gains, neutral on invalid geometry')
    frame = np.full((320,240,3),255,np.uint8)
    cv2.line(frame,(8,150),(105,150),(0,0,0),9)
    cv2.line(frame,(135,150),(232,150),(0,0,0),9)
    right,_ = analyze_direction(frame,'RIGHT')
    left,_ = analyze_direction(frame,'LEFT')
    assert right['status']==left['status']=='AXIS_CANDIDATE', (right,left)
    assert right['candidate_components']==2 and abs(right['cross_track_px']+10)<=2, right
    assert right['cross_track_px']==left['cross_track_px']
    conflict = np.full_like(frame,255)
    cv2.line(conflict,(8,140),(105,140),(0,0,0),9)
    cv2.line(conflict,(135,180),(232,180),(0,0,0),9)
    bad,_=analyze_direction(conflict,'RIGHT')
    assert bad['status']=='AMBIGUOUS_DIRECTIONAL_COMPONENTS',bad
    print('PASS: agreeing tape fragments combined; conflicting fragments not used; RIGHT/LEFT identical drift')
    class MockFlight(HybridFlight):
        def __init__(self, observations, sdk_heights=(62, 46)):
            self.observations=iter(observations); self.pulses=[]; self.turns=0; self.neutrals=0
            self.sdk_heights=iter(sdk_heights); self.down_calls=[]; self.drone=self
        def observe(self, deadline):
            image, markers, self.current_state = next(self.observations)
            return image, markers, self.current_state
        def state(self): return self.current_state
        def move_down(self, cm):
            self.down_calls.append(cm)
            self.current_state = dict(self.current_state, tof=next(self.sdk_heights))
        def analyze(self, image, direction): return image,None
        def neutral(self): self.neutrals+=1
        def pulse(self,lr,fb,deadline,**kwargs):
            self.pulses.append((lr,fb,kwargs)); return lr,fb,0
        def rotate_180(self): self.turns+=1
    def obs(geometry=None, ids=(), tof=30, mid=-1, stamp=0):
        return g() if geometry is None else geometry, {i:(12,40) for i in ids},dict(tof=tof,mid=mid,received_at=stamp)
    # HOME may disappear after confirmation; ambiguous tape does not abort descent.
    initial=[obs({},[23],81),obs({},[23],81),obs({},[23],80),obs({},[24],46),obs({},[],30),obs(g(),[],30)]
    with patch('time.sleep'):
        for start, first, final in [(78,62,44),(79,64,46),(79,62,46)]:
            samples=[obs({},[23],start)]*3 + [obs({},[],final),obs(g(),[],30)]
            probe=MockFlight(samples, sdk_heights=(first,final));probe.descend()
            assert probe.down_calls==[20,20]
            assert len(probe.pulses)==1 and probe.pulses[0][:2]==(0,0)
        # If first descent overshoots or ends below second-move envelope, do NOT send another down 20.
        probe=MockFlight([obs({},[23],78)]*3 + [obs({},[],50),obs(g(),[],30)],sdk_heights=(50,))
        probe.descend();assert probe.down_calls==[20]
        # At a lower initial height, skip SDK moves and use fine RC only.
        probe=MockFlight([obs({},[23],45)]*3 + [obs(g(),[],30)],sdk_heights=())
        probe.descend();assert probe.down_calls==[] and len(probe.pulses)==1
    print('PASS: historical ToF sequences 78/62/44, 79/64/46, 79/62/46; no blind second or third SDK descent')
    probe=MockFlight(initial);probe.descend()
    assert probe.down_calls==[20,20]
    assert len(probe.pulses)==1 and all((lr,fb)==(0,0) for lr,fb,_ in probe.pulses)
    # Early target visibility is tolerated, but not treated as arrival.
    right_leg=[obs(g(),[23,25]),obs({},[23,25]),obs(g(),[25]),obs(g(),[25]),obs(g(),[25]),obs(g(),[25]),obs(g(),[25])]
    probe=MockFlight(initial+right_leg);probe.run(25,3,first_leg_only=True)
    assert probe.turns==0 and any(lr>0 for lr,fb,_ in probe.pulses)
    assert len([1 for lr,fb,_ in probe.pulses if lr>0])==3
    # Full fixed route, including pad confirmation from distinct packets.
    forward=[obs(g(),[25]),obs(g()),obs(g()),obs(g()),obs(g(),mid=3,stamp=1),obs(g(),mid=3,stamp=1),obs(g(),mid=3,stamp=2),obs(g(),mid=3,stamp=3)]
    back=[obs(g()),obs(g(),[25]),obs(g(),[25]),obs(g(),[25])]
    left_leg=[obs(g(),[25]),obs(g()),obs(g()),obs(g()),obs(g(),[23]),obs(g(),[23]),obs(g(),[23])]
    probe=MockFlight(initial+right_leg+forward+back+left_leg);probe.run(25,3)
    assert probe.turns==2 and any(lr<0 for lr,fb,_ in probe.pulses) and any(fb>0 for lr,fb,_ in probe.pulses)
    print('PASS: HOME latch, ambiguous descent, early-target handling, first leg and full mock route')
    class PulseProbe:
        def __init__(self,height): self.height=height; self.drone=self; self.commands=[]
        def state(self): return {'tof':self.height}
        def check_deadline(self,*args): pass
        def send_rc_control(self,*args): self.commands.append(args)
        def neutral(self): self.send_rc_control(0,0,0,0)
    with patch('time.sleep'):
        for z,hold,expected in [(80,False,(0,0,-20,0)),(80,True,(0,-20,0,0)),(30,False,(0,-20,0,0)),(26,True,(0,0,10,0))]:
            p=PulseProbe(z);HybridFlight.pulse(p,0,-20,time.monotonic()+2,hold_altitude=hold)
            assert p.commands==[expected,(0,0,0,0)],p.commands
    now=datetime.now();state=dict(received_at=now,bat=35,tof=30)
    assert validate_state(state,now)==state
    rejects(lambda:validate_state(dict(state,bat=34),now),'LOW_OR_INVALID_BATTERY')
    rejects(lambda:validate_state(dict(state,tof=0),now),'INVALID_OR_ZERO_TOF')
    rejects(lambda:validate_state(dict(state,received_at=now-timedelta(seconds=1)),now),'STALE_TELEMETRY')
    print('PASS: actual pulse command isolation, telemetry and battery; NO NETWORK, NO FLIGHT')

    # Exercise the new mode with mocked flight and real alignment decisions.
    class TestProbe(MockFlight):
        def __init__(self, observations):
            super().__init__(observations, sdk_heights=(65,48))
            self.moves=[]; self.settles=[]
        def test_settle(self, deadline, seconds): self.settles.append(seconds)
        def move_left(self, cm): self.moves.append(('LEFT',cm))
        def move_forward(self, cm): self.moves.append(('FORWARD',cm))
    z = obs(g(), [], 30)
    probe=TestProbe([obs({},[23],79)]*3 + [obs(g(-34),[],48),obs(g(),[],48),z] + [z]*6)
    with patch('time.sleep'):
        probe.run_left_forward_test()
    assert probe.down_calls==[20,20]
    assert probe.moves==[('LEFT',20),('LEFT',20),('FORWARD',20),('FORWARD',20)]
    assert probe.pulses[0]==(0,20,{'hold_altitude':True})
    assert probe.settles[0]==0.85
    probe=TestProbe([obs({},[],39),z])
    probe.test_align('LEFT',time.monotonic()+2)
    assert not probe.pulses
    probe=TestProbe([obs(g(-34),[],30,mid=3)])
    rejects(lambda:probe.test_align('LEFT',time.monotonic()+2),'TEST_PAD_VISIBLE_STOP')
    assert not probe.pulses
    print('PASS: LEFT 20+20, FORWARD 20+20; correction settling; no blind descent or detected-pad correction; NO FLIGHT')


def run_flight(branch, pad, *, first_leg_only=False, left_forward_test=False):
    """Connect, take off, execute mission, and attempt landing in all exits."""
    if not left_forward_test:
        route_plan(branch, pad)  # Reject unsupported route before network or takeoff.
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
            if (getattr(raw, "shape", None) == (720, 320, 3)
                    and usable_image(flight_orient(raw))):
                controller.previous_frame = raw
                break
            time.sleep(0.1)
        print('FLIGHT_MODE:', 'LEFT 40 / FORWARD 40 TEST' if left_forward_test else ('FIRST_LEG_ONLY (land at marker 25)' if first_leg_only else 'FULL_MISSION'), flush=True)
        print('Verify LEFT then FORWARD tape, drone nose north, clear floor course and observer.' if left_forward_test else 'Verify right branch/pad, drone nose north, clear floor course and observer.')
        if input('Type SAFE-AREA-VERIFIED to fly: ').strip() != 'SAFE-AREA-VERIFIED':
            print('CANCELLED')
            return
        # No initial altitude or marker-centering gate. Firmware sets takeoff height.
        # Retain exact analyzed images so a failure can be replayed offline.
        # Logging failure must not change the movement algorithm.
        from pathlib import Path
        capture_dir = Path('captures') / ('fixed_route_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            capture_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            print('CAPTURE_LOG_UNAVAILABLE', repr(exc), flush=True)
        else:
            frame_number = 0
            def analyze_logged(image, direction):
                nonlocal frame_number
                geometry, view = flight_analyze(image, direction)
                frame_number += 1
                stem = f'{frame_number:05d}_{direction}'
                try:
                    ok1 = cv2.imwrite(str(capture_dir / (stem + '_original.png')), image)
                    ok2 = cv2.imwrite(str(capture_dir / (stem + '_detected.png')), view)
                    print('FRAME', stem, 'SAVED', ok1 and ok2, flush=True)
                except (OSError, cv2.error) as exc:
                    print('CAPTURE_WRITE_FAILED', repr(exc), flush=True)
                return geometry, view
            controller.analyze = analyze_logged
            print('CAPTURE_DIR', capture_dir, flush=True)
        takeoff_attempted = True
        drone.takeoff()
        if left_forward_test:
            controller.run_left_forward_test()
        else:
            controller.run(branch, pad, first_leg_only=first_leg_only)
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
    mode.add_argument('--left-forward-test', action='store_true')
    mode.add_argument('--route-self-test', '--self-test', dest='self_test', action='store_true')
    mode.add_argument('--safety-audit', action='store_true')
    parser.add_argument('--first-leg-only', action='store_true', help='With --hybrid, stop after marker 25 and land')
    parser.add_argument('--branch-marker', type=int, choices=(25,))
    parser.add_argument('--pad', type=int, choices=(1, 3))
    args = parser.parse_args()
    if args.first_leg_only and not args.hybrid:
        parser.error('--first-leg-only requires --hybrid')
    if args.left_forward_test:
        run_flight(None, None, left_forward_test=True)
    elif args.hybrid:
        if args.branch_marker is None or args.pad is None:
            parser.error('--hybrid requires --branch-marker and --pad')
        run_flight(args.branch_marker, args.pad, first_leg_only=args.first_leg_only)
    elif args.self_test:
        self_test()
    else:
        safety_audit()


if __name__ == '__main__':
    main()
