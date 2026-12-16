class RouteController:
    """Offline mission decisions only. No drone commands."""

    def __init__(self):
        self.state = "START"
        self.request_found = False

    def update(self, event, pad_id=None, request_active=None):
        if self.state == "SAFE_STOP":
            return "STOP"

        if event not in ("HOME", "PATH", "TABLE_ZONE"):
            self.state = "SAFE_STOP"
            return "STOP"

        if self.state == "START":
            if event != "HOME":
                return "WAIT_HOME"
            self.state = "TO_B"
            return "SELECT_B"

        if self.state == "TO_B":
            if event == "TABLE_ZONE":
                if pad_id != 3:
                    return "HOLD_VERIFY_PAD"
                if type(request_active) is not bool:
                    return "HOLD_VERIFY_REQUEST"

                self.request_found = request_active
                self.state = "RETURN_B"

                return (
                    "REPORT_REQUEST_B"
                    if request_active else "RETURN_ON_B"
                )
            return "FOLLOW_B"

        if self.state == "RETURN_B":
            if event == "HOME":
                if self.request_found:
                    self.state = "COMPLETE"
                    return "READY_FOR_LANDING"

                self.state = "TO_A"
                return "SELECT_A"

            return "RETURN_ON_B"

        if self.state == "TO_A":
            if event == "TABLE_ZONE":
                if pad_id != 1:
                    return "HOLD_VERIFY_PAD"
                if type(request_active) is not bool:
                    return "HOLD_VERIFY_REQUEST"

                self.request_found = request_active
                self.state = "RETURN_A"

                return (
                    "REPORT_REQUEST_A"
                    if request_active else "RETURN_ON_A"
                )
            return "FOLLOW_A"

        if self.state == "RETURN_A":
            if event == "HOME":
                self.state = "COMPLETE"
                return "READY_FOR_LANDING"

            return "RETURN_ON_A"

        return "STOP"


def hybrid_guide(geometry, direction):
    import math

    if direction not in ("RIGHT", "LEFT", "FORWARD"):
        raise ValueError("INVALID_DIRECTION")

    if geometry.get("status") != "AXIS_CANDIDATE":
        return 0, 0, "STOP_PATH_LOST"

    try:
        ex = float(geometry["x_error_px"])
        ey = float(geometry["y_error_px"])
        angle = math.radians(float(geometry["axis_angle_deg"]))
    except (KeyError, TypeError, ValueError):
        return 0, 0, "STOP_INVALID_GEOMETRY"

    if not all(math.isfinite(v) for v in (ex, ey, angle)):
        return 0, 0, "STOP_INVALID_GEOMETRY"

    if direction == "FORWARD":
        error = ey
        alignment = abs(math.sin(angle))
    else:
        error = ex
        alignment = abs(math.cos(angle))

    if alignment < 0.866:
        return 0, 0, "STOP_WRONG_PATH_AXIS"

    drift = abs(error)

    if drift > 30:
        return 0, 0, "STOP_EXCESSIVE_DRIFT"

    if drift <= 7:
        travel, correction = 12, 0
    elif drift <= 15:
        travel, correction = 8, 12
    elif drift <= 25:
        travel, correction = 0, 16
    else:
        travel, correction = 0, 20

    correction = correction if error > 0 else -correction

    if direction == "RIGHT":
        lr, fb = travel, correction
    elif direction == "LEFT":
        lr, fb = -travel, correction
    else:
        lr, fb = correction, travel

    return lr, fb, "CORRECT" if correction else "FOLLOW"


def hybrid_route_plan(branch_marker, expected_pad):

    if branch_marker not in (24, 25):
        raise ValueError("INVALID_BRANCH_MARKER")

    if expected_pad not in (1, 3):
        raise ValueError("INVALID_MISSION_PAD")

    return [
        ("VERIFY_MARKER", 23),
        ("FOLLOW_RIGHT", 35, branch_marker),
        ("FOLLOW_FORWARD", 45, expected_pad),
        ("VERIFY_PAD", expected_pad),
        ("ROTATE_CW", 180),
        ("FOLLOW_FORWARD", 45, branch_marker),
        ("ROTATE_CW", 180),
        ("FOLLOW_LEFT", 35, 23),
        ("VERIFY_MARKER", 23),
    ]