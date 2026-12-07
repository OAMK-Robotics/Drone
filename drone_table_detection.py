from djitellopy import Tello
import time
import random
import json
import threading
import traceback
from datetime import datetime, timezone


import os
from pathlib import Path
from dotenv import load_dotenv
from paho.mqtt import client as mqtt_module


# ---------- MQTT configuration ----------
load_dotenv(Path(__file__).resolve().parent / "mqtt_config.env")


MQTT_BROKER = os.environ["BROKER"]
MQTT_PORT = int(os.environ["PORT"])
MQTT_USERNAME = os.environ["USERNAME"]
MQTT_PASSWORD = os.environ["PASSWD"]


MQTT_COMMAND_TOPIC = os.environ["TOPIC"]
MQTT_EVENT_TOPIC = os.environ["EVENT_TOPIC"]
MQTT_CLIENT_ID = os.environ["DETECTION_CLIENT_ID"]


# Event types that must never be sent to the broker.
SUPPRESSED_EVENTS = ("error", "no-table-found")


# ---------- Altitude hold configuration ----------
# Height above the ground position, measured with the barometer.
TARGET_HEIGHT_CM = 160
ALTITUDE_TOLERANCE_CM = 8
ALTITUDE_MAX_SPEED = 25      # cm/s, maximum vertical RC speed
ALTITUDE_MIN_SPEED = 10      # cm/s, minimum vertical RC speed
ALTITUDE_TIMEOUT_S = 12      # maximum time spent on one correction


message_id = 1
mqtt_connected = False
mission_requested = False
mission_running = False


mission_lock = threading.Lock()


def log(message):
    print(message, flush=True)


mqtt_client = mqtt_module.Client(
    mqtt_module.CallbackAPIVersion.VERSION2,
    client_id=MQTT_CLIENT_ID,
    protocol=mqtt_module.MQTTv311,
)


mqtt_client.username_pw_set(
    username=MQTT_USERNAME,
    password=MQTT_PASSWORD,
)


def on_mqtt_connect(client, userdata, flags, reason_code, properties):
    global mqtt_connected

    if not reason_code.is_failure:
        mqtt_connected = True
        log("Connected to MQTT broker")

        result, subscription_id = client.subscribe(
            MQTT_COMMAND_TOPIC,
            qos=1,
        )

        if result == mqtt_module.MQTT_ERR_SUCCESS:
            log(f"Subscription requested: {MQTT_COMMAND_TOPIC}")
        else:
            log(f"MQTT subscription failed: {result}")
    else:
        mqtt_connected = False
        log(f"MQTT connection failed: {reason_code}")


def on_mqtt_disconnect(
    client,
    userdata,
    disconnect_flags,
    reason_code,
    properties,
):
    global mqtt_connected

    mqtt_connected = False
    log(f"Disconnected from MQTT broker: {reason_code}")


def on_mqtt_message(client, userdata, msg):
    global mission_requested

    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        log("Invalid MQTT command payload received")
        return

    if not isinstance(payload, dict):
        log("Invalid MQTT command: expected a JSON object")
        return

    command = payload.get("command")

    if command == "start_mission":
        with mission_lock:
            if mission_running:
                log("Mission already running; ignoring start command")
                return

            if mission_requested:
                log("Mission already requested; ignoring duplicate command")
                return

            mission_requested = True

        log("Start command received")
    else:
        log(f"Ignored MQTT command: {command}")


mqtt_client.on_connect = on_mqtt_connect
mqtt_client.on_disconnect = on_mqtt_disconnect
mqtt_client.on_message = on_mqtt_message


def publish(event_type, table_id=None, extra_data=None):
    """Publish an event without allowing MQTT errors to interrupt flight."""
    global message_id

    # Never publish error or no-table events to the broker.
    if event_type in SUPPRESSED_EVENTS:
        log(f"[CHECK] Suppressed '{event_type}' event (not published)")
        return

    # Ignore events with invalid table IDs.
    # Events without a table ID are still allowed.
    if table_id is not None:
        if not isinstance(table_id, int) or not 1 <= table_id <= 8:
            return

    try:
        data = {}

        if table_id is not None:
            # Publish mission pad 3 as table 2.
            data["table_id"] = 2 if table_id == 3 else table_id

        if extra_data:
            data.update(extra_data)

        # Keep your existing MQTT payload format.
        payload = {
            "data": data
        }

        message = json.dumps(payload)
        message_id += 1

        log(message)

        if not mqtt_connected:
            log("Warning: MQTT is not connected; event delivery is uncertain")

        result = mqtt_client.publish(
            MQTT_EVENT_TOPIC,
            message,
            qos=1,
        )

        if result.rc != mqtt_module.MQTT_ERR_SUCCESS:
            log(f"MQTT publish failed: {result.rc}")

    except Exception:
        log(f"Failed to publish event: {event_type}")
        traceback.print_exc()


# ---------- Barometer altitude control ----------
def read_barometer_cm(tello):
    """Return the barometer reading in cm (absolute height)."""
    return float(tello.get_barometer())


def read_baseline_barometer_cm(tello, samples=10, delay=0.1):
    """Average several barometer readings to reduce noise."""
    readings = []

    for _ in range(samples):
        readings.append(read_barometer_cm(tello))
        time.sleep(delay)

    return sum(readings) / len(readings)


def hold_altitude(tello, target_baro_cm, label="altitude hold"):
    """Move up or down until the barometer matches the target altitude.

    Uses vertical RC control and always sends a stop command at the end.
    """
    end_time = time.time() + ALTITUDE_TIMEOUT_S

    try:
        while time.time() < end_time:
            current = read_barometer_cm(tello)
            error = target_baro_cm - current

            if abs(error) <= ALTITUDE_TOLERANCE_CM:
                log(
                    f"[CHECK] {label}: within tolerance "
                    f"(error {error:.1f} cm)"
                )
                return True

            speed = max(
                ALTITUDE_MIN_SPEED,
                min(ALTITUDE_MAX_SPEED, int(abs(error) * 0.5)),
            )

            if error < 0:
                speed = -speed

            tello.send_rc_control(0, 0, speed, 0)
            time.sleep(0.1)

        log(f"[CHECK] {label}: timed out before reaching target")
        return False

    except Exception as error:
        log(f"[ERROR] Altitude hold failed: {error}")
        traceback.print_exc()
        return False

    finally:
        try:
            tello.send_rc_control(0, 0, 0, 0)
            time.sleep(0.5)
        except Exception:
            pass


# ---------- Drift correction ----------
def correct_left_drift(tello, correction_cm=5):
    """Apply a sideways RC correction.

    Sends the RC command repeatedly because a single RC command may not
    produce a visible movement.
    """
    correction_speed = 20  # cm/s
    correction_seconds = correction_cm / correction_speed
    command_interval = 0.1

    try:
        end_time = time.time() + correction_seconds

        while time.time() < end_time:
            tello.send_rc_control(
                +correction_speed,  # positive = right, negative = left
                0,                  # no forward/backward velocity
                0,                  # no up/down velocity
                0                   # no yaw
            )

            time.sleep(command_interval)

        tello.send_rc_control(0, 0, 0, 0)

        log(
            f"[CHECK] Applied approximately {correction_cm} cm "
            "sideways correction"
        )
    except Exception as error:
        log(f"[ERROR] Drift correction failed: {error}")
        traceback.print_exc()


# ---------- Tello mission ----------
def run_tello_mission():
    global mission_running

    with mission_lock:
        mission_running = True

    TELLO_IP = "192.168.1.63"

    tello = None
    stage = "initializing"
    takeoff_attempted = False
    landing_confirmed = False

    try:
        stage = "creating Tello connection"
        log(f"[CHECK] Connecting to Tello at {TELLO_IP}")

        tello = Tello(host=TELLO_IP)
        tello.connect()

        # 10 cm/s is the slowest speed accepted by the Tello SDK.
        tello.set_speed(10)

        log("[CHECK] SDK connection and initial telemetry received")
        log("[CHECK] Flight speed set to 10 cm/s")

        stage = "enabling mission pads"
        log("[CHECK] Enabling mission pads")
        tello.enable_mission_pads()

        # 0 = downward camera only.
        stage = "setting mission-pad detection direction"
        tello.set_mission_pad_detection_direction(0)
        log("[CHECK] Mission-pad detection set to downward camera")

        # Record the ground barometer reading before takeoff.
        stage = "reading ground barometer"
        ground_baro_cm = read_baseline_barometer_cm(tello)
        target_baro_cm = ground_baro_cm + TARGET_HEIGHT_CM
        log(
            f"[CHECK] Ground barometer: {ground_baro_cm:.1f} cm; "
            f"target: {target_baro_cm:.1f} cm "
            f"({TARGET_HEIGHT_CM} cm above ground)"
        )

        target_found = False
        detected_pad = None

        # Each search iteration travels 250 cm:
        # 70 + 70 + 70 + 40 = 250 cm.
        # If a table is found, the drone lands after that iteration.
        # If not, it rotates 180 degrees and runs the next iteration.
        max_search_iterations = 2
        search_iteration = 0

        stage = "taking off"
        log("[CHECK] Sending takeoff command")

        takeoff_attempted = True
        tello.takeoff()

        log("[CHECK] Takeoff command completed")
        time.sleep(2)

        stage = "climbing to target height"
        log(f"[CHECK] Climbing to {TARGET_HEIGHT_CM} cm using barometer")
        hold_altitude(tello, target_baro_cm, "initial climb")

        # Give the drone time to stabilize before the first pad check.
        time.sleep(1)

        while search_iteration < max_search_iterations:
            stage = (
                f"search iteration {search_iteration + 1}/"
                f"{max_search_iterations}"
            )
            log(f"[CHECK] Starting {stage}")

            movement_distances = [70, 70, 70, 40]

            for movement_number, distance in enumerate(
                movement_distances,
                start=1,
            ):
                stage = (
                    f"search iteration {search_iteration + 1}, "
                    f"moving forward {distance} cm "
                    f"({movement_number}/4)"
                )
                log(f"[CHECK] {stage}")
                tello.move_forward(distance)

                time.sleep(1)

                # Correct sideways drift.
                correct_left_drift(tello, correction_cm=5)

                # Return to the target altitude before reading the pad.
                stage = (
                    f"search iteration {search_iteration + 1}, "
                    f"holding altitude ({movement_number}/4)"
                )
                hold_altitude(tello, target_baro_cm, "altitude hold")

                # Read the pad several times; a single reading can miss it.
                for reading in range(5):
                    pad = tello.get_mission_pad_id()

                    log(
                        f"[CHECK] Movement {movement_number}/4, "
                        f"reading {reading + 1}/5, raw pad={pad}"
                    )

                    if pad == 1 or pad == 3:
                        if not target_found:
                            # Publish only the first detected table.
                            publish("customer-detected", table_id=pad)
                            target_found = True
                            detected_pad = pad

                        break

                    time.sleep(0.5)

            # Land after this iteration if a table was found.
            if target_found:
                log(
                    f"[CHECK] Table found in search iteration "
                    f"{search_iteration + 1}; skipping remaining iterations"
                )
                tello.rotate_clockwise(180)
                break

            stage = (
                f"search iteration {search_iteration + 1}, "
                "rotating 180 degrees"
            )
            log("[CHECK] No table found; rotating 180 degrees")
            tello.rotate_clockwise(180)

            time.sleep(1)

            hold_altitude(tello, target_baro_cm, "altitude hold after turn")

            search_iteration += 1

        if target_found:
            table_id = 2 if detected_pad == 3 else detected_pad
            log(f"[CHECK] Table {table_id} found; landing")
        else:
            log("[CHECK] No table found; nothing published")

        stage = "landing"
        log("[CHECK] Sending landing command")
        tello.land()
        landing_confirmed = True

        log("[CHECK] Landing command completed")

    except BaseException as error:
        log(f"[ERROR] Mission failed during: {stage}")
        log(f"[ERROR] {type(error).__name__}: {error}")
        traceback.print_exc()

        if (
            tello is not None
            and takeoff_attempted
            and not landing_confirmed
        ):
            try:
                log("[RECOVERY] Attempting landing without extra movement")
                tello.send_rc_control(0, 0, 0, 0)
                tello.land()
                landing_confirmed = True
                log("[RECOVERY] Landing command completed")
            except Exception:
                log("[RECOVERY] Landing command failed")
                traceback.print_exc()
        else:
            log("[RECOVERY] No takeoff attempted; skipping landing command")

        # Errors are logged locally only and are not published to the broker.

        if not isinstance(error, Exception):
            raise

    finally:
        try:
            if tello is not None:
                try:
                    log("[CLEANUP] Disabling mission pads")
                    tello.disable_mission_pads()
                except Exception as error:
                    log(f"[CLEANUP] Could not disable mission pads: {error}")

                try:
                    log("[CLEANUP] Closing Tello connection")
                    tello.end()
                except Exception:
                    log("[CLEANUP] Could not close Tello connection cleanly")
                    traceback.print_exc()
        finally:
            with mission_lock:
                mission_running = False

            log("[CHECK] Mission finished")


# ---------- Main loop ----------
try:
    log(f"Connecting to MQTT broker at {MQTT_BROKER}:{MQTT_PORT}")
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    mqtt_client.loop_start()

    log(f"Waiting for MQTT command on {MQTT_COMMAND_TOPIC}...")

    while True:
        with mission_lock:
            start_now = mission_requested and not mission_running

            if start_now:
                mission_requested = False
                mission_running = True

        if start_now:
            run_tello_mission()

        time.sleep(0.5)


except KeyboardInterrupt:
    log("Stopping Tello MQTT controller")


finally:
    mqtt_client.disconnect()
    mqtt_client.loop_stop()