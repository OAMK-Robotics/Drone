import json
import time
from datetime import datetime, timezone


from easygopigo3 import EasyGoPiGo3


# ---------- MQTT configuration ----------
import os
from pathlib import Path
from dotenv import load_dotenv
from paho.mqtt import client as mqtt_module


load_dotenv(Path(__file__).resolve().parent / "mqtt_config.env")


MQTT_BROKER = os.environ["BROKER"]
MQTT_PORT = int(os.environ["PORT"])
MQTT_USERNAME = os.environ["USERNAME"]
MQTT_PASSWORD = os.environ["PASSWD"]


MQTT_EVENT_TOPIC = os.environ["EVENT_TOPIC"]
MQTT_CLIENT_ID = os.environ["BUTTON_CLIENT_ID"]


BUTTON_PORT = "AD1"

# Table this button belongs to.
TABLE_ID = 1


# ---------- MQTT ----------
mqtt_client = mqtt_module.Client(
    mqtt_module.CallbackAPIVersion.VERSION2,
    client_id=MQTT_CLIENT_ID,
    protocol=mqtt_module.MQTTv311,
)


mqtt_client.username_pw_set(
    username=MQTT_USERNAME,
    password=MQTT_PASSWORD,
)


mqtt_connected = False



def on_connect(client, userdata, flags, reason_code, properties):
    global mqtt_connected


    if not reason_code.is_failure:
        mqtt_connected = True
        print("Connected to MQTT broker", flush=True)
    else:
        mqtt_connected = False
        print("MQTT connection failed:", reason_code, flush=True)



def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    global mqtt_connected
    mqtt_connected = False
    print("Disconnected from MQTT broker", flush=True)



mqtt_client.on_connect = on_connect
mqtt_client.on_disconnect = on_disconnect


mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
mqtt_client.loop_start()



def publish_table_id():
    """Publish the table ID to the customer-detected topic."""
    payload = {
        "data": {
            "table_id": TABLE_ID
        }
    }


    result = mqtt_client.publish(
        MQTT_EVENT_TOPIC,
        json.dumps(payload),
        qos=1,
    )


    if result.rc == mqtt_module.MQTT_ERR_SUCCESS:
        print(f"Table {TABLE_ID} published to {MQTT_EVENT_TOPIC}", flush=True)
    else:
        print("MQTT table publish failed:", result.rc, flush=True)



# ---------- GoPiGo button ----------
try:
    gpg = EasyGoPiGo3()
    button = gpg.init_button_sensor(BUTTON_PORT)


    print(f"Waiting for button press on GoPiGo3 port {BUTTON_PORT}...", flush=True)


    was_pressed = False
    last_press_time = 0


    while True:
        is_pressed = button.is_button_pressed()
        now = time.monotonic()


        # Detect a new press, with basic debounce
        if is_pressed and not was_pressed and now - last_press_time > 0.5:
            last_press_time = now


            if mqtt_connected:
                publish_table_id()
            else:
                print("MQTT not connected; cannot publish table ID", flush=True)


        was_pressed = is_pressed
        time.sleep(0.05)


except KeyboardInterrupt:
    print("Stopping GoPiGo3 table button controller", flush=True)


finally:
    mqtt_client.loop_stop()
    mqtt_client.disconnect()