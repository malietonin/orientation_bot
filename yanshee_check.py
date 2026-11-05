"""
Yanshee preflight check. Run this BEFORE the bot, on the day the robot arrives.

    YANSHEE_IP=192.168.0.26 python yanshee_check.py

It uses only the Python standard library and talks to the same REST service
on port 9090 that the YanAPI library uses.
"""
import json
import os
import sys
import time
import urllib.request

IP = os.environ.get("YANSHEE_IP") or (sys.argv[1] if len(sys.argv) > 1 else None)
if not IP:
    sys.exit("Set the robot's address first, e.g.  YANSHEE_IP=192.168.0.26 python yanshee_check.py")
BASE = f"http://{IP}:9090/v1"


def call(method, path, body=None, timeout=5):
    """Send one request to the robot and return its JSON reply."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(BASE + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


# 1. Can the Mac reach the robot, and is the battery healthy?
battery = None
try:
    reply = call("GET", "/devices/battery")
    battery = reply["data"]["percent"]
    report("Robot reachable", reply.get("code") == 0, f"(battery {battery}%)")
except Exception as error:
    report("Robot reachable", False, f"({error})")
    print("\nCheck: same Wi-Fi as the Mac? Correct IP? Wi-Fi that blocks device-to-device traffic?")
    sys.exit(1)

# 2. Speaker volume
try:
    volume = call("GET", "/devices/volume")["data"]["volume"]
    report("Speaker volume readable", True, f"(volume {volume} of 100)")
except Exception as error:
    report("Speaker volume readable", False, f"({error})")

# 3. Speech. The payload is nested JSON: the "tts" value is itself a JSON string.
try:
    text = "Hello, I am Evie, the orientation assistant for G I U."
    tts = json.dumps({"text": text, "speed": 50, "volume": 5, "pitch": 50, "languageType": "EnUs"})
    reply = call("PUT", "/voice/tts", {"tts": tts})
    report("Speech request accepted", reply.get("code") == 0, f"(reply: {reply.get('msg')})")
    time.sleep(max(1.5, len(text.split()) * 0.5))
    heard = input("Did the robot say the sentence out loud? (y/n): ").strip().lower() == "y"
    report("Robot voice heard", heard, "" if heard else "(raise the volume or check the speaker)")
except Exception as error:
    report("Speech request accepted", False, f"({error})")

# 4. Motion: a built-in wave. Skipped on low battery.
if battery is not None and battery < 30:
    report("Wave", False, "(skipped: battery below 30%, charge it first)")
else:
    input("\nThe robot will wave its right arm. Keep it on a flat surface with clear space, then press Enter. ")
    try:
        reply = call("PUT", "/motions", {
            "operation": "start",
            "motion": {"name": "wave", "repeat": 1, "speed": "normal", "direction": "right"},
            "timestamp": 0,
            "version": "v1",
        })
        report("Wave request accepted", reply.get("code") == 0, f"(reply: {reply.get('msg')})")
    except Exception as error:
        report("Wave request accepted", False, f"({error})")

print("\nIf everything passed, run the bot:  SPEAKER=yanshee YANSHEE_IP=%s python bot.py" % IP)
