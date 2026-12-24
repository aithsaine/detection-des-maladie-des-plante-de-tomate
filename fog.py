"""Nœud FOG : agrège les messages des zones, déclenche les alertes, journalise."""
import csv, json, os
from collections import defaultdict, deque
import paho.mqtt.client as mqtt

history = defaultdict(lambda: deque(maxlen=5))
FIELDS = ["zone", "classe", "reel", "confiance", "latence_ms", "octets_image", "alerte"]
if not os.path.exists("journal.csv"):
    with open("journal.csv", "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)

def on_message(client, userdata, message):
    d = json.loads(message.payload)
    sick = "healthy" not in d["classe"].lower() and d["confiance"] > 0.7
    history[d["zone"]].append(sick)
    d["alerte"] = int(sum(history[d["zone"]]) >= 3)  # 3 détections sur les 5 dernières
    with open("journal.csv", "a", newline="") as f:
        csv.DictWriter(f, FIELDS, extrasaction="ignore").writerow(d)
    client.publish("ferme/fog", json.dumps(d), qos=1)   # vers Node-RED
    if d["alerte"]:
        print("ALERTE", d["zone"], d["classe"])
        
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = lambda c, *a: c.subscribe("ferme/edge", qos=1)
client.on_message = on_message
client.connect("localhost", 1883)
client.loop_forever()
