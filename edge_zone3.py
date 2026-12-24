"""Nœud EDGE de la Zone 3. Lancer : python3 edge_zone3.py"""
import base64, io, json, random, time
from pathlib import Path
import numpy as np
import paho.mqtt.client as mqtt
import tensorflow as tf
from PIL import Image

ZONE = 3
INTERVALLE = 10.0   # secondes entre deux images
labels = json.loads(Path("labels.json").read_text())
itp = tf.lite.Interpreter(model_path="model_int8.tflite", num_threads=1)  # 1 thread : CPU modeste
itp.allocate_tensors()
inp, out = itp.get_input_details()[0], itp.get_output_details()[0]

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect("localhost", 1883)
client.loop_start()

# Chaque zone reçoit ses propres images (un tiers de camera/)
images = sorted(p for p in Path("camera").rglob("*") if p.is_file())
random.Random(42).shuffle(images)
images = images[ZONE - 1::3]
print(f"Edge Zone {ZONE} : {len(images)} images, Ctrl+C pour arrêter")
while True:                       # flux continu, comme une caméra
    for path in images:
        debut = time.perf_counter()
        img = Image.open(path).convert("RGB")
        x = np.expand_dims(np.array(img.resize((224, 224)), dtype=np.uint8), 0)
        t0 = time.perf_counter()
        itp.set_tensor(inp["index"], x)
        itp.invoke()
        raw = itp.get_tensor(out["index"])[0]
        latency = (time.perf_counter() - t0) * 1000
        scale, zero = out["quantization"]
        probs = (raw.astype(np.float32) - zero) * scale
        k = int(probs.argmax())
        buf = io.BytesIO()
        img.resize((96, 96)).save(buf, "JPEG", quality=60)   # miniature pour l'affichage
        msg = {"zone": f"Zone {ZONE}", "classe": labels[k], "reel": path.parent.name,
               "confiance": round(float(probs[k]), 3), "latence_ms": round(latency, 1),
               "octets_image": path.stat().st_size,
               "miniature": base64.b64encode(buf.getvalue()).decode()}
        client.publish("ferme/edge", json.dumps(msg), qos=1).wait_for_publish()
        print(msg["zone"], msg["classe"], msg["confiance"], f"{latency:.1f} ms")
        time.sleep(max(0, INTERVALLE - (time.perf_counter() - debut)))
