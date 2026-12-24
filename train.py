"""Entraînement MobileNetV2 (10 classes tomate) + quantification INT8."""
import json, random, shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

SRC = Path("data")        # vos 10 dossiers : lus seulement, jamais modifiés
OUT = Path("split")       # copies train / val
CAM = Path("camera")      # images de test, utilisées aussi par 2_edge.py

IMG, BATCH = (224, 224), 32

CLASS_NAMES = [
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites_Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
random.seed(42)

# 1) Vérification puis séparation 80 / 10 / 10
missing = [c for c in CLASS_NAMES if not (SRC / c).is_dir()]
if missing:
    raise SystemExit(f"Dossiers introuvables dans {SRC.resolve()} : {missing}")
shutil.rmtree(OUT, ignore_errors=True)
shutil.rmtree(CAM, ignore_errors=True)
counts = []
for c in CLASS_NAMES:
    files = sorted(f for f in (SRC / c).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.shuffle(files)
    n = len(files)
    counts.append(int(.8 * n))
    print(f"{c}: {n} images")
    for dest, group in ((OUT/"train", files[:int(.8*n)]), (OUT/"val", files[int(.8*n):int(.9*n)]), (CAM, files[int(.9*n):])):
        (dest / c).mkdir(parents=True)
        for f in group:
            shutil.copy(f, dest / c / f.name)

def load(folder, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        folder, class_names=CLASS_NAMES, image_size=IMG, batch_size=BATCH, shuffle=shuffle)
train = load(OUT/"train", True)
val = load(OUT/"val", False)

# Compense les classes qui ont moins d'images
weights = {i: sum(counts) / (len(counts) * n) for i, n in enumerate(counts)}

# Augmentation appliquée aux données, hors du modèle (sinon la conversion INT8 échoue)
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomContrast(0.2)])
train_aug = train.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

# 2) Modèle
base = tf.keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

inp = tf.keras.Input(IMG + (3,))
x = tf.keras.layers.Rescaling(1/127.5, offset=-1)(inp)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = tf.keras.Model(inp, out)

def fit(lr, epochs):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(train_aug, validation_data=val, epochs=epochs, class_weight=weights, callbacks=[stop])

fit(1e-3, 8)                      # phase 1 : seule la nouvelle tête apprend
base.trainable = True             # phase 2 : fine-tuning des 30 dernières couches
for layer in base.layers[:-30]:
    layer.trainable = False
fit(1e-5, 10)
model.save("model_float.keras")
Path("labels.json").write_text(json.dumps(CLASS_NAMES))

# 3) Quantification INT8
def representative():
    for images, _ in train.unbatch().batch(1).take(200):
        yield [images]

model.export("saved_model")
conv = tf.lite.TFLiteConverter.from_saved_model("saved_model")
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
Path("model_int8.tflite").write_bytes(conv.convert())

# 4) Évaluation des deux modèles sur les images de test
itp = tf.lite.Interpreter(model_path="model_int8.tflite")
itp.allocate_tensors()
i_in, i_out = itp.get_input_details()[0]["index"], itp.get_output_details()[0]["index"]
matrix = np.zeros((10, 10), int)
ok_float = total = 0
for k, c in enumerate(CLASS_NAMES):
    for f in (CAM / c).iterdir():
        x = np.expand_dims(np.array(Image.open(f).convert("RGB").resize(IMG), np.uint8), 0)
        itp.set_tensor(i_in, x)
        itp.invoke()
        matrix[k, itp.get_tensor(i_out)[0].argmax()] += 1
        ok_float += int(model(x.astype("float32"), training=False).numpy().argmax() == k)
        total += 1
print(f"Précision float : {ok_float/total:.2%} | INT8 : {matrix.trace()/total:.2%}")
print("Matrice de confusion (lignes = vérité) :\n", matrix)
for name, p in (("float", "model_float.keras"), ("int8", "model_int8.tflite")):
    print(f"Taille {name} : {Path(p).stat().st_size/1e6:.1f} Mo")
