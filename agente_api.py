import io
import json
import logging
import os
import re
import threading
import time
import unicodedata

import joblib
import nltk
import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, jsonify, request
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cycle_plan_local")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTEFACTOS_DIR = os.path.join(BASE_DIR, "artefactos")
NLP_MODEL_PATH = os.path.join(ARTEFACTOS_DIR, "modelo_nlp.joblib")
VIS_WEIGHTS_PATH = os.path.join(ARTEFACTOS_DIR, "modelo_visual.weights.h5")
VIS_CLASSES_PATH = os.path.join(ARTEFACTOS_DIR, "clases_visuales.json")
FORZAR_REENTRENAR = os.environ.get("REENTRENAR", "0") == "1"


def preparar_nltk():
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


preparar_nltk()

# ---------------------------------------------------------
# 1. BASE DE CONOCIMIENTO SINTÉTICA (CYCLE PLAN)
# ---------------------------------------------------------
DB_CYCLE_PLAN = {
    "programas": {
        "bronco": {"headcount": 45, "region": "Norteamérica", "motor": "3.5L V6 TwinTurbo"},
        "mach-e": {"headcount": 38, "region": "Norteamérica/Europa", "motor": "Eléctrico"},
        "f-150": {"headcount": 62, "region": "Norteamérica", "motor": "5.0L V8 / Coyote"},
        "explorer": {"headcount": 29, "region": "Global", "motor": "3.0L V6"},
    },
    "core": {
        "cad": 24,
        "calidad": 18,
        "atributos": 12,
    },
    "piezas": {
        "p-101": {
            "clase_visual": "llantas",
            "nombre": "Llantas",
            "budget_personas": 8,
        },
        "p-102": {
            "clase_visual": "modulo_bateria",
            "nombre": "Módulo Batería",
            "budget_personas": 14,
        },
        "p-105": {
            "clase_visual": "suspension_trasera",
            "nombre": "Suspensión",
            "budget_personas": 6,
        },
    },
}

mapa_visual_a_pieza = {
    v["clase_visual"]: k for k, v in DB_CYCLE_PLAN["piezas"].items()
}

# ---------------------------------------------------------
# 2. DATASET TEXTUAL Y PREPROCESAMIENTO NLP
# ---------------------------------------------------------
dataset_texto = [
    # saludo
    ("hola buenos dias", "saludo"),
    ("que tal asistente", "saludo"),
    ("buenas tardes equipo", "saludo"),
    ("hola necesito ayuda", "saludo"),
    ("saludos buen dia", "saludo"),
    ("hola como estas", "saludo"),
    ("buenas noches", "saludo"),
    ("que onda asistente", "saludo"),
    ("iniciar consulta", "saludo"),
    ("hola me puedes apoyar", "saludo"),
    # consultar_headcount_programa
    ("cuanta gente hay en bronco", "consultar_headcount_programa"),
    ("headcount asignado a mach e", "consultar_headcount_programa"),
    ("cuantos ingenieros tiene f 150", "consultar_headcount_programa"),
    ("personal en el programa explorer", "consultar_headcount_programa"),
    ("dame el headcount de bronco", "consultar_headcount_programa"),
    ("total de personas en mach e", "consultar_headcount_programa"),
    ("plantilla de ingenieria f 150", "consultar_headcount_programa"),
    ("cuantos recursos tiene explorer", "consultar_headcount_programa"),
    ("gente trabajando en bronco", "consultar_headcount_programa"),
    ("numero de personas para f 150", "consultar_headcount_programa"),
    # consultar_core
    ("cuanta gente es de cad en core", "consultar_core"),
    ("ingenieros transversales de calidad", "consultar_core"),
    ("personal de atributos en core", "consultar_core"),
    ("cuantos especialistas tiene cad", "consultar_core"),
    ("equipo core de calidad", "consultar_core"),
    ("headcount del area de atributos", "consultar_core"),
    ("dame el personal de cad", "consultar_core"),
    ("gente de soporte core calidad", "consultar_core"),
    ("cuantos ingenieros hay en atributos", "consultar_core"),
    ("recursos asignados a core cad", "consultar_core"),
    # consultar_budget_pieza
    ("budget de la pieza p 102", "consultar_budget_pieza"),
    ("cuanto presupuesto tiene p 101", "consultar_budget_pieza"),
    ("personas asignadas a la pieza p 105", "consultar_budget_pieza"),
    ("dame el budget de esta pieza", "consultar_budget_pieza"),
    ("cuanta gente requiere este componente", "consultar_budget_pieza"),
    ("presupuesto de ingenieria para p 102", "consultar_budget_pieza"),
    ("headcount por codigo de parte p 101", "consultar_budget_pieza"),
    ("cuantas personas tiene el modulo de bateria", "consultar_budget_pieza"),
    ("budget de las llantas", "consultar_budget_pieza"),
    ("revisar presupuesto de la imagen adjunta", "consultar_budget_pieza"),
    # despedida
    ("muchas gracias adios", "despedida"),
    ("hasta luego", "despedida"),
    ("eso es todo gracias", "despedida"),
    ("nos vemos excelente dia", "despedida"),
    ("gracias por la informacion", "despedida"),
    ("listo muchas gracias", "despedida"),
    ("adios buen dia", "despedida"),
    ("termino mi consulta gracias", "despedida"),
    ("perfecto hasta pronto", "despedida"),
    ("salir del sistema", "despedida"),
]

stemmer = SnowballStemmer("spanish")
stop_words = set(stopwords.words("spanish")) - {"de", "en", "para"}


def preprocesar_texto(texto: str) -> str:
    texto = (texto or "").lower()
    texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    tokens = word_tokenize(texto, language="spanish")
    stems = [stemmer.stem(t) for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(stems)


os.makedirs(ARTEFACTOS_DIR, exist_ok=True)

if not FORZAR_REENTRENAR and os.path.exists(NLP_MODEL_PATH):
    paquete_nlp = joblib.load(NLP_MODEL_PATH)
    vectorizador = paquete_nlp["vectorizador"]
    modelo_svm = paquete_nlp["modelo_svm"]
    print("Modelo NLP cargado desde disco (artefactos/modelo_nlp.joblib).")
else:
    df_nlp = pd.DataFrame(dataset_texto, columns=["texto", "intencion"])
    df_nlp["texto_limpio"] = df_nlp["texto"].apply(preprocesar_texto)

    X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
        df_nlp["texto_limpio"],
        df_nlp["intencion"],
        test_size=0.20,
        random_state=42,
        stratify=df_nlp["intencion"],
    )

    vectorizador = TfidfVectorizer(ngram_range=(1, 2))
    X_train_vec = vectorizador.fit_transform(X_train_t)
    X_test_vec = vectorizador.transform(X_test_t)

    modelo_svm = SVC(kernel="linear", probability=True, random_state=42)
    modelo_svm.fit(X_train_vec, y_train_t)

    y_pred_t = modelo_svm.predict(X_test_vec)
    print("=== MÉTRICAS CLASIFICADOR TEXTUAL (TF-IDF + SVM) ===")
    print(f"Accuracy Textual: {accuracy_score(y_test_t, y_pred_t):.2%}")
    print(classification_report(y_test_t, y_pred_t, zero_division=0))

    joblib.dump({"vectorizador": vectorizador, "modelo_svm": modelo_svm}, NLP_MODEL_PATH)
    print("Modelo NLP guardado en artefactos/modelo_nlp.joblib.")

# ---------------------------------------------------------
# 3. DATASET VISUAL Y MODELO CNN (RESNET50)
# ---------------------------------------------------------
IMG_SIZE = (224, 224)
DATASET_PATH = os.environ.get(
    "DATASET_PIEZAS_PATH",
    r"C:\Users\mendo\OneDrive\Escritorio\Maestria TecMilenio\Aplicaciones con IA\Proyecto Final\DATASET_PIEZAS_PATH",
)


def construir_modelo_visual(num_clases: int):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
    ])

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_clases, activation="softmax")(x)

    modelo = models.Model(inputs, outputs)
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def preparar_dataset_respaldo(base_dir=None, n_por_clase=18):
    if base_dir is None:
        base_dir = os.path.join(BASE_DIR, "dataset_piezas_demo")
    os.makedirs(base_dir, exist_ok=True)
    estilos = {
        "llantas": ((70, 90, 110), "rectangle"),
        "modulo_bateria": ((45, 130, 85), "bars"),
        "suspension_trasera": ((160, 85, 50), "coil"),
    }
    rng = np.random.default_rng(42)
    for clase, (color, figura) in estilos.items():
        c_dir = os.path.join(base_dir, clase)
        os.makedirs(c_dir, exist_ok=True)
        for i in range(n_por_clase):
            img = Image.new("RGB", IMG_SIZE, (235, 238, 242))
            draw = ImageDraw.Draw(img)
            dx = int(rng.integers(-12, 13))
            dy = int(rng.integers(-12, 13))
            if figura == "rectangle":
                draw.rectangle([45 + dx, 65 + dy, 179 + dx, 159 + dy], outline=color, width=8)
                draw.line([45 + dx, 112 + dy, 179 + dx, 112 + dy], fill=color, width=5)
            elif figura == "bars":
                draw.rectangle([40 + dx, 55 + dy, 184 + dx, 169 + dy], outline=color, width=6)
                for b in range(3):
                    x0 = 58 + b * 40 + dx
                    draw.rectangle([x0, 75 + dy, x0 + 24, 149 + dy], fill=color)
            elif figura == "coil":
                for s in range(4):
                    y0 = 50 + s * 32 + dy
                    draw.ellipse([70 + dx, y0, 154 + dx, y0 + 24], outline=color, width=6)
            img.save(os.path.join(c_dir, f"{clase}_{i:02d}.png"))
    return base_dir


if (
    not FORZAR_REENTRENAR
    and os.path.exists(VIS_WEIGHTS_PATH)
    and os.path.exists(VIS_CLASSES_PATH)
):
    with open(VIS_CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASES_VISUALES = json.load(f)
    modelo_visual = construir_modelo_visual(len(CLASES_VISUALES))
    modelo_visual.load_weights(VIS_WEIGHTS_PATH)
    # Warm-up rápido para compilar el grafo antes de la primera petición
    _dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    _ = modelo_visual(_dummy, training=False)
    print(f"Modelo visual cargado desde disco ({VIS_WEIGHTS_PATH}). Clases: {CLASES_VISUALES}")
else:
    if not os.path.exists(DATASET_PATH):
        print(f"Aviso: '{DATASET_PATH}' no existe. Generando respaldo demo...")
        DATASET_PATH = preparar_dataset_respaldo()

    dataset_completo = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        image_size=IMG_SIZE,
        batch_size=1,
        shuffle=False,
    )

    CLASES_VISUALES = dataset_completo.class_names
    print(f"Clases detectadas en carpetas: {CLASES_VISUALES}")

    X_list, y_list = [], []
    for img, label in dataset_completo:
        X_list.append(img[0].numpy())
        y_list.append(label[0].numpy())

    X_vis = np.array(X_list)
    y_vis = np.array(y_list)

    X_train_v, X_temp_v, y_train_v, y_temp_v = train_test_split(
        X_vis, y_vis, test_size=0.36, random_state=42, stratify=y_vis
    )
    X_val_v, X_test_v, y_val_v, y_test_v = train_test_split(
        X_temp_v, y_temp_v, test_size=0.55, random_state=42, stratify=y_temp_v
    )

    modelo_visual = construir_modelo_visual(len(CLASES_VISUALES))

    print("\nEntrenando clasificador visual ResNet50...")
    modelo_visual.fit(
        X_train_v,
        y_train_v,
        validation_data=(X_val_v, y_val_v),
        epochs=6,
        batch_size=16,
        verbose=1,
    )

    y_pred_probs = modelo_visual.predict(X_test_v, verbose=0)
    y_pred_v = np.argmax(y_pred_probs, axis=1)
    acc_v = accuracy_score(y_test_v, y_pred_v)
    prec_v, rec_v, f1_v, _ = precision_recall_fscore_support(
        y_test_v, y_pred_v, average="weighted", zero_division=0
    )
    cm_v = confusion_matrix(y_test_v, y_pred_v)

    print("\n=== MÉTRICAS CLASIFICADOR VISUAL (RESNET50) ===")
    print(f"Accuracy:  {acc_v:.2%}")
    print(f"Precision: {prec_v:.2%}")
    print(f"Recall:    {rec_v:.2%}")
    print(f"F1-Score:  {f1_v:.2%}")
    print("Matriz de Confusión:\n", cm_v)

    modelo_visual.save_weights(VIS_WEIGHTS_PATH)
    with open(VIS_CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(CLASES_VISUALES, f, ensure_ascii=False, indent=2)
    print(f"Pesos visuales guardados en {VIS_WEIGHTS_PATH}.")

# ---------------------------------------------------------
# 4. AGENTE HÍBRIDO Y API REST (FLASK)
# ---------------------------------------------------------
class AgenteHibridoCyclePlan:
    def __init__(self, umbral_nlp=0.35, umbral_vision=0.50):
        self.umbral_nlp = umbral_nlp
        self.umbral_vision = umbral_vision
        self.clases_visuales = CLASES_VISUALES
        self.mapa_visual_a_pieza = mapa_visual_a_pieza

    def _normalizar_simple(self, texto: str) -> str:
        t = unicodedata.normalize("NFD", (texto or "").lower()).encode("ascii", "ignore").decode("utf-8")
        return re.sub(r"[^a-z0-9\s-]", " ", t)

    def extraer_entidades(self, mensaje: str) -> dict:
        t = self._normalizar_simple(mensaje)
        t_compacto = t.replace("-", "").replace(" ", "")
        entidades = {}

        for prog in DB_CYCLE_PLAN["programas"]:
            if prog in t or prog.replace("-", "") in t_compacto:
                entidades["programa"] = prog
                break

        for area in DB_CYCLE_PLAN["core"]:
            if re.search(rf"\b{re.escape(area)}\b", t):
                entidades["equipo"] = area
                break

        match_pieza = re.search(r"\bp[\s-]?(\d{3})\b", t)
        if match_pieza:
            entidades["pieza"] = f"p-{match_pieza.group(1)}"

        return entidades

    def predecir_intencion(self, mensaje: str):
        limpio = preprocesar_texto(mensaje)
        if not limpio.strip():
            return "desconocida", 0.0
        probs = modelo_svm.predict_proba(vectorizador.transform([limpio]))[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        intencion = str(modelo_svm.classes_[idx]) if conf >= self.umbral_nlp else "desconocida"
        return intencion, conf

    def clasificar_imagen(self, img_bytes: bytes) -> dict:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE)
        arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0).astype(np.float32)
        probs = modelo_visual(arr, training=False).numpy()[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        clase = self.clases_visuales[idx]
        cod = self.mapa_visual_a_pieza.get(clase)
        p_info = DB_CYCLE_PLAN["piezas"].get(cod, {})
        return {
            "clase_visual": clase,
            "confianza": conf,
            "baja_confianza": conf < self.umbral_vision,
            "codigo_pieza": cod,
            "nombre_pieza": p_info.get("nombre", clase),
            "budget_personas": p_info.get("budget_personas"),
        }

    def actuar(self, mensaje: str, img_bytes: bytes = None) -> dict:
        entidades = self.extraer_entidades(mensaje)
        intencion, conf_nlp = self.predecir_intencion(mensaje)
        vis_res = None

        if img_bytes is not None:
            vis_res = self.clasificar_imagen(img_bytes)
            if vis_res.get("codigo_pieza") and "pieza" not in entidades:
                entidades["pieza"] = vis_res["codigo_pieza"]
            if intencion == "desconocida":
                intencion = "consultar_budget_pieza"

        if intencion == "saludo":
            respuesta, accion = (
                "¡Hola! Soy el **Cycle Plan Assistant**. Puedo ayudarte con headcount por programa "
                "(Bronco, Mach-E, F-150, Explorer), áreas Core (CAD, Calidad, Atributos) o "
                "presupuesto por código o foto de pieza (P-101, P-102, P-105).",
                "responder_saludo",
            )
        elif intencion == "despedida":
            respuesta, accion = "Consulta finalizada. ¡Excelente jornada en tu Cycle Plan!", "responder_despedida"
        elif intencion == "consultar_headcount_programa":
            prog = entidades.get("programa")
            if prog:
                d = DB_CYCLE_PLAN["programas"][prog]
                respuesta, accion = (
                    f"El programa **{prog.upper()}** tiene **{d['headcount']} ingenieros** "
                    f"asignados (Región: {d['region']} | Motor: {d['motor']}).",
                    "consultar_db_programa",
                )
            else:
                respuesta, accion = (
                    "Indícame qué programa deseas consultar: **Bronco, Mach-E, F-150 o Explorer**.",
                    "solicitar_programa",
                )
        elif intencion == "consultar_core":
            eq = entidades.get("equipo")
            if eq:
                respuesta, accion = (
                    f"El equipo Core de **{eq.upper()}** cuenta con "
                    f"**{DB_CYCLE_PLAN['core'][eq]} especialistas transversales**.",
                    "consultar_db_core",
                )
            else:
                respuesta, accion = (
                    "Especifica qué área Core buscas: **CAD, Calidad o Atributos**.",
                    "solicitar_core",
                )
        elif intencion == "consultar_budget_pieza":
            cod = entidades.get("pieza")
            if cod and cod in DB_CYCLE_PLAN["piezas"]:
                p = DB_CYCLE_PLAN["piezas"][cod]
                prefijo = ""
                if vis_res:
                    alerta = " *(confianza moderada)*" if vis_res["baja_confianza"] else ""
                    prefijo = f"[Visión: **{vis_res['nombre_pieza']}** ({vis_res['confianza']:.1%}){alerta}] "
                respuesta, accion = (
                    f"{prefijo}La pieza **{p['nombre']} ({cod.upper()})** tiene un budget "
                    f"de **{p['budget_personas']} personas** en el Cycle Plan.",
                    "consultar_db_pieza",
                )
            else:
                respuesta, accion = (
                    "Indica un código de pieza (**P-101, P-102, P-105**) o adjunta una imagen del componente.",
                    "solicitar_pieza_o_imagen",
                )
        else:
            respuesta, accion = (
                "No identifiqué con claridad tu consulta. Puedo apoyarte con headcount por programa, "
                "equipos Core (CAD, Calidad, Atributos) o budget de piezas.",
                "fallback",
            )

        return {
            "respuesta": respuesta,
            "intencion": intencion,
            "confianza_nlp": round(conf_nlp, 4),
            "entidades": entidades,
            "vision": vis_res,
            "accion_agente": accion,
        }


agente = AgenteHibridoCyclePlan()
app = Flask(__name__)

METRICS = {
    "total_requests": 0,
    "error_count": 0,
    "fallback_count": 0,
    "vision_requests": 0,
    "total_latency_ms": 0.0,
    "intents": {},
}


@app.get("/health")
def health():
    return jsonify({"status": "ok", "nlp_ready": True, "vision_ready": True}), 200


@app.get("/metrics")
def metrics():
    total = METRICS["total_requests"]
    avg_ms = (METRICS["total_latency_ms"] / total) if total > 0 else 0.0
    return jsonify({
        "total_requests": total,
        "error_count": METRICS["error_count"],
        "fallback_count": METRICS["fallback_count"],
        "vision_requests": METRICS["vision_requests"],
        "avg_latency_ms": round(avg_ms, 2),
        "intents": METRICS["intents"],
    }), 200


@app.post("/predict")
def predict():
    t0 = time.perf_counter()
    METRICS["total_requests"] += 1
    try:
        mensaje = (request.form.get("mensaje") or "").strip()
        archivo = request.files.get("imagen")
        img_bytes = None

        if archivo and archivo.filename:
            img_bytes = archivo.read()
            if len(img_bytes) > 5 * 1024 * 1024:
                METRICS["error_count"] += 1
                return jsonify({"error": "La imagen excede 5 MB."}), 400
            METRICS["vision_requests"] += 1

        if not mensaje and img_bytes is None:
            METRICS["error_count"] += 1
            return jsonify({"error": "Envía texto o una imagen."}), 400

        resultado = agente.actuar(mensaje=mensaje, img_bytes=img_bytes)
        intent = resultado["intencion"]
        METRICS["intents"][intent] = METRICS["intents"].get(intent, 0) + 1
        if intent == "desconocida":
            METRICS["fallback_count"] += 1

        dt_ms = (time.perf_counter() - t0) * 1000.0
        METRICS["total_latency_ms"] += dt_ms
        resultado["latency_ms"] = round(dt_ms, 2)

        logger.info("intent=%s accion=%s dt=%.1fms", intent, resultado["accion_agente"], dt_ms)
        return jsonify(resultado), 200
    except Exception as e:
        METRICS["error_count"] += 1
        logger.exception("Error en /predict")
        return jsonify({"error": str(e)}), 500


def iniciar_api(host="0.0.0.0", port=5000):
    app.run(host=host, port=port, use_reloader=False)


if __name__ == "__main__":
    threading.Thread(target=iniciar_api, daemon=True).start()
    time.sleep(1)
    print("API Flask activa en http://127.0.0.1:5000")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nAPI detenida.")