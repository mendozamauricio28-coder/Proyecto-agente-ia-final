import io
import json
import os
import re
import time
import unicodedata

import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

st.set_page_config(page_title="Cycle Plan Assistant", page_icon="🚗", layout="wide")
st.title("Cycle Plan Assistant — Agente Multimodal")
st.caption("NLP (TF-IDF + SVM) + Visión (ResNet50) + Agente Híbrido")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTEFACTOS_DIR = os.path.join(BASE_DIR, "artefactos")
NLP_MODEL_PATH = os.path.join(ARTEFACTOS_DIR, "modelo_nlp.joblib")
VIS_WEIGHTS_PATH = os.path.join(ARTEFACTOS_DIR, "modelo_visual.weights.h5")
VIS_CLASSES_PATH = os.path.join(ARTEFACTOS_DIR, "clases_visuales.json")
IMG_SIZE = (224, 224)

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
        "p-101": {"clase_visual": "llantas", "nombre": "Llantas", "budget_personas": 8},
        "p-102": {"clase_visual": "modulo_bateria", "nombre": "Módulo Batería", "budget_personas": 14},
        "p-105": {"clase_visual": "suspension_trasera", "nombre": "Suspensión", "budget_personas": 6},
    },
}

MAPA_VISUAL_A_PIEZA = {v["clase_visual"]: k for k, v in DB_CYCLE_PLAN["piezas"].items()}

DATASET_TEXTO = [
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


@st.cache_resource
def preparar_nlp_herramientas():
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    stemmer = SnowballStemmer("spanish")
    stop_words = set(stopwords.words("spanish")) - {"de", "en", "para"}
    return stemmer, stop_words


def preprocesar_texto(texto: str, stemmer, stop_words) -> str:
    t = unicodedata.normalize("NFD", (texto or "").lower()).encode("ascii", "ignore").decode("utf-8")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    tokens = word_tokenize(t, language="spanish")
    stems = [stemmer.stem(tok) for tok in tokens if tok not in stop_words and len(tok) > 1]
    return " ".join(stems)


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


def generar_dataset_demo(base_dir: str, n_por_clase: int = 12) -> str:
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


@st.cache_resource
def cargar_modelos():
    stemmer, stop_words = preparar_nlp_herramientas()
    os.makedirs(ARTEFACTOS_DIR, exist_ok=True)

    if os.path.exists(NLP_MODEL_PATH):
        paquete_nlp = joblib.load(NLP_MODEL_PATH)
        vectorizador = paquete_nlp["vectorizador"]
        modelo_svm = paquete_nlp["modelo_svm"]
    else:
        df_nlp = pd.DataFrame(DATASET_TEXTO, columns=["texto", "intencion"])
        df_nlp["texto_limpio"] = df_nlp["texto"].apply(lambda x: preprocesar_texto(x, stemmer, stop_words))
        X_train, _, y_train, _ = train_test_split(
            df_nlp["texto_limpio"],
            df_nlp["intencion"],
            test_size=0.20,
            random_state=42,
            stratify=df_nlp["intencion"],
        )
        vectorizador = TfidfVectorizer(ngram_range=(1, 2))
        X_vec = vectorizador.fit_transform(X_train)
        modelo_svm = SVC(kernel="linear", probability=True, random_state=42)
        modelo_svm.fit(X_vec, y_train)
        joblib.dump({"vectorizador": vectorizador, "modelo_svm": modelo_svm}, NLP_MODEL_PATH)

    if os.path.exists(VIS_CLASSES_PATH) and os.path.exists(VIS_WEIGHTS_PATH):
        with open(VIS_CLASSES_PATH, "r", encoding="utf-8") as f:
            clases_visuales = json.load(f)
        modelo_visual = construir_modelo_visual(len(clases_visuales))
        modelo_visual.load_weights(VIS_WEIGHTS_PATH)
    else:
        demo_dir = generar_dataset_demo(os.path.join(BASE_DIR, "dataset_piezas_demo"))
        ds = tf.keras.utils.image_dataset_from_directory(demo_dir, image_size=IMG_SIZE, batch_size=1, shuffle=False)
        clases_visuales = ds.class_names
        X_list, y_list = [], []
        for img, label in ds:
            X_list.append(img[0].numpy())
            y_list.append(label[0].numpy())
        X_vis = np.array(X_list)
        y_vis = np.array(y_list)
        X_train_v, X_val_v, y_train_v, y_val_v = train_test_split(
            X_vis, y_vis, test_size=0.25, random_state=42, stratify=y_vis
        )
        modelo_visual = construir_modelo_visual(len(clases_visuales))
        modelo_visual.fit(X_train_v, y_train_v, validation_data=(X_val_v, y_val_v), epochs=4, batch_size=16, verbose=0)
        modelo_visual.save_weights(VIS_WEIGHTS_PATH)
        with open(VIS_CLASSES_PATH, "w", encoding="utf-8") as f:
            json.dump(clases_visuales, f, ensure_ascii=False, indent=2)

    return vectorizador, modelo_svm, modelo_visual, clases_visuales, stemmer, stop_words


def extraer_entidades(mensaje: str) -> dict:
    t = unicodedata.normalize("NFD", (mensaje or "").lower()).encode("ascii", "ignore").decode("utf-8")
    t = re.sub(r"[^a-z0-9\s-]", " ", t)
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


def responder_consulta(mensaje: str, img_bytes: bytes | None, recursos) -> dict:
    vectorizador, modelo_svm, modelo_visual, clases_visuales, stemmer, stop_words = recursos
    entidades = extraer_entidades(mensaje)

    limpio = preprocesar_texto(mensaje, stemmer, stop_words)
    if limpio.strip():
        probs = modelo_svm.predict_proba(vectorizador.transform([limpio]))[0]
        idx = int(np.argmax(probs))
        conf_nlp = float(probs[idx])
        intencion = str(modelo_svm.classes_[idx]) if conf_nlp >= 0.35 else "desconocida"
    else:
        conf_nlp = 0.0
        intencion = "desconocida"

    vis_res = None
    if img_bytes is not None:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE)
        arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0).astype(np.float32)
        v_probs = modelo_visual(arr, training=False).numpy()[0]
        v_idx = int(np.argmax(v_probs))
        v_conf = float(v_probs[v_idx])
        clase = clases_visuales[v_idx]
        cod = MAPA_VISUAL_A_PIEZA.get(clase)
        p_info = DB_CYCLE_PLAN["piezas"].get(cod, {})
        vis_res = {
            "clase_visual": clase,
            "confianza": v_conf,
            "baja_confianza": v_conf < 0.50,
            "codigo_pieza": cod,
            "nombre_pieza": p_info.get("nombre", clase),
            "budget_personas": p_info.get("budget_personas"),
        }
        if cod and "pieza" not in entidades:
            entidades["pieza"] = cod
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
        "confianza_nlp": conf_nlp,
        "accion_agente": accion,
    }


if "historial" not in st.session_state:
    st.session_state.historial = []
if "stats" not in st.session_state:
    st.session_state.stats = {"total_requests": 0, "total_latency_ms": 0.0}

with st.sidebar:
    st.header("Monitoreo")
    if st.button("🆕 Nuevo chat"):
        st.session_state.historial = []
        st.rerun()

    if st.button("Ver estado y métricas"):
        total = st.session_state.stats["total_requests"]
        avg_ms = (st.session_state.stats["total_latency_ms"] / total) if total > 0 else 0.0
        st.success("Estado: ok")
        st.json({
            "total_requests": total,
            "avg_latency_ms": round(avg_ms, 2),
        })

for turno in st.session_state.historial:
    with st.chat_message(turno["rol"]):
        st.markdown(turno["texto"])
        if turno.get("meta"):
            st.caption(turno["meta"])

imagen_subida = st.file_uploader(
    "Adjuntar imagen de componente (opcional)", type=["png", "jpg", "jpeg", "webp"]
)
prompt = st.chat_input("Escribe tu consulta (ej. 'budget de p 102' o 'cuanta gente hay en bronco')...")

if prompt is not None:
    if not prompt.strip() and imagen_subida is None:
        st.warning("Escribe un mensaje o sube una imagen.")
    else:
        t0 = time.perf_counter()
        img_bytes = imagen_subida.getvalue() if imagen_subida else None
        if img_bytes and len(img_bytes) > 5 * 1024 * 1024:
            st.error("La imagen excede 5 MB.")
        else:
            try:
                recursos = cargar_modelos()
                res = responder_consulta(prompt.strip(), img_bytes, recursos)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                st.session_state.stats["total_requests"] += 1
                st.session_state.stats["total_latency_ms"] += dt_ms

                st.session_state.historial.append({"rol": "user", "texto": prompt.strip() or "(Solo imagen)"})
                st.session_state.historial.append({
                    "rol": "assistant",
                    "texto": res["respuesta"],
                    "meta": (
                        f"Intención: {res['intencion']} ({res['confianza_nlp']:.0%}) | "
                        f"Acción: {res['accion_agente']} | {dt_ms} ms"
                    ),
                })
                st.rerun()
            except Exception as e:
                st.error(f"Error al procesar la consulta: {e}")
