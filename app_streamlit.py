import requests
import streamlit as st

API_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="Cycle Plan Assistant", page_icon="🚗", layout="wide")
st.title("Cycle Plan Assistant — Agente Multimodal")
st.caption("NLP (TF-IDF + SVM) + Visión (ResNet50) + Agente Híbrido + API Flask")

if "historial" not in st.session_state:
    st.session_state.historial = []

with st.sidebar:
    st.header("Monitoreo")
    if st.button("🆕 Nuevo chat"):
        st.session_state.historial = []
        st.rerun()

    if st.button("Actualizar /health y /metrics"):
        try:
            h = requests.get(f"{API_URL}/health", timeout=5).json()
            m = requests.get(f"{API_URL}/metrics", timeout=5).json()
            st.success(f"Estado: {h.get('status')}")
            st.json(m)
        except Exception as e:
            st.error(f"Error consultando API: {e}")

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
        files = (
            {"imagen": (imagen_subida.name, imagen_subida.getvalue(), imagen_subida.type or "image/png")}
            if imagen_subida
            else None
        )
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                data={"mensaje": prompt.strip()},
                files=files,
                timeout=120,
            ).json()
            st.session_state.historial.append({"rol": "user", "texto": prompt.strip() or "(Solo imagen)"})
            st.session_state.historial.append({
                "rol": "assistant",
                "texto": resp.get("respuesta", resp.get("error", "Error desconocido")),
                "meta": (
                    f"Intención: {resp.get('intencion')} ({resp.get('confianza_nlp', 0):.0%}) | "
                    f"Acción: {resp.get('accion_agente')} | {resp.get('latency_ms', 0)} ms"
                ),
            })
            st.rerun()
        except Exception as e:
            st.error(f"Error al comunicar con Flask: {e}")