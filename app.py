import requests
import streamlit as st
from pypdf import PdfReader
from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="Agente de Noticias Financieras", page_icon="📰", layout="wide")

# 1. Cargar secretos de Streamlit Cloud
try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
    PINECONE_INDEX = st.secrets.get("PINECONE_INDEX", "vibrant-willow")
    APP_PASSWORD = st.secrets.get("APP_PASSWORD", "equipo2026")
    ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", "admin2026")
except Exception:
    st.error("Faltan configurar las claves en Streamlit Secrets.")
    st.stop()

# 2. Control de acceso al chat
if "autenticado" not in st.session_state:
    st.session_state.autenticado = False

if not st.session_state.autenticado:
    st.title("🔒 Acceso al Agente de Noticias Financieras")
    pwd = st.text_input("Ingresa la contraseña del equipo:", type="password")
    if st.button("Ingresar"):
        if pwd == APP_PASSWORD or pwd == ADMIN_PASSWORD:
            st.session_state.autenticado = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# 3. Obtener el Host de Pinecone limpio
@st.cache_resource
def obtener_host_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    host = pc.describe_index(PINECONE_INDEX).host
    return host.replace("https://", "").replace("http://", "").strip("/")

PINECONE_HOST = obtener_host_pinecone()
HEADERS_PINECONE = {
    "Api-Key": PINECONE_API_KEY,
    "Content-Type": "application/json",
    "X-Pinecone-API-Version": "2026-07"
}

# 4. Barra lateral: Carga de PDFs solo para Administrador
with st.sidebar:
    st.header("📰 Panel de Control")
    st.caption(f"Conectado a Pinecone: `{PINECONE_INDEX}`")

    if st.button("Limpiar conversación"):
        st.session_state.mensajes = []
        st.rerun()

    st.divider()
    with st.expander("🔐 Modo Administrador (Subir PDFs)"):
        admin_input = st.text_input("Clave de administrador", type="password")
        if admin_input == ADMIN_PASSWORD:
            archivos_pdf = st.file_uploader(
                "Sube los nuevos boletines semanales",
                type=["pdf"],
                accept_multiple_files=True
            )
            if st.button("Guardar en base de datos"):
                if not archivos_pdf:
                    st.warning("Selecciona al menos un PDF.")
                else:
                    with st.spinner("Extrayendo texto y guardando en Pinecone..."):
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000,
                            chunk_overlap=200
                        )
                        documentos = []
                        for pdf in archivos_pdf:
                            lector = PdfReader(pdf)
                            for num_pag, pagina in enumerate(lector.pages, start=1):
                                texto = pagina.extract_text()
                                if texto and texto.strip():
                                    fragmentos = splitter.split_text(texto)
                                    for i, frag in enumerate(fragmentos, start=1):
                                        documentos.append({
                                            "_id": f"{pdf.name}-p{num_pag}-c{i}",
                                            "text": frag,
                                            "source": pdf.name,
                                            "page": num_pag
                                        })

                        url_upsert = f"https://{PINECONE_HOST}/namespaces/__default__/documents/upsert"
                        for i in range(0, len(documentos), 90):
                            resp_up = requests.post(
                                url_upsert,
                                headers=HEADERS_PINECONE,
                                json={"documents": documentos[i:i+90]}
                            )
                            if not resp_up.ok:
                                st.error(f"Error al subir ({resp_up.status_code}): {resp_up.text}")
                                st.stop()

                    st.success(f"¡Listo! {len(archivos_pdf)} PDF(s) guardados permanentemente.")
        elif admin_input:
            st.error("Clave de administrador incorrecta.")

# 5. Interfaz principal del Chat
st.title("📰 Agente de Noticias Financieras")
st.caption("Consulta sobre fintechs, financiamiento, crédito, emisión de bonos, mercado de valores, SBS y AFP.")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if pregunta := st.chat_input("Ej. ¿Qué noticias hubo sobre BBVA o financiamiento?"):
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        with st.spinner("Buscando en el historial de boletines..."):
            url_search = f"https://{PINECONE_HOST}/namespaces/__default__/documents/search"
            payload = {
                "score_by": [
                    {
                        "type": "query_string",
                        "query": pregunta
                    }
                ],
                "top_k": 8,
                "include_fields": ["text", "source", "page"]
            }

            resp = requests.post(url_search, headers=HEADERS_PINECONE, json=payload)
            if not resp.ok:
                st.error(f"Error de Pinecone ({resp.status_code}): {resp.text}")
                st.stop()

            resultados = resp.json()
            hits = resultados.get("matches", [])


            if not hits:
                respuesta = "No encontré información relacionada en los boletines cargados."
            else:
                contexto = ""
                fuentes_unicas = set()
                for hit in hits:
                    campos = hit.get("fields", hit)
                    texto = campos.get("text", "")
                    archivo = campos.get("source", "Desconocido")
                    pagina = campos.get("page", "")
                    etiqueta_fuente = f"- **{archivo}**" + (f" (Pág. {pagina})" if pagina else "")
                    fuentes_unicas.add(etiqueta_fuente)
                    contexto += f"\n[Fuente: {archivo}]\n{texto}\n"

                prompt = f"""Eres un analista senior de noticias financieras (fintechs, financiamiento, crédito, emisión de bonos, mercado de valores, SBS y AFP).
Responde en español de forma clara, ejecutiva y directa, usando ÚNICAMENTE la información del contexto proporcionado.
Si la información no aparece en el contexto, responde exactamente: "No encontré esa información en los boletines cargados".

Contexto:
{contexto}

Pregunta del usuario: {pregunta}"""

                llm = ChatGoogleGenerativeAI(
                    model="gemini-flash-latest",
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.2
                )
                                contenido = llm.invoke(prompt).content
                if isinstance(contenido, list):
                    respuesta_llm = "".join(
                        bloque.get("text", "") if isinstance(bloque, dict) else str(bloque)
                        for bloque in contenido
                    )
                else:
                    respuesta_llm = str(contenido)

                bloque_fuentes = "\n\n---\n**Fuentes consultadas:**\n" + "\n".join(sorted(fuentes_unicas))
                respuesta = respuesta_llm + bloque_fuentes


            st.markdown(respuesta)

    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
