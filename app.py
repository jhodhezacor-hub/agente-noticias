import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="Agente de Noticias Financieras", page_icon="📰")
st.title("📰 Agente de Noticias Financieras")

# 1. Leer la API Key (desde Streamlit Secrets en la nube o ingresada en la barra lateral)
try:
    api_key = st.secrets["GOOGLE_API_KEY"]
except Exception:
    api_key = None
with st.sidebar:
    st.header("Configuración")
    if not api_key:
        api_key = st.text_input("Google API Key", type="password")
    
    st.divider()
    st.header("Boletines Semanales")
    archivos_pdf = st.file_uploader(
        "Sube los PDFs de noticias", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    procesar = st.button("Procesar documentos")

# 2. Función para procesar los PDFs y crear el índice de búsqueda (RAG)
def procesar_pdfs(pdfs, key):
    texto_completo = ""
    for pdf in pdfs:
        lector = PdfReader(pdf)
        for pagina in lector.pages:
            texto = pagina.extract_text()
            if texto:
                texto_completo += f"\n--- Fuente: {pdf.name} ---\n" + texto

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    fragmentos = splitter.split_text(texto_completo)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", 
        google_api_key=key
    )
    vectorstore = FAISS.from_texts(fragmentos, embedding=embeddings)
    return vectorstore

# Inicializar estado de sesión
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

if procesar:
    if not api_key:
        st.sidebar.error("Ingresa tu Google API Key primero.")
    elif not archivos_pdf:
        st.sidebar.warning("Sube al menos un archivo PDF.")
    else:
        with st.spinner("Leyendo e indexando boletines..."):
            st.session_state.vectorstore = procesar_pdfs(archivos_pdf, api_key)
        st.sidebar.success(f"¡Listo! {len(archivos_pdf)} PDF(s) procesados.")

# 3. Mostrar historial de chat
for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 4. Caja de preguntas
if pregunta := st.chat_input("Ej. ¿Qué emisiones de bonos hubo esta semana?"):
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    if st.session_state.vectorstore is None:
        respuesta = "Por favor, sube y procesa al menos un PDF en la barra lateral primero."
    else:
        with st.chat_message("assistant"):
            with st.spinner("Analizando boletines..."):
                docs = st.session_state.vectorstore.similarity_search(pregunta, k=6)
                contexto = "\n\n".join([d.page_content for d in docs])

                prompt = f"""Eres un analista de noticias financieras (fintechs, crédito, emisión de bonos, mercado de valores, SBS y AFP).
Responde en español de forma clara y ejecutiva, usando ÚNICAMENTE la siguiente información extraída de los boletines.
Si el dato no aparece en el contexto, responde: "No encontré esa información en los boletines cargados".

Contexto:
{contexto}

Pregunta del usuario: {pregunta}"""

                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash", 
                    google_api_key=api_key,
                    temperature=0.2
                )
                respuesta = llm.invoke(prompt).content
                st.markdown(respuesta)

    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})