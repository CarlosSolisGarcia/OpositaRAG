import streamlit as st
from pathlib import Path

from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.config import CONTEXT_DIR
from src.indexing_pipeline import build_document_pipeline
from src.retrieval_pipeline import build_retrieval_pipeline

### Ollama Config
# OLLAMA_MODEL = "deepseek-r1:8b"
# OLLAMA_URL = "http://localhost:11434"

st.header("OpositaRAG")
st.subheader("V0 - Consulta de PDFs")

st.info("Inicializando Document Store e indexando documentos...")
document_store = InMemoryDocumentStore()
pipeline = build_document_pipeline(document_store)

pdf_files = [str(p) for p in Path(CONTEXT_DIR).glob("*.pdf")]
pipeline.run({"sources": pdf_files})

user_prompt = st.text_area(
    label="Prompt de referencia",
    value="""
    Con la siguiente información, responde a la pregunta del usuario.
    Ignora todo tu conocimiento previo. Utiliza solo la información que obtienes en el contexto.
    Si no encuentras la respuesta en el contexto, di que no puedes responder a la pregunta.
    
    Contexto:
    {% for document in documents %}
        {{ document.content }}
    {% endfor %}
    
    Pregunta: {{question}}
    
    Respuesta:
    """,
    key="TemplatePrompt"
)

model = st.selectbox("Modelo", ["llama3", "deepseek-r1:8b"])

### Calling the retrieval pipeline
retrieval_pipeline = build_retrieval_pipeline(document_store, template_prompt=user_prompt, model=model)

question = st.text_input(label="Escribe tu consulta:",key="UserQuery")

response = retrieval_pipeline.run({
    "text_embedder": {"text": question},
    "prompt_builder": {"question": question}},
include_outputs_from=["retriever", "prompt_builder", "llm"])

st.write(response.keys())

st.subheader("Retriever")
st.write(response["retriever"])

st.subheader("PromptBuilder")
st.write(response["prompt_builder"])

st.subheader("Respuesta del modelo")
st.write(response["llm"])
# st.write(response["llm"]["replies"][0])

docs = response["retriever"]["documents"]

for i, d in enumerate(docs):
    st.markdown(f"### Documento {i}")
    st.write("Score:", d.score)
    st.write("Meta:", d.meta)
    st.markdown("**Contenido completo:**")
    st.text(d.content)