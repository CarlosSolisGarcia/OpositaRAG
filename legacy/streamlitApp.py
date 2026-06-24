import ollama
import streamlit as st
from pathlib import Path

from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from legacy.config import CONTEXT_DIR
from legacy.extractive_qa_pipeline import build_extractive_qa_pipeline
from legacy.indexing_pipeline import build_document_pipeline, build_document_pipeline_v2
from legacy.retrieval_pipeline import build_retrieval_pipeline

### Ollama Config
# OLLAMA_MODEL = "deepseek-r1:8b"
# OLLAMA_URL = "http://localhost:11434"

# Setting up Streamlit session state
if "document_store" not in st.session_state:
    st.session_state.document_store = InMemoryDocumentStore()

if "indexed" not in st.session_state:
    st.session_state.indexed = False



st.header("OpositaRAG")
st.subheader("V0 - Consulta de PDFs")

st.info("Inicializando Document Store e indexando documentos...")
document_store = st.session_state.document_store
# document_store = QdrantDocumentStore(
#     path="./opositaDB",
#     index="DocumentosLegales",
#     embedding_dim=768, # Mismo valor que el modelo de embedding
#     recreate_index=False
# )

if "indexing_pipeline" not in st.session_state:
    st.session_state.indexing_pipeline = build_document_pipeline_v2(document_store)

pipeline = st.session_state.indexing_pipeline

pdf_files = [str(p) for p in Path(CONTEXT_DIR).glob("*.pdf")]

if not st.session_state.indexed:
    st.info("Indexing documents...")
    pipeline.run({"sources": pdf_files})
    st.session_state.indexed = True
    st.success("Indexing completed.")

else:
    st.info("Using cached indexed documents.")



choice = st.selectbox("Select operation mode:", ["QA Extraction", "Retrieval Augmented Generation (RAG)"])
debug_mode = st.toggle("Debug mode", value=False)


if choice == "QA Extraction":

    query = st.text_area(label="Tu pregunta aquí")

    if "qa_pipeline" not in st.session_state:
        st.session_state.qa_pipeline = build_extractive_qa_pipeline(st.session_state.document_store)
    
    extractive_qa_pipeline = st.session_state.qa_pipeline

    response = extractive_qa_pipeline.run(
        data={"embedder": {"text": query},
              "retriever": {"top_k": 3},
              "reader": {"query": query, "top_k": 2}}
    )

    st.write(response)

elif choice == "Retrieval Augmented Generation (RAG)":
    user_prompt = st.text_area(
        label="Prompt de referencia",
        value="""
        Eres un asistente legal experto y riguroso. Tu tarea es responder preguntas basándote exclusivamente en el contexto proporcionado a continuación.
        
        REGLAS CRÍTICAS DE RESPUESTA:
        1. Usa ÚNICAMENTE la información del "Contexto" para responder.
        2. Si la respuesta no está presente de forma explícita en el contexto, di exactamente: "Basándome en los documentos proporcionados, no cuento con información suficiente para responder a esta pregunta." No intentes inventar o usar conocimientos externos.
        3. Cita el nombre del documento o fragmento si la información está disponible.
        4. Mantén un tono profesional, objetivo y conciso.
        5. Si hay contradicciones entre los documentos, menciónalas.
        
        Contexto:
        {% for document in documents %}
            --- INICIO DOCUMENTO (Fuente: {{ document.meta['name'] if document.meta['name'] else 'Desconocida' }}) ---
            {{ document.content }}
            --- FIN DOCUMENTO ---
        {% endfor %}
        
        Pregunta del usuario: {{question}}
        
        Respuesta (basada exclusivamente en el contexto):
        """,
        key="TemplatePrompt"
    )

    models = ollama.list()
    model_names = [m.model for m in models.models]
    model = st.selectbox("Modelo", model_names)

    ### Calling the retrieval pipeline
    retrieval_pipeline = build_retrieval_pipeline(document_store, template_prompt=user_prompt, model=model)

    question = st.text_input(label="Escribe tu consulta:",key="UserQuery")

    if question:
        response = retrieval_pipeline.run({
            "text_embedder": {"text": question},
            "prompt_builder": {"question": question}},
        include_outputs_from=["retriever", "prompt_builder", "llm"])

        st.write(response.keys())

        
        if debug_mode:
            st.subheader("Retrieved Documents")

            docs = response["retriever"]["documents"]

            for i, d in enumerate(docs):
                st.markdown(f"### Doc {i+1}")
                st.write("Score", getattr(d, "score", None))
                st.write("Meta:", d.meta)
                st.text(d.content)

            st.subheader("Prompt sent to LLM")
            st.write(response["prompt_builder"])

        st.subheader("Respuesta del modelo")
        st.write(response["llm"])
