import streamlit as st
from pathlib import Path

from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from src.config import CONTEXT_DIR
from src.extractive_qa_pipeline import build_extractive_qa_pipeline
from src.indexing_pipeline import build_document_pipeline, build_document_pipeline_v2
from src.retrieval_pipeline import build_retrieval_pipeline

### Ollama Config
# OLLAMA_MODEL = "deepseek-r1:8b"
# OLLAMA_URL = "http://localhost:11434"

st.header("OpositaRAG")
st.subheader("V0 - Consulta de PDFs")

st.info("Inicializando Document Store e indexando documentos...")
document_store = InMemoryDocumentStore()
# document_store = QdrantDocumentStore(
#     path="./opositaDB",
#     index="DocumentosLegales",
#     embedding_dim=768, # Mismo valor que el modelo de embedding
#     recreate_index=False
# )

pipeline = build_document_pipeline_v2(document_store)

pdf_files = [str(p) for p in Path(CONTEXT_DIR).glob("*.pdf")]
pipeline.run({"sources": pdf_files})

choice = st.selectbox("Select operation mode:", ["QA Extraction", "Retrieval Augmented Generation (RAG)"])

if choice[0]:

    query = st.text_area(label="Tu pregunta aquí")

    extractive_qa_pipeline = build_extractive_qa_pipeline(document_store)

    response = extractive_qa_pipeline.run(
        data={"embedder": {"text": query},
              "retriever": {"top_k": 3},
              "reader": {"query": query, "top_k": 2}}
    )

    st.write(response)

elif choice[1]:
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

    # for i, d in enumerate(docs):
    #     st.markdown(f"### Documento {i}")
    #     st.write("Score:", d.score)
    #     st.write("Meta:", d.meta)
    #     st.markdown("**Contenido completo:**")
    #     st.text(d.content)