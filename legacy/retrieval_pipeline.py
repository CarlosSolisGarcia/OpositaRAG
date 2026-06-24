from haystack.components.builders import PromptBuilder
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.retrievers import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage

from haystack_integrations.components.generators.ollama import OllamaChatGenerator, OllamaGenerator

from legacy.config import EMBEDDING_MODEL
from haystack import Pipeline

def build_retrieval_pipeline(document_store, template_prompt, model):
    text_embedder = SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL)
    retriever = InMemoryEmbeddingRetriever(document_store=document_store)
    prompt_builder = PromptBuilder(template_prompt)
    chat_generator = OllamaGenerator(
        model=model
    )

    query_prompt = [ChatMessage.from_user(template_prompt)]

    pipeline = Pipeline()
    pipeline.add_component("text_embedder", text_embedder)
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("prompt_builder", prompt_builder)
    pipeline.add_component("llm", chat_generator)

    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever", "prompt_builder")
    pipeline.connect("prompt_builder.prompt", "llm.prompt")

    return pipeline