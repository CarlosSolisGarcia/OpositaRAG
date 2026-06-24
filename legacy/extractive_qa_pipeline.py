### Legacy

from haystack import Pipeline
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.readers import ExtractiveReader
from haystack.components.embedders import SentenceTransformersTextEmbedder

from legacy.config import EMBEDDING_MODEL

def build_extractive_qa_pipeline(document_store):
    pipeline = Pipeline()

    retriever = InMemoryEmbeddingRetriever(document_store=document_store)
    embedder = SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL)
    reader = ExtractiveReader(model="dccuchile/bert-base-spanish-wwm-cased")
    reader.warm_up()

    pipeline.add_component(instance=embedder, name="embedder")
    pipeline.add_component(instance=retriever, name="retriever")
    pipeline.add_component(instance=reader, name="reader")

    pipeline.connect("embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "reader.documents")

    return pipeline