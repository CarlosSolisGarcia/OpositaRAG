from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.document_stores.types import DuplicatePolicy

from legacy.config import EMBEDDING_MODEL


def build_document_pipeline(document_store):
    pipeline = Pipeline()

    # Adding components to the Pipeline
    pipeline.add_component("converter", PyPDFToDocument())
    pipeline.add_component("cleaner", DocumentCleaner())
    pipeline.add_component("splitter", DocumentSplitter(split_by="passage"))
    pipeline.add_component("embedder", SentenceTransformersDocumentEmbedder(
        model=EMBEDDING_MODEL,
        prefix="Apuntes de documentos legales en español: "))
    pipeline.add_component("writer", DocumentWriter(document_store, policy=DuplicatePolicy.OVERWRITE))

    # Connecting the dots (pipeline components):
    pipeline.connect("converter", "cleaner")
    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "embedder")
    pipeline.connect("embedder", "writer")

    return pipeline

def build_document_pipeline_v2(document_store):
    """
    Changes in the splitter, now splitting by word
    """
    pipeline = Pipeline()

    # Adding components to the Pipeline
    pipeline.add_component("converter", PyPDFToDocument())
    pipeline.add_component("cleaner", DocumentCleaner())
    pipeline.add_component("splitter", DocumentSplitter(
        split_by="word",
        split_length=300,
        split_overlap=50
    ))
    pipeline.add_component("embedder", SentenceTransformersDocumentEmbedder(
        model=EMBEDDING_MODEL,
        prefix="Apuntes de documentos legales en español: "))
    pipeline.add_component("writer", DocumentWriter(document_store))

    # Connecting the dots (pipeline components):
    pipeline.connect("converter", "cleaner")
    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "embedder")
    pipeline.connect("embedder", "writer")

    return pipeline
