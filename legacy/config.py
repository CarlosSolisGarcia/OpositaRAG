import os

SRC_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(SRC_PATH, "data")
CONTEXT_DIR = os.path.join(DATA_PATH, "context")
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
