import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    PDF_PATH,
    EMBEDDING_MODEL,
    DB_DIRECTORY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


class VectorDB:

    def __init__(self, db):
        self.db = db

    @classmethod
    def load(cls):
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        if os.path.exists(DB_DIRECTORY):
            db = Chroma(
                persist_directory=DB_DIRECTORY,
                embedding_function=embeddings
            )
            return cls(db)

        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(
                f"PDF not found: {PDF_PATH}"
            )

        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        chunks = splitter.split_documents(documents)

        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIRECTORY
        )

        return cls(db)

    def similarity_search(self, query, k=4):
        return self.db.similarity_search(query, k=k)


def get_vector_db():
    return VectorDB.load()