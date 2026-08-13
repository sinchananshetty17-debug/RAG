import time

from groq import Groq

from config import GROQ_API_KEY, MODEL_NAME
from services.vector_db import get_vector_db


class RAGService:

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Please add it to your .env file."
            )

        self.client = Groq(api_key=GROQ_API_KEY)
        self.vector_db = get_vector_db()

    def ask(self, question):

        start_time = time.perf_counter()

        documents = self.vector_db.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        prompt = f"""
You are a helpful question-answering assistant.

Answer the user's question using only the provided context.

If the answer is not present in the context,
say that the information is not available in the document.

Context:
{context}

Question:
{question}

Answer:
"""

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content

        response_time = time.perf_counter() - start_time

        return {
            "answer": answer,
            "response_time": response_time,
            "documents": documents
        }