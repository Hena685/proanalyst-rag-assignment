import os
import requests
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

API_KEY = os.getenv("DEEPINFRA_API_KEY")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "vectorstore",
    embedding_model,
    allow_dangerous_deserialization=True
)


def retrieve(query):
    docs = db.similarity_search(query, k=3)
    return docs


def ask_llm(context, question):

    prompt = f"""
You are an Upwork API Documentation Assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, respond:

"I'm sorry, but the provided documentation does not contain that information."

Context:
{context}

Question:
{question}
"""

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = requests.post(
        "https://api.deepinfra.com/v1/openai/chat/completions",
        headers=headers,
        json=payload
    )

    result = response.json()

    return result["choices"][0]["message"]["content"]


def answer_question(question):

    docs = retrieve(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    answer = ask_llm(
        context,
        question
    )

    return answer, docs
    