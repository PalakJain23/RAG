import streamlit as st
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    "ISLP_website"
)

st.title("📚 Machine learning RAG Chatbot")

question = st.text_input(
    "Ask a question about Machine Learning"
)

if st.button("Ask"):

    results = collection.query(
        query_texts=[question],
        n_results=4
    )

    context = "\n\n".join(
        results["documents"][0]
    )

    prompt = f"""
    Use the context to answer.

    Context:
    {context}

    Question:
    {question}
    """

    model = genai.GenerativeModel(
        "gemini-2.5-flash"
    )

    response = model.generate_content(prompt)

    st.subheader("Answer")
    st.write(response.text)