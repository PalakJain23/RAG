import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

# Gemini API Key
genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ChromaDB
client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    "ISLP_website"
)

# Question
user_query = input("\nAsk a question:\n\n")

# Retrieve context
results = collection.query(
    query_texts=[user_query],
    n_results=4
)

context = "\n\n".join(
    results["documents"][0]
)

print("\n===== CONTEXT =====\n")
print(context[:1000])

prompt = f"""
You are a helpful tutor.

Use the provided context to answer the question.

If the context contains information that is closely related to the question,
use it to answer in your own words.

Only say:
"I don't know based on the provided document."

when the context contains no relevant information.

Context:
{context}

Question:
{user_query}
"""

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

response = model.generate_content(prompt)

print("\n" + "="*60)
print("ANSWER")
print("="*60)
print(response.text)