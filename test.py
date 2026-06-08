import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection("ISLP_website")

print("Count =", collection.count())

results = collection.query(
    query_texts=["machine learning"],
    n_results=2
)

print(results["documents"][0][0][:300])