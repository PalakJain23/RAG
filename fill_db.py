from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

DATA_PATH = "data"
CHROMA_PATH = "chroma_db"

# Load PDF
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

print("Pages Loaded:", len(raw_documents))

# Check extracted text
for i in range(min(3, len(raw_documents))):
    print(f"\n--- PAGE {i+1} ---")
    print("Characters:", len(raw_documents[i].page_content))
    print(repr(raw_documents[i].page_content[:300]))

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(raw_documents)

print("\nChunks Created:", len(chunks))

if len(chunks) == 0:
    print("\n❌ No chunks created.")
    print("PDF text extraction failed.")
    exit()

# Connect to ChromaDB
client = chromadb.PersistentClient(path=CHROMA_PATH)

# Use SAME collection name as ask.py
collection = client.get_or_create_collection(
    name="ISLP_website",
    metadata={"hnsw:space": "cosine"}
)
# Clear old data
existing = collection.count()

if existing > 0:
    ids_to_delete = collection.get()["ids"]
    collection.delete(ids=ids_to_delete)
    print(f"Deleted {existing} old chunks")

documents = []
metadatas = []
ids = []

for i, chunk in enumerate(chunks):
    documents.append(chunk.page_content)
    metadatas.append(chunk.metadata)
    ids.append(f"id_{i}")

batch_size = 100

for i in range(0, len(documents), batch_size):
    collection.upsert(
        documents=documents[i:i+batch_size],
        metadatas=metadatas[i:i+batch_size],
        ids=ids[i:i+batch_size]
    )

    print(
        f"Stored {min(i+batch_size, len(documents))}/{len(documents)} chunks"
    )

print(f"\n✅ Stored {len(documents)} chunks successfully!")
print("Collection Count:", collection.count())

print("Pages Loaded:", len(raw_documents))
print("Chunks Created:", len(chunks))