
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Read extracted text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

# 3. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 4. Generate embeddings
embeddings = model.encode(chunks)

# 5. Convert embeddings into FAISS format
embeddings = np.array(embeddings).astype("float32")

# 6. Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# 7. Store embeddings
index.add(embeddings)

# 8. Save FAISS index
faiss.write_index(index, "document_index.faiss")

print("FAISS vector store created successfully!")
print("Total vectors stored:", index.ntotal)
