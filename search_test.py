
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Read PDF text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

# 3. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 4. Load FAISS index
index = faiss.read_index("document_index.faiss")

# 5. Ask a question
question = "What is vulnerability?"

# 6. Convert question into embedding
question_embedding = model.encode([question])
question_embedding = np.array(question_embedding).astype("float32")

# 7. Search for similar chunks
distances, indices = index.search(question_embedding, k=3)

# 8. Display results
print("Question:", question)

print("\nMost relevant PDF content:\n")

for i, idx in enumerate(indices[0]):
    print(f"\nResult {i + 1}:")
    print(chunks[idx])
    print("Distance:", distances[0][i])
