
from sentence_transformers import SentenceTransformer

# 1. Read the extracted text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Split the text into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)

# 3. Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 4. Convert chunks into embeddings
embeddings = model.encode(chunks)

# 5. Display results
print("Embeddings generated successfully!")
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst chunk:")
print(chunks[0])

print("\nFirst chunk embedding:")
print(embeddings[0][:10])