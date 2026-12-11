
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Read extracted text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 3. Split the text
chunks = text_splitter.split_text(text)

# 4. Display the results
print("Text successfully split!")

print("Total number of chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk)