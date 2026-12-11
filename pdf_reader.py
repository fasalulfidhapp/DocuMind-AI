
from pypdf import PdfReader

# 1. Load the PDF document
pdf_path = "data/sample.pdf"

reader = PdfReader(pdf_path)

# 2. Extract text from all pages
text = ""

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    text += page_text + "\n"

# 3. Display extracted text
print("PDF loaded successfully!")

print("Total pages:", len(reader.pages))

print("\nExtracted PDF Content:\n")
print(text)

# 4. Save extracted text
with open("extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(text)

print("\nText saved to extracted_text.txt")