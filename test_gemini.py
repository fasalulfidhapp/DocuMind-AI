
import os
from dotenv import load_dotenv
from google import genai

# 1. Load API key from .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# 2. Check whether API key is available
if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# 3. Connect to Gemini
client = genai.Client(api_key=api_key)

# 4. Send a test question
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain Artificial Intelligence in three simple sentences."
)

# 5. Display Gemini's answer
print("\nGemini Response:")
print(response.text)
