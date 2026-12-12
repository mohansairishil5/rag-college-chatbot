import tomllib
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent
SECRETS_PATH = BASE_DIR / ".streamlit" / "secrets.toml"

with open(SECRETS_PATH, "rb") as file:
    secrets = tomllib.load(file)

api_key = secrets["GEMINI_API_KEY"]

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Reply exactly: Gemini connection successful.",
    config={
        "temperature": 0,
        "max_output_tokens": 30
    }
)

print("Gemini API connection successful!")
print("Model response:", response.text)