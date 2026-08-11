import os
from google import genai

key = os.environ.get("GEMINI_API_KEY", "")
print("key present:", bool(key), "| length:", len(key))

client = genai.Client(api_key=key)
try:
    r = client.models.generate_content(model="gemini-2.5-flash", contents="Say OK")
    print("OK ->", r.text)
except Exception as e:
    print("ERROR:", type(e).__name__)
    print(e)

print("\n--- models available to this key ---")
try:
    for m in client.models.list():
        print(m.name)
except Exception as e:
    print("list failed:", e)