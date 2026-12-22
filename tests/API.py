import os
import time

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

key = os.getenv("GOOGLE_API_KEY")
print("Key loaded:", bool(key), "| Starts with:", key[:6] if key else "NONE")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    google_api_key=key,
    timeout=30,
)

t0 = time.time()
try:
    res = llm.invoke("Say hello in 3 words.")
    print(f"✅ نجح فـ {time.time() - t0:.2f}s:", res.content)
except Exception as e:
    print(f"❌ فشل فـ {time.time() - t0:.2f}s:", type(e).__name__, e)
