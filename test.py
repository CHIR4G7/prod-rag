import time

from app.security import PIIRedactor,OutputValidator
from app.cache import ResponseCache

redactor = PIIRedactor()
val = OutputValidator()

samples = [
    "Hi, I'm Priya. You can reach me at priya.sharma@example.com or 98765 43210.",
    "My alternate number is +91 87654 32109, and office landline is 011-23456789.",
    "Card details: 4111 1111 1111 1111, SSN 123-45-6789.",
    "Server key AKIAABCDEFGHIJKLMNOP, Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456",
    "No sensitive info in this sentence at all.",
]

# for text in samples:
#     found = val.validate(text)[0]
#     # cleaned = redactor.redact(text)
#     print(f"Original : {text}")
#     print(f"Detected : {found}")
#     # print(f"Redacted : {cleaned}")
#     print("-" * 60)

print("\n=== ResponseCache ===")

cache = ResponseCache(ttl_seconds=2)

# 1. miss on an empty cache
print("get (empty)      :", cache.get("What is a RAG pipeline?"))

# 2. set then hit
cache.set("What is a RAG pipeline?", "A RAG pipeline retrieves context before generating.")
print("get (after set)  :", cache.get("What is a RAG pipeline?"))

# 3. key normalisation - different case/whitespace should still hit
print("get (case/space) :", cache.get("  WHAT IS A RAG PIPELINE?  "))

# 4. different query should miss
print("get (other query):", cache.get("What is chunking?"))

# 5. ttl expiry
print("waiting for ttl to expire...")
time.sleep(2.1)
print("get (after ttl)  :", cache.get("What is a RAG pipeline?"))

print("stats            :", cache.stats)
