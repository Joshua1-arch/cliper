import requests
import os

urls = ["https://api.freemodel.dev/v1", "https://api.freemodel.dev"]

for url in urls:
    print(f"\nTesting {url}")
    try:
        r = requests.get(url, timeout=5)
        print(f"Success! Status code: {r.status_code}")
    except Exception as e:
        print(f"Failed: {e}")
