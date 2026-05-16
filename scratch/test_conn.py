import requests
import os
import sys

url = "https://api.freemodel.dev/v1"

print(f"Testing connection to {url}")
print(f"Current HTTP_PROXY: {os.environ.get('HTTP_PROXY')}")
print(f"Current HTTPS_PROXY: {os.environ.get('HTTPS_PROXY')}")

try:
    print("\nAttempting connection WITH current environment...")
    r = requests.get(url, timeout=10)
    print(f"Success! Status code: {r.status_code}")
except Exception as e:
    print(f"Failed: {e}")

print("\nAttempting connection WITHOUT proxies (manual clear)...")
os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)

try:
    r = requests.get(url, timeout=10, proxies={'http': None, 'https': None})
    print(f"Success! Status code: {r.status_code}")
except Exception as e:
    print(f"Failed: {e}")
