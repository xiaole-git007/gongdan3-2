import os
import threading
import urllib.request
import time
import webbrowser
from pathlib import Path
import uvicorn

url = "http://127.0.0.1:8326/"


def ready():
    try:
        with urllib.request.urlopen(url + "api/report", timeout=1) as r:
            return b'"comparison"' in r.read()
    except OSError:
        return False


def browse():
    for _ in range(60):
        if ready():
            webbrowser.open(url)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    if ready():
        webbrowser.open(url)
    else:
        threading.Thread(target=browse, daemon=True).start()
        uvicorn.run("src.api:app", host="127.0.0.1", port=8326)

