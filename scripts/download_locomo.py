"""Download LoCoMo (locomo10.json) into data/raw/."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

if __name__ == "__main__":
    out = Path("data/raw/locomo10.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
