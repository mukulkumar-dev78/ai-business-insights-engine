"""Download the raw public datasets (not stored in git) and build the processed tables.

    python scripts/download_data.py

Sources & licences:
- Olist Brazilian E-Commerce Public Dataset (CC BY-NC-SA 4.0), original on Kaggle
  (olistbr/brazilian-ecommerce); fetched from a public GitHub mirror whose row counts
  match the Kaggle release (the reviews file is the earlier 100k-row version).
- UCI Online Retail II (CC BY 4.0), https://archive.ics.uci.edu/dataset/502/online+retail+ii
"""
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLIST = "https://raw.githubusercontent.com/spdrio/Brazilian-E-Commerce-Public-Dataset-by-Olist/master/files/"
OLIST_FILES = [f"olist_{t}_dataset.csv" for t in
               ["customers", "order_items", "order_payments", "order_reviews", "orders", "products", "sellers"]] \
              + ["product_category_name_translation.csv"]
UCI = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", dest.name)
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    for f in OLIST_FILES:
        fetch(OLIST + f, ROOT / "data" / "raw" / "olist" / f)
    uci_dir = ROOT / "data" / "raw" / "uci"
    fetch(UCI, uci_dir / "online_retail_ii.zip")
    parquet = uci_dir / "retail.parquet"
    if not parquet.exists():
        import pandas as pd
        with zipfile.ZipFile(uci_dir / "online_retail_ii.zip") as z:
            z.extractall(uci_dir)
        print("converting Excel to parquet (takes a few minutes)...")
        sheets = pd.read_excel(uci_dir / "online_retail_II.xlsx", sheet_name=None,
                               dtype={"Invoice": str, "StockCode": str})
        df = pd.concat(sheets.values(), ignore_index=True)
        for c in ["Description", "Country"]:
            df[c] = df[c].astype("string")
        df.to_parquet(parquet)
    for script in ["prepare_olist.py", "prepare_uci.py"]:
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True)


if __name__ == "__main__":
    main()
