"""Fetch the FLEURS kk_kz test split as a single parquet file.

We download the parquet directly (not via datasets.load_dataset) because in
datasets 4.x the script-based FLEURS loader hangs when ffmpeg is absent. The
parquet embeds the audio as bytes, decoded later with soundfile (no ffmpeg).
"""
import os, certifi
for _k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
    os.environ.setdefault(_k, certifi.where())  # Python 3.14 has no default certs
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import hf_hub_download

DEST = os.path.join(os.path.dirname(__file__), "data")
FILENAME = "parquet-data/kk_kz/test-00000-of-00001.parquet"

if __name__ == "__main__":
    print(f">> downloading {FILENAME} (~860 MB) ...", flush=True)
    p = hf_hub_download(repo_id="google/fleurs", repo_type="dataset",
                        filename=FILENAME, local_dir=DEST)
    print(f">> saved: {p} ({os.path.getsize(p)/1e6:.0f} MB)")
