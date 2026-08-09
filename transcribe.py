"""Transcribe FLEURS kk subset with a Whisper model. Saves JSONL of ref/hyp.
Usage: python3 transcribe.py <hf_model_id> [minutes]
"""
import sys, os, json, time
import common  # sets SSL env
import torch
from transformers import pipeline

MODEL = sys.argv[1] if len(sys.argv) > 1 else "openai/whisper-small"
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device == "mps" else torch.float32
print(f">> model={MODEL} device={device} dtype={dtype} target={MINUTES}min", flush=True)

utts, total = common.load_utterances(limit_minutes=MINUTES)
print(f">> {len(utts)} utterances, {total/60:.2f} min audio", flush=True)

asr = pipeline("automatic-speech-recognition", model=MODEL,
               torch_dtype=dtype, device=device)

gen_kwargs = {"language": "kazakh", "task": "transcribe", "num_beams": 1}

out_dir = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(out_dir, exist_ok=True)
tag = MODEL.split("/")[-1]
out_path = os.path.join(out_dir, f"{tag}.jsonl")

t0 = time.time()
with open(out_path, "w") as f:
    for i, u in enumerate(utts):
        s = time.time()
        r = asr({"array": u["wav"], "sampling_rate": u["sr"]},
                generate_kwargs=gen_kwargs)
        hyp = r["text"].strip()
        rec = {"id": u["id"], "ref_raw": u["ref_raw"], "ref_norm": u["ref_norm"],
               "hyp": hyp, "dur_s": u["dur_s"], "infer_s": time.time() - s,
               "gender": u["gender"]}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i < 3 or i % 10 == 0:
            print(f"[{i:3d}] {u['dur_s']:5.1f}s  REF: {u['ref_norm'][:60]}", flush=True)
            print(f"       {'':5s}  HYP: {hyp[:60]}", flush=True)

elapsed = time.time() - t0
print(f">> DONE {len(utts)} utts in {elapsed:.1f}s | RTF={elapsed/total:.3f} "
      f"| saved {out_path}", flush=True)
