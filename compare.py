"""Combine both models: side-by-side metrics, failure-mode flags, curated
examples for the report."""
import json, os, csv, collections
import common, jiwer

TAGS = ["whisper-small", "whisper-medium", "whisper-large-v3"]
res = {t: [json.loads(l) for l in open(f"results/{t}.jsonl", encoding="utf-8")] for t in TAGS}
summ = {t: json.load(open(f"results/{t}_summary.json", encoding="utf-8")) for t in TAGS}

# align by id
by_id = collections.defaultdict(dict)
for t in TAGS:
    for r in res[t]:
        by_id[r["id"]][t] = r

print("### Headline metrics\n")
print(f"{'scheme':34s} | " + " | ".join(f"{t:>16}" for t in TAGS))
for scheme in summ[TAGS[0]]["metrics"]:
    cells = []
    for t in TAGS:
        m = summ[t]["metrics"][scheme]
        cells.append(f"W {m['wer']*100:4.1f} C {m['cer']*100:4.1f}")
    print(f"{scheme:34s} | " + " | ".join(f"{c:>16}" for c in cells))

# failure mode: repetition/hallucination (hyp len >> ref len)
print("\n### Repetition / length-explosion (|hyp|/|ref| word ratio > 1.8)\n")
for t in TAGS:
    bad = []
    for r in res[t]:
        nr = len(common.norm_basic(r["ref_norm"]).split())
        nh = len(common.norm_basic(r["hyp"]).split())
        if nr and nh / nr > 1.8:
            bad.append((r["id"], round(nh / nr, 1)))
    print(f"  {t}: {len(bad)} utts", bad[:6])

# curated examples: pick ids that show specific phenomena on large-v3
print("\n### Curated examples (large-v3) by phenomenon\n")
def show(idlist, label):
    print(f"-- {label}")
    for i in idlist:
        r = by_id.get(i, {}).get("whisper-large-v3")
        if not r: continue
        print(f"   id {i}")
        print(f"   REF: {common.norm_basic(r['ref_norm'])[:100]}")
        print(f"   HYP: {common.norm_basic(r['hyp'])[:100]}\n")

# find examples automatically: highest-WER, and ones with kazakh-letter subs
per = []
for r in res["whisper-large-v3"]:
    R = common.norm_basic(r["ref_norm"]); H = common.norm_basic(r["hyp"])
    per.append((jiwer.wer([R], [H]), r["id"]))
per.sort(reverse=True)
show([i for _, i in per[:3]], "worst utterances")
show([i for _, i in per[len(per)//2:len(per)//2+2]], "median utterances")
show([i for _, i in per[-2:]], "best utterances")

# dump a clean 12-row error table (large-v3, spread across WER range) to CSV
per.sort()
picks = [per[0], per[len(per)//4], per[len(per)//2], per[3*len(per)//4], per[-2], per[-1]]
rows = []
for _, i in picks:
    r = by_id[i]["whisper-large-v3"]
    rows.append([i, common.norm_basic(r["ref_norm"]), common.norm_basic(r["hyp"])])
with open("results/curated_examples.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "reference", "hypothesis(large-v3)"]); w.writerows(rows)
print("wrote results/curated_examples.csv")
