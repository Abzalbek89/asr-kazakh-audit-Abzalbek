"""Analyze ASR results: WER/CER under several normalizations, alignment-based
error table, error-type breakdown. Usage: python3 analyze.py results/<tag>.jsonl"""
import sys, os, json, csv, collections
import common
import jiwer

path = sys.argv[1]
tag = os.path.splitext(os.path.basename(path))[0]
recs = [json.loads(l) for l in open(path, encoding="utf-8")]
outdir = os.path.dirname(path)

# Kazakh letters absent from Russian, and their common confusion partner.
KZ_PAIRS = {("ә", "а"), ("ө", "о"), ("ұ", "у"), ("ү", "у"), ("ұ", "ү"),
            ("ғ", "г"), ("қ", "к"), ("ң", "н"), ("і", "и"), ("һ", "х")}
KZ_LETTERS = set("әөұүғқңіһ")


def kz_fold(w):
    return (w.replace("ә", "а").replace("ө", "о").replace("ұ", "у")
             .replace("ү", "у").replace("ғ", "г").replace("қ", "к")
             .replace("ң", "н").replace("і", "и").replace("һ", "х"))


def corpus_metric(refs, hyps, normalizer):
    R = [normalizer(r) for r in refs]
    H = [normalizer(h) for h in hyps]
    wer = jiwer.wer(R, H)
    cer = jiwer.cer(R, H)
    return wer, cer


refs = [r["ref_norm"] for r in recs]
hyps = [r["hyp"] for r in recs]

print(f"=== {tag}: {len(recs)} utts, {sum(r['dur_s'] for r in recs)/60:.2f} min ===")

# ---- headline metrics under escalating normalization --------------------
schemes = {
    "basic (lower+depunct)": common.norm_basic,
    "+ homoglyph fold (Latin→Cyr)": common.norm_homoglyph,
    "+ Kazakh-letter fold (ә→а …)": lambda s: kz_fold(common.norm_homoglyph(s)),
}
metric_rows = []
for name, fn in schemes.items():
    wer, cer = corpus_metric(refs, hyps, fn)
    metric_rows.append((name, wer, cer))
    print(f"  {name:34s}  WER={wer*100:5.1f}%  CER={cer*100:5.1f}%")

# ---- per-utterance + alignment-based error extraction -------------------
sub_pairs = collections.Counter()
ins_words = collections.Counter()
del_words = collections.Counter()
type_counts = collections.Counter()
per_utt = []

def classify_sub(ref_w, hyp_w):
    if common.norm_homoglyph(ref_w) == common.norm_homoglyph(hyp_w):
        return "homoglyph/script"
    # differ only by kazakh-specific letters?
    if kz_fold(ref_w) == kz_fold(hyp_w) and (set(ref_w) & KZ_LETTERS or set(hyp_w) & KZ_LETTERS):
        return "kazakh-letter"
    # agglutination: same stem, different ending
    n = min(len(ref_w), len(hyp_w))
    common_pref = 0
    for i in range(n):
        if ref_w[i] == hyp_w[i]:
            common_pref += 1
        else:
            break
    if common_pref >= 4 and common_pref >= 0.6 * max(len(ref_w), len(hyp_w)):
        return "suffix/agglutination"
    if hyp_w.isdigit() or ref_w.isdigit():
        return "number-format"
    return "lexical-other"

for r in recs:
    R = common.norm_basic(r["ref_norm"])
    H = common.norm_basic(r["hyp"])
    out = jiwer.process_words([R], [H])
    u_wer = out.wer
    for chunk in out.alignments[0]:
        rws = out.references[0][chunk.ref_start_idx:chunk.ref_end_idx]
        hws = out.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx]
        if chunk.type == "substitute":
            for rw, hw in zip(rws, hws):
                sub_pairs[(rw, hw)] += 1
                type_counts[classify_sub(rw, hw)] += 1
        elif chunk.type == "insert":
            for hw in hws:
                ins_words[hw] += 1
                type_counts["insertion"] += 1
        elif chunk.type == "delete":
            for rw in rws:
                del_words[rw] += 1
                type_counts["deletion"] += 1
    per_utt.append({"id": r["id"], "dur_s": round(r["dur_s"], 1),
                    "wer": round(u_wer, 3), "ref": R, "hyp": H})

# ---- write error table CSV ---------------------------------------------
per_utt.sort(key=lambda x: -x["wer"])
with open(os.path.join(outdir, f"{tag}_errors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "dur_s", "wer", "reference", "hypothesis"])
    for u in per_utt:
        w.writerow([u["id"], u["dur_s"], u["wer"], u["ref"], u["hyp"]])

total_err = sum(type_counts.values())
print(f"\n  total word-level errors: {total_err}")
print("  error-type breakdown:")
for t, c in type_counts.most_common():
    print(f"    {t:22s} {c:5d}  {c/total_err*100:5.1f}%")

print("\n  top substitution pairs (ref -> hyp):")
for (rw, hw), c in sub_pairs.most_common(15):
    print(f"    {c:3d}  {rw!r:>18} -> {hw!r}")
print("\n  top insertions:", [w for w, _ in ins_words.most_common(8)])
print("  top deletions :", [w for w, _ in del_words.most_common(8)])

# save summary json
summary = {"tag": tag, "n_utts": len(recs),
           "minutes": sum(r['dur_s'] for r in recs)/60,
           "metrics": {n: {"wer": we, "cer": ce} for n, we, ce in metric_rows},
           "type_counts": dict(type_counts),
           "top_subs": [[f"{a}->{b}", c] for (a, b), c in sub_pairs.most_common(25)]}
json.dump(summary, open(os.path.join(outdir, f"{tag}_summary.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n  wrote {tag}_errors.csv and {tag}_summary.json")
