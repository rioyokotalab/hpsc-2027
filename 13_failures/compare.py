"""Compare two runs of train.py printed with --every 1:  python compare.py a.jsonl b.jsonl
Prints the first step at which the weights differ, the first step at which the loss differs, and the final weights."""
import json, sys

def load(f):
    rows = [json.loads(l) for l in open(f) if l.startswith("{")]
    return {r["step"]: r for r in rows if "loss" in r}, next((r for r in rows if "done" in r), {})

(a, fa), (b, fb) = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
w = [s for s in common if a[s]["w"] != b[s]["w"]]
l = [s for s in common if a[s]["bits"] != b[s]["bits"]]
print(json.dumps({"steps": [common[0], common[-1]], "weights_first_differ": w[0] if w else None,
                  "loss_first_differ": l[0] if l else None, "loss_steps_differ": len(l),
                  "max_loss_diff": max(abs(a[s]["loss"] - b[s]["loss"]) for s in common),
                  "final_weights_equal": fa.get("param_bits") == fb.get("param_bits")}))
