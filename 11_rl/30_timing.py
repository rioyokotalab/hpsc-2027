# Hands-on (any computer, no GPU): a timing model of the RL loop from a per-step log
#   python 30_timing.py sync.jsonl          (your job; log_example.jsonl is the class run's 200 steps)
# 1. It prints where one synchronous step spends its time.
# 2. Fill in overlapped(): the time of one step if the next batch were generated WHILE the learner trains.
# 3. Try: what if generation were twice as fast (another node, or shorter answers)? Which phase limits then?
# 4. Compare with the measured step: python 30_timing.py async.jsonl  (generation overlapped with training)
import json, sys


def overlapped(gen, train, copy):
    """Seconds per step if generation of the next batch runs at the same time as training (perfect overlap)."""
    return gen + train + copy          # TODO: this is the synchronous time; replace it


def main():
    log = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "log_example.jsonl")]
    steps = [x for x in log if x["event"] == "step"]
    n = len(steps)
    gen = sum(x["t_gen"] for x in steps) / n
    train = sum(x["t_train"] for x in steps) / n
    copy = sum(x["t_sync"] + x["t_reward"] for x in steps) / n
    sync = gen + train + copy
    print(f"{n} steps: generate {gen:.2f} s, train {train:.2f} s, copy + reward {copy:.2f} s, step {sync:.2f} s")
    for speed in (1, 2):
        t = overlapped(gen / speed, train, copy)
        s = gen / speed + train + copy
        print(f"generation {speed}x as fast: synchronous {s:.2f} s, overlapped {t:.2f} s, gain {s / t:.2f}x")
    meas = [x["t_step"] for x in steps[:-1]]     # the last step generates no next batch
    print(f"measured step (mean t_step): {sum(meas) / len(meas):.2f} s")
    occ = sum(x["len_mean"] / x["len_max"] for x in steps) / n
    print(f"mean answer length / longest answer: {occ:.2f} (average share of the batch still generating)")


if __name__ == "__main__":
    main()
