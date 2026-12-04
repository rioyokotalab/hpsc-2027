"""Lecture 14 homework: the keep rule of an autonomous experiment loop.

The loop trains each candidate change once (run 0) and keeps it if its val_bpb is lower than the current best.
Write a rule that keeps a change only when it is really better, at a small extra cost.

decide(run, parent, cand) is called once per candidate:
  run(commit, k) returns val_bpb of run k of that commit (lower is better).
    k = 0 is the run the loop already made: free.
    k = 1, 2, 3 are re-runs with other seeds: each costs one more trial (about 6 GPU-minutes) the first time it is
    asked for, for either commit. k > 3 does not exist.
  parent is the current best commit, cand the candidate.
Return True to keep cand (it becomes the parent of the next candidate), False to discard it.

Check it with:  python check_keep.py my_keep.py
"""


def decide(run, parent, cand):
    return run(cand, 0) < run(parent, 0)          # autoresearch's rule: lower than the best so far
