"""Lecture 13 homework checker:  python check_resume.py my_resume.py

1. Runs your program twice without interruption: both runs must agree bit for bit (otherwise nothing can be compared).
2. Runs it again and kills it (SIGKILL, like a node failure) after steps 37, 130 and 291, restarting it each time
   from its checkpoint directory, and lets the last start finish.
3. Every step's loss and the final weights must have the same bits as the uninterrupted run; each restart must
   continue from a checkpoint (not from step 0) and the model must learn (final loss below 1.9).
4. Checks that each step prints its batch's first documents and crops, that the order changes between epochs and
   the crops vary, and that a restart reaches its first step about as fast as a fresh start (no recomputation).
5. Kills it eight times at a random moment while it saves a checkpoint every step: it must still restart.
"""
import json, os, random, shutil, signal, subprocess, sys, tempfile, time

prog = sys.argv[1] if len(sys.argv) > 1 else "my_resume.py"
STEPS, KILLS, SAVE_KILLS = 400, [37, 130, 291], int(os.environ.get("SAVE_KILLS", 8))


def run(d, kill_at=None, extra=()):
    """Run prog with --dir d; return (start step, {step: bits}, final line). Kill it after step kill_at."""
    pr = subprocess.Popen([sys.executable, prog, "--dir", d, "--steps", str(STEPS), *extra],
                          stdout=subprocess.PIPE, text=True, start_new_session=True)
    start, bits, final, first_t, t0 = None, {}, None, None, time.time()
    killed = False
    for line in pr.stdout:  # after the kill, the lines already written are still read
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "start" in r: start = r["start"]
        if "step" in r:
            bits[r["step"]] = (r["bits"], r["loss"], r.get("docs"), r.get("crops"))
            if r["step"] == min(bits): first_t = time.time() - t0
        if "done" in r: final = r
        if not killed and kill_at is not None and r.get("step") == kill_at:
            os.killpg(pr.pid, signal.SIGKILL); killed = True  # the program and its data-loader workers
    pr.wait()
    return start, bits, final, first_t


def snapshot(d):
    try:
        return {e.name: (e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(d)}
    except OSError:
        return {}


def kill_during_write(d):
    """Return as soon as a file in d starts to change (a checkpoint is being written), plus 0-5 ms; at most 3 s."""
    s0, t0 = snapshot(d), time.time()
    while time.time() - t0 < 3:
        if snapshot(d) != s0:
            time.sleep(random.uniform(0, 0.005)); return
        time.sleep(0.0005)


def fail(msg):
    print("FAIL:", msg); sys.exit(1)


tmp = tempfile.mkdtemp(dir=os.environ.get("T4TMPDIR", "."), prefix="check_resume_")
try:
    _, ref, fin, lat = run(os.path.join(tmp, "a"))
    _, ref2, fin2, _ = run(os.path.join(tmp, "b"))
    if fin is None or len(ref) != STEPS: fail("the uninterrupted run did not finish %d steps" % STEPS)
    if fin["param_bits"] != fin2["param_bits"] or ref != ref2:
        d = min([s for s in ref if ref[s] != ref2.get(s)] or [STEPS])
        fail("two uninterrupted runs differ (first at step %d): the run itself is not reproducible" % d)
    if ref[STEPS][1] > 1.9: fail("final loss %.3f: the model does not learn" % ref[STEPS][1])
    per_epoch = 4000 // 64
    if None in (ref[1][2], ref[1][3]): fail("each step must print the first documents and crops of its batch")
    if ref[1][2] == ref[per_epoch + 1][2]: fail("the document order does not change between epochs")
    if len(set(ref[1][3])) == 1 and len(set(ref[2][3])) == 1: fail("the crops are not random")
    seen, recrop = {}, False  # a document seen in two epochs should get a different crop at least once
    for s in range(1, STEPS + 1):
        for doc, crop in zip(ref[s][2], ref[s][3]):
            if doc in seen and seen[doc] != crop: recrop = True
            seen[doc] = crop
    if not recrop: fail("each document always gets the same crop: crops must be random in every epoch")
    t_step = (fin.get("s") or 0) / STEPS
    d, got = os.path.join(tmp, "c"), {}
    for k in KILLS + [None]:
        start, bits, fin3, lat3 = run(d, k)
        if k != KILLS[0] and not start: fail("restart began at step 0: it did not continue from a checkpoint")
        if k != KILLS[0] and lat3 > lat + max(1.0, 0.5 * start * t_step):  # recomputation takes seconds
            fail("the first step after the restart at %d took %.1f s (uninterrupted run: %.1f s): steps before the "
                 "checkpoint were recomputed" % (start, lat3, lat))
        got.update(bits)
        print(json.dumps({"killed_after": k, "restarted_at": start, "steps_run": len(bits)}))
    bad = [s for s in range(1, STEPS + 1) if got.get(s) != ref[s]]
    if bad:
        s = bad[0]
        fail("step %d differs from the uninterrupted run (loss %s vs %s); %d of %d steps differ"
             % (s, got.get(s, (None, None))[1], ref[s][1], len(bad), STEPS))
    if fin3 is None or fin3["param_bits"] != fin["param_bits"]: fail("final weights differ")
    # a kill while the checkpoint is being written: save every step, kill at a random moment, restart
    for i in range(SAVE_KILLS):
        d2 = os.path.join(tmp, "s%d" % i)
        pr = subprocess.Popen([sys.executable, prog, "--dir", d2, "--steps", str(STEPS), "--save_every", "1"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        for line in pr.stdout:
            if '"step": 20,' in line: break
        kill_during_write(d2)
        os.killpg(pr.pid, signal.SIGKILL); pr.wait()
        r = subprocess.run([sys.executable, prog, "--dir", d2, "--steps", "1"], capture_output=True, text=True)
        if r.returncode != 0:
            fail("after a kill during saving, the program cannot restart (%s): write the checkpoint atomically"
                 % (r.stderr.strip().splitlines() or [""])[-1][:120])
        st = [json.loads(l)["start"] for l in r.stdout.splitlines() if l.startswith('{"start"')]
        if not st or st[0] < 19:
            fail("after a kill during saving, the restart began at step %s, not at the last complete checkpoint "
                 "(step 19 or later): write the checkpoint atomically" % (st[0] if st else "?"))
    print("PASS: every step and the final weights are bit-identical to the uninterrupted run, "
          "and a kill during saving leaves a usable checkpoint")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
