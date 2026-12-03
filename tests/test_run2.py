"""Tests for the rented-box machinery (ops/vast/run2) and the pinned-split merge.  No network, no money:
the vast API is a local mock; guards run as real subprocesses with their poll interval shortened."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN2 = ROOT / "ops" / "vast" / "run2"
sys.path.insert(0, str(RUN2))
sys.path.insert(0, str(ROOT))

import manifest as mf  # noqa: E402
import mk_onstart  # noqa: E402
from scripts import hitq_merge  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# pinned splits
# ---------------------------------------------------------------------------------------------------------------

def rec(i, player, ok=True, split=None):
    return {"id": i, "player": player, "playback_ok": ok, "split": split}


def test_pin_keeps_old_val_test_and_sends_new_players_to_train():
    old = [rec(1, "a", split="train"), rec(2, "b", split="val"), rec(3, "c", split="test"), rec(4, "d", ok=False)]
    new = [rec(1, "a"), rec(2, "b"), rec(3, "c"), rec(4, "d", ok=False), rec(5, "a"), rec(6, "zz"), rec(7, "e", ok=False)]
    info = hitq_merge.pin_splits(new, old)
    assert [t["split"] for t in new] == ["train", "val", "test", None, "train", "train", None]
    assert info["held_out_players"] == 2


def test_pin_refuses_a_new_replay_of_a_held_out_player():
    old = [rec(1, "a", split="train"), rec(2, "b", split="val")]
    new = [rec(1, "a"), rec(2, "b"), rec(3, "b")]            # b is a val player: neither train nor eval is allowed
    with pytest.raises(SystemExit, match="earlier val/test players"):
        hitq_merge.pin_splits(new, old)


def test_pin_refuses_a_merge_that_lost_an_old_eval_replay():
    old = [rec(1, "a", split="train"), rec(2, "b", split="val"), rec(3, "b", split="val")]
    new = [rec(1, "a"), rec(2, "b")]                           # replay 3 failed to convert this time
    with pytest.raises(SystemExit, match="must be reproduced exactly"):
        hitq_merge.pin_splits(new, old)


# ---------------------------------------------------------------------------------------------------------------
# manifest + ack
# ---------------------------------------------------------------------------------------------------------------

def make_tree(tmp: Path):
    (tmp / "compact").mkdir()
    (tmp / "runs" / "ids").mkdir(parents=True)
    (tmp / "compact" / "R1_10.npz").write_bytes(b"x" * 100)
    (tmp / "compact" / "R2_11.tmp.npz").write_bytes(b"partial")          # must be ignored
    (tmp / "runs" / "ids" / "real.pt").write_bytes(b"w" * 50)
    return {"compact": str(tmp / "compact"), "runs": str(tmp / "runs")}


def test_manifest_build_verify_and_corruption(tmp_path):
    dirs = make_tree(tmp_path)
    m = mf.build(dirs, "DONE")
    assert sorted(m["files"]) == ["compact/R1_10.npz", "runs/ids/real.pt"] and m["terminal"]
    assert mf.verify(m, dirs) == []
    (tmp_path / "runs" / "ids" / "real.pt").write_bytes(b"w" * 49)                   # truncated copy
    assert "size runs/ids/real.pt: 49 != 50" in mf.verify(m, dirs)[0]
    (tmp_path / "runs" / "ids" / "real.pt").write_bytes(b"v" * 50)                   # same size, other bytes
    assert mf.verify(m, dirs) == ["hash runs/ids/real.pt"]
    (tmp_path / "compact" / "R1_10.npz").unlink()
    assert "missing compact/R1_10.npz" in mf.verify(m, dirs)


def test_ack_is_bound_to_the_manifest_bytes(tmp_path):
    dirs = make_tree(tmp_path)
    mpath, apath = tmp_path / "MANIFEST.json", tmp_path / "ACK"
    raw = mf.dumps(mf.build(dirs, "DONE"))
    mf.write_atomic(mpath, raw)
    assert not mf.ack_matches(mpath, apath)                                          # no ack yet
    apath.write_text("0" * 64)
    assert not mf.ack_matches(mpath, apath)                                          # an ack for something else
    apath.write_text(mf.manifest_hash(raw) + "\n")
    assert mf.ack_matches(mpath, apath)
    mf.write_atomic(mpath, mf.dumps(mf.build(dirs, "DONE", note="rewritten")))       # a NEW manifest invalidates the ack
    assert not mf.ack_matches(mpath, apath)
    mf.write_atomic(mpath, mf.dumps(mf.build(dirs, "PARTIAL")))                      # non-terminal never matches
    apath.write_text(mf.manifest_hash(mpath.read_bytes()))
    assert not mf.ack_matches(mpath, apath)


# ---------------------------------------------------------------------------------------------------------------
# the guards against a mock vast API
# ---------------------------------------------------------------------------------------------------------------

class Mock:
    def __init__(self, delete_status=200):
        self.calls, self.delete_status = [], delete_status
        outer = self

        class H(BaseHTTPRequestHandler):
            def _do(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode() if n else ""
                outer.calls.append((self.command, self.path, body, self.headers.get("Authorization")))
                st = outer.delete_status if self.command == "DELETE" else 200
                self.send_response(st); self.end_headers(); self.wfile.write(b'{"instances": []}')
            do_GET = do_PUT = do_DELETE = do_POST = _do

            def log_message(self, *a):
                pass
        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def deletes(self):
        return [c for c in self.calls if c[0] == "DELETE"]

    def stops(self):
        return [c for c in self.calls if c[0] == "PUT" and "stopped" in c[2]]

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def mock():
    m = Mock()
    yield m
    m.close()


def env_for(mock, tmp):
    return dict(os.environ, GUARD_API_BASE=mock.url + "/api", GUARD_KEY="instkey", GUARD_ID="777", GUARD_POLL="0.2",
                GUARD_LOG=str(tmp / "guard.log"))


def run_guard(mock, tmp, *args, wait=8.0):
    p = subprocess.Popen([sys.executable, str(RUN2 / "guard2.py"), "run", *args], env=env_for(mock, tmp),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < wait and not mock.deletes():
        time.sleep(0.1)
    p.kill()
    return p.communicate()[0]


def test_hard_deadline_fires_and_uses_the_instance_key(mock, tmp_path):
    out = run_guard(mock, tmp_path, "--hard", str(time.time() + 1.5), "--manifest", str(tmp_path / "M"), "--ack", str(tmp_path / "A"))
    assert mock.deletes(), out
    method, path, _, auth = mock.deletes()[0]
    assert path == "/api/v0/instances/777/" and auth == "Bearer instkey"
    assert "hard deadline" in out and "instkey" not in out                                # the key is never logged


def test_fires_on_a_matching_ack_but_not_before(mock, tmp_path):
    dirs = make_tree(tmp_path)
    mpath, apath = tmp_path / "MANIFEST.json", tmp_path / "ACK"
    raw = mf.dumps(mf.build(dirs, "DONE"))
    mf.write_atomic(mpath, raw)
    p = subprocess.Popen([sys.executable, str(RUN2 / "guard2.py"), "run", "--hard", str(time.time() + 60), "--manifest", str(mpath),
                          "--ack", str(apath), "--ack-wait", "600"], env=env_for(mock, tmp_path),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.0)
    assert not mock.deletes(), "terminal manifest alone (a stale DONE) must not destroy the box"
    apath.write_text("f" * 64)
    time.sleep(1.5)
    assert not mock.deletes(), "an ack for another manifest must not destroy the box"
    apath.write_text(mf.manifest_hash(raw))
    t0 = time.time()
    while time.time() - t0 < 12 and not mock.deletes():
        time.sleep(0.2)
    p.kill()
    out = p.communicate()[0]
    assert mock.deletes() and "acked" in out


def test_partial_manifest_with_an_ack_never_fires(mock, tmp_path):
    dirs = make_tree(tmp_path)
    mpath, apath = tmp_path / "MANIFEST.json", tmp_path / "ACK"
    mf.write_atomic(mpath, mf.dumps(mf.build(dirs, "PARTIAL")))
    apath.write_text(mf.manifest_hash(mpath.read_bytes()))
    out = run_guard(mock, tmp_path, "--hard", str(time.time() + 60), "--manifest", str(mpath), "--ack", str(apath), wait=3.0)
    assert not mock.deletes(), out


def test_ack_wait_bound(mock, tmp_path):
    dirs = make_tree(tmp_path)
    mpath = tmp_path / "MANIFEST.json"
    mf.write_atomic(mpath, mf.dumps(mf.build(dirs, "DONE")))
    out = run_guard(mock, tmp_path, "--hard", str(time.time() + 60), "--manifest", str(mpath), "--ack", str(tmp_path / "A"),
                    "--ack-wait", "1.5")
    assert mock.deletes() and "ack wait exceeded" in out


def test_dead_autopilot_is_finalized_then_graced_then_killed(mock, tmp_path):
    hb, marker = tmp_path / "hb", tmp_path / "finalized"
    hb.write_text("x")
    os.utime(hb, (time.time() - 100, time.time() - 100))                                 # stale: nobody beats it
    fin = f"{sys.executable} -c \"open(r'{marker}', 'w').write('ran')\""
    out = run_guard(mock, tmp_path, "--hard", str(time.time() + 60), "--manifest", str(tmp_path / "M"), "--ack", str(tmp_path / "A"),
                    "--hb", str(hb), "--hb-stale", "1", "--finalize-cmd", fin, "--ack-wait", "2")
    assert marker.read_text() == "ran" and "finalizing" in out
    assert mock.deletes() and "autopilot dead" in out


def test_a_live_heartbeat_does_not_trigger_the_kill(mock, tmp_path):
    hb = tmp_path / "hb"
    hb.write_text("x")
    stop = threading.Event()

    def beat():
        while not stop.is_set():
            os.utime(hb, None); time.sleep(0.2)
    threading.Thread(target=beat, daemon=True).start()
    out = run_guard(mock, tmp_path, "--hard", str(time.time() + 60), "--manifest", str(tmp_path / "M"), "--ack", str(tmp_path / "A"),
                    "--hb", str(hb), "--hb-stale", "1", "--ack-wait", "1", wait=4.0)
    stop.set()
    assert not mock.deletes(), out


def test_delete_refused_falls_back_to_stop():
    m = Mock(delete_status=403)
    try:
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"guardtest{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        p = subprocess.Popen([sys.executable, str(RUN2 / "guard2.py"), "run", "--hard", str(time.time() + 1.0), "--manifest",
                              str(tmp / "M"), "--ack", str(tmp / "A")], env=env_for(m, tmp), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while time.time() - t0 < 40 and not m.stops():
            time.sleep(0.3)
        p.kill(); p.communicate()
        assert len(m.deletes()) >= 3 and m.stops(), "after three refused DELETEs it must STOP the instance"
    finally:
        m.close()


def test_onstart_guard_is_self_contained_and_fires(mock, tmp_path):
    epoch = time.time() + 1.5
    src = mk_onstart.guard_source(epoch)
    compile(src, "hard_guard", "exec")
    assert "console.vast.ai" in src and "/proc/1/environ" in src
    text = mk_onstart.make_onstart(epoch)
    assert text.count(f"EPOCH = {int(epoch)}") == 1                                    # a literal, not a computation
    assert len(text) < 4000, len(text)
    script = tmp_path / "hard_guard.py"
    script.write_text(src.replace("/root/hard_guard.log", str(tmp_path / "hg.log")))
    p = subprocess.Popen([sys.executable, str(script)], env=env_for(mock, tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 10 and not mock.deletes():
        time.sleep(0.1)
    p.kill()
    assert mock.deletes() and mock.deletes()[0][3] == "Bearer instkey"


# ---------------------------------------------------------------------------------------------------------------
# end to end, no network: fake autopilot -> manifest -> courier verifies + acks -> guard2 fires on the ack
# ---------------------------------------------------------------------------------------------------------------

def courier(home: Path, root: Path, *extra):
    env = dict(os.environ, HOME=str(home))
    return subprocess.run([sys.executable, str(RUN2 / "courier.py"), "--local-root", str(root), "--state", str(home / "state.json"),
                           "--once", *extra], env=env, capture_output=True, text=True, timeout=120)


def test_fake_run_end_to_end(mock, tmp_path):
    root, home = tmp_path / "boxroot", tmp_path / "home"
    (root / "run2").mkdir(parents=True)
    home.mkdir()
    (home / "sfe-vast-work").mkdir()
    (home / "state.json").write_text(json.dumps({"instance": 777, "hard_epoch": time.time() + 3600}))
    env = dict(os.environ, RUN2_ROOT=str(root))
    r = subprocess.run([sys.executable, str(RUN2 / "autopilot.py"), "run", "--fake"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    m = json.loads((root / "MANIFEST.json").read_text())
    assert m["terminal"] and m["status"] == "DONE" and m["n_files"] >= 27
    # the box side: guard2 waits (terminal manifest, no ack yet)
    g = subprocess.Popen([sys.executable, str(RUN2 / "guard2.py"), "run", "--hard", str(time.time() + 120), "--manifest", str(root / "MANIFEST.json"),
                          "--ack", str(root / "ACK"), "--ack-wait", "600"], env=env_for(mock, tmp_path), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    time.sleep(1.5)
    assert not mock.deletes()
    # the laptop side: pull + verify + ack
    c = courier(home, root)
    assert "ACKED" in c.stdout, c.stdout + c.stderr
    assert (home / "sfe-vast-work" / "compact" / "R00003_1003.npz").exists()
    assert (home / "sfe-vast-work" / "run2" / "runs" / "ids_s0" / "real.pt").exists()
    t0 = time.time()
    while time.time() - t0 < 15 and not mock.deletes():
        time.sleep(0.2)
    g.kill()
    out = g.communicate()[0]
    assert mock.deletes() and "acked" in out, out


def test_courier_repairs_a_corrupt_copy_before_acking(tmp_path):
    root, home = tmp_path / "boxroot", tmp_path / "home"
    (root / "run2").mkdir(parents=True)
    (home / "sfe-vast-work").mkdir(parents=True)
    (home / "state.json").write_text(json.dumps({"instance": 1, "hard_epoch": time.time() + 3600}))
    env = dict(os.environ, RUN2_ROOT=str(root))
    subprocess.run([sys.executable, str(RUN2 / "autopilot.py"), "run", "--fake"], env=env, check=True, capture_output=True, timeout=60)
    # a file is already on the laptop, but wrong (a torn earlier pull): rsync --ignore-existing would never fix it
    bad = home / "sfe-vast-work" / "compact" / "R00001_1001.npz"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"garbage")
    first = courier(home, root)
    assert "problems" in first.stdout and not (root / "ACK").exists(), first.stdout
    second = courier(home, root)
    assert "ACKED" in second.stdout and (root / "ACK").exists(), second.stdout


def test_courier_never_acks_a_partial_manifest(tmp_path):
    root, home = tmp_path / "boxroot", tmp_path / "home"
    (root / "compact").mkdir(parents=True)
    (home / "sfe-vast-work").mkdir(parents=True)
    (home / "state.json").write_text(json.dumps({"instance": 1, "hard_epoch": time.time() + 3600}))
    (root / "compact" / "R00001_1.npz").write_bytes(b"abc")
    mf.write_atomic(root / "MANIFEST.json", mf.dumps(mf.build({"compact": str(root / "compact")}, "PARTIAL")))
    c = courier(home, root)
    assert "ACKED" not in c.stdout and not (root / "ACK").exists()
    assert (home / "sfe-vast-work" / "compact" / "R00001_1.npz").read_bytes() == b"abc"


# ---------------------------------------------------------------------------------------------------------------
# the idle-box guard (no autopilot heartbeat by its due time) and the courier's API-error handling
# ---------------------------------------------------------------------------------------------------------------

def run_onstart(mock, tmp, epoch, hb_by, hb_file, wait):
    src = mk_onstart.guard_source(epoch, hb_by).replace("/root/hard_guard.log", str(tmp / "hg.log"))
    script = tmp / "hard_guard.py"
    script.write_text(src)
    env = dict(env_for(mock, tmp), GUARD_HB=str(hb_file))
    p = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < wait and not mock.deletes():
        time.sleep(0.1)
    p.kill()
    return (tmp / "hg.log").read_text() if (tmp / "hg.log").exists() else ""


def test_idle_box_is_destroyed_when_no_autopilot_heartbeat_appears(mock, tmp_path):
    log = run_onstart(mock, tmp_path, time.time() + 600, time.time() + 1.5, tmp_path / "autopilot.hb", wait=10)
    assert mock.deletes() and "idle box" in log, log


def test_a_present_heartbeat_keeps_the_box_until_the_hard_deadline(mock, tmp_path):
    hb = tmp_path / "autopilot.hb"
    hb.write_text("1")
    log = run_onstart(mock, tmp_path, time.time() + 600, time.time() + 1.5, hb, wait=4.0)
    assert not mock.deletes(), log
    assert "heartbeat present" in log


def test_without_a_heartbeat_requirement_only_the_hard_deadline_counts(mock, tmp_path):
    log = run_onstart(mock, tmp_path, time.time() + 600, None, tmp_path / "nothing", wait=3.0)
    assert not mock.deletes(), log


@pytest.fixture
def courier_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN2_WORK", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    import importlib
    import courier
    importlib.reload(courier)
    return courier


def test_api_errors_are_never_gone(courier_mod, monkeypatch):
    import rent
    monkeypatch.setattr(rent, "credit", lambda: 5.0)

    def boom(_iid):
        raise rent.ApiError("list instances -> 429")
    monkeypatch.setattr(rent, "instance", boom)
    assert courier_mod.probe({"instance": 1}) == ("api_down", None)
    monkeypatch.setattr(rent, "credit", lambda: None)
    assert courier_mod.probe({"instance": 1}) == ("api_down", None)


def test_instances_raises_on_a_non_200(monkeypatch):
    import rent
    monkeypatch.setattr(rent, "call", lambda *a, **k: (429, "slow down"))
    with pytest.raises(rent.ApiError):
        rent.instances()
    monkeypatch.setattr(rent, "call", lambda *a, **k: (200, {"instances": []}))
    assert rent.instances() == []


def test_gone_needs_three_consecutive_successful_listings(courier_mod):
    st = {}
    assert not courier_mod.absent_long_enough(st, "gone")
    assert not courier_mod.absent_long_enough(st, "api_down")        # an unknown does not reset the streak, nor count
    assert not courier_mod.absent_long_enough(st, "gone")
    assert courier_mod.absent_long_enough(st, "gone")
    st = {}
    courier_mod.absent_long_enough(st, "gone"); courier_mod.absent_long_enough(st, "gone")
    courier_mod.absent_long_enough(st, "present")                    # it was merely missing from a stale listing
    assert not courier_mod.absent_long_enough(st, "gone")


def test_backstop_acts_only_past_the_hard_deadline(courier_mod, monkeypatch):
    import rent
    calls = []
    monkeypatch.setattr(rent, "call", lambda *a, **k: calls.append(a) or (200, {}))
    courier_mod.backstop({"instance": 5, "hard_epoch": time.time() + 3600}, {"actual_status": "offline"})
    courier_mod.backstop({"instance": 5, "hard_epoch": time.time() + 3600}, {"actual_status": "exited"})
    assert calls == [], "a transient offline/exited must not destroy a healthy run"
    courier_mod.backstop({"instance": 5, "hard_epoch": time.time() - 3600}, {"actual_status": "running"})
    assert len(calls) == 1 and calls[0][0] == "DELETE"


# ---------------------------------------------------------------------------------------------------------------
# phase_train / phase_merge scheduling, with the heavy commands stubbed (the smoke never exercises these)
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def ap(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN2_ROOT", str(tmp_path))
    for d in ("run2", "runs", "logs", "compact", "shards", "final_logs"):
        (tmp_path / d).mkdir(exist_ok=True)
    import importlib
    import autopilot
    importlib.reload(autopilot)
    calls = []

    def fake_sh(cmd, name, timeout=None, env=None, cwd=None, check=True):
        calls.append((name, cmd))
        if "hitq_train" in cmd:
            out = Path(cmd.split("--out ")[1].split()[0])
            out.mkdir(parents=True, exist_ok=True)
            (out / "real.pt").write_bytes(b"w"); (out / "noact.pt").write_bytes(b"w"); (out / "real.last.pt").write_bytes(b"w")
            (out / "report.json").write_text(json.dumps({"variants": {"real": {"sec_per_step": 0.05}, "noact": {"sec_per_step": 0.04}}}))
        if "hitq_gates" in cmd:
            out = Path(cmd.split("--run ")[1].split()[0])
            (out / "gates.json").write_text("{}")
        return 0
    monkeypatch.setattr(autopilot, "sh", fake_sh)
    monkeypatch.setattr(autopilot, "torch_python", lambda: "/usr/bin/python3")
    autopilot.calls = calls
    return autopilot


def seed_state(ap, train_decisions=15_600_000, sec_step=0.049, gates_sec=54):
    ap.save_state({"done": ["setup"], "info": {"merge": {"train_decisions": train_decisions},
                                              "smoke": {"sec_per_step": sec_step, "gates_sec": gates_sec}}})


JOBS = [["ids_s0", "chars,act,proj", 0], ["base_s0", "", 0], ["ids_s1", "chars,act,proj", 1]]


def steps_of(calls):
    return [int(c[1].split("--steps ")[1].split()[0]) for c in calls if "hitq_train" in c[1]]


def test_train_runs_all_jobs_with_one_shared_step_count(ap):
    seed_state(ap)
    ap.phase_train({"hard_epoch": time.time() + 14 * 3600, "reserve_after_train_h": 2.0, "jobs": JOBS})
    calls = ap.calls
    s = ap.load_state()
    assert s["jobs_done"] == ["ids_s0", "base_s0", "ids_s1"]
    steps = steps_of(calls)
    assert len(steps) == 3 and len(set(steps)) == 1, steps                       # ONE schedule for every arm
    assert steps[0] == 26000, steps                                              # 10,000 x 15.6M / 6.07M, rounded to 1,000
    gates = [c[0] for c in calls if c[0].startswith("gates_")]
    assert gates == ["gates_ids_s0_val", "gates_ids_s0_test", "gates_base_s0_val", "gates_base_s0_test", "gates_ids_s1_val", "gates_ids_s1_test"]
    for j in ("ids_s0", "base_s0", "ids_s1"):
        assert (ap.RUNS / j / "gates.val.json").exists() and (ap.RUNS / j / "gates.test.json").exists()
        assert not list((ap.RUNS / j).glob("*.last.pt")), "periodic checkpoints must be removed"
    m = json.loads((ap.R / "MANIFEST.json").read_text())
    assert m["status"] == "PARTIAL" and not m["terminal"]                          # only the final manifest is terminal


def test_train_shrinks_steps_for_everyone_so_the_pair_fits(ap):
    seed_state(ap)
    # 1.7 h left: the pair does not fit at 26,000 steps (2 x 0.92 h), so ALL jobs share a smaller count that does fit
    ap.phase_train({"hard_epoch": time.time() + 3.7 * 3600, "reserve_after_train_h": 2.0, "jobs": JOBS})
    steps = steps_of(ap.calls)
    assert len(set(steps)) == 1 and 10000 <= steps[0] < 26000, steps


def test_train_drops_a_late_job_instead_of_shortening_it(ap, monkeypatch):
    seed_state(ap)
    clock = [0.0]
    real_time = time.time
    monkeypatch.setattr(ap.time, "time", lambda: real_time() + clock[0])
    base_sh = ap.sh

    def slow_sh(cmd, name, **kw):                          # each training job "takes" 1.1 hours of wall clock
        if "hitq_train" in cmd:
            clock[0] += 1.1 * 3600
        return base_sh(cmd, name, **kw)
    monkeypatch.setattr(ap, "sh", slow_sh)
    # 2.9 h to train_end: the pair (2 x 0.92 h) fits at 26,000 steps; after two 1.1 h jobs only 0.7 h is left: job 3 is dropped
    ap.phase_train({"hard_epoch": real_time() + 4.9 * 3600, "reserve_after_train_h": 2.0, "jobs": JOBS})
    done = ap.load_state()["jobs_done"]
    assert done == ["ids_s0", "base_s0"], done
    assert len(set(steps_of(ap.calls))) == 1 and steps_of(ap.calls)[0] == 26000


def test_train_resumes_without_redoing_finished_jobs_or_changing_the_schedule(ap):
    seed_state(ap)
    cfg = {"hard_epoch": time.time() + 14 * 3600, "reserve_after_train_h": 2.0, "jobs": JOBS}
    ap.phase_train(cfg)
    first = ap.load_state()["info"]["train_steps"]
    s = ap.load_state(); s["jobs_done"] = ["ids_s0"]; ap.save_state(s)           # crash after the first job
    ap.calls.clear()
    ap.phase_train(cfg)
    assert [c[0] for c in ap.calls if c[0].startswith("train_")] == ["train_base_s0", "train_ids_s1"]
    assert set(steps_of(ap.calls)) == {first}


def test_finalize_writes_a_terminal_manifest_with_logs(ap):
    (ap.R / "compact" / "R00001_1.npz").write_bytes(b"abc")
    (ap.R / "autopilot.log").write_text("hello")
    ap.finalize("DONE", "unit test")
    m = json.loads((ap.R / "MANIFEST.json").read_text())
    assert m["terminal"] and m["status"] == "DONE"
    assert "compact/R00001_1.npz" in m["files"] and any(k.startswith("final_logs/") for k in m["files"])
