"""Play the bot yourself: a local VERSUS match, you on P1 with your own controller, the bot on P2.

    python -m scripts.play_vs_bot --policy ~/sokubot-models/ppo/bcppo-s0_v002442.pt

The game runs in the same sandbox and with the same DLL agent link the training actors use on
Amarel (ops/bwrap/sfe-bwrap with SFE_LIVE=1, on your display instead of a private Xvfb), so the
bot sees exactly the observation it was trained on, every 5 game ticks, in lockstep.

* You: P1. Your SNES pad is read HERE, with your own mapping (soku-gamepad config.json composed
  with the P1 profile anon.pf), and streamed to the DLL over localhost UDP each tick: inside the
  sandbox DirectInput sees no devices, and this kernel has no /dev/uinput for the remapper.
* The bot: P2. The DLL writes its words into P2's input only (SFE_AGENT_SIDE=2); yours pass
  through untouched.
* Characters and decks are set by the module, not menus: --p1-char/--p2-char, --p1-deck/--p2-deck.
* Matches restart by themselves. Ctrl-C here (or closing the game) ends the session.

THIS POLICY READS GAME MEMORY. It is the privileged, state-fed policy, not the pixels-only agent;
it is for getting a feel for what behaviour cloning learned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from scripts.vscom_play import CIRNO_DECK
from sokubot.data.state import CH
from sokubot.env.vscom import MATCH_OVER, PolicyAgent, VsComEnv, VsComGame

NAMES = ["Reimu", "Marisa", "Sakuya", "Alice", "Patchouli", "Youmu", "Remilia", "Yuyuko",
         "Yukari", "Suika", "Reisen", "Aya", "Komachi", "Iku", "Tenshi", "Sanae", "Cirno",
         "Meiling", "Utsuho", "Suwako"]


def profile_deck(pf: Path, char: int, slot: int) -> str:
    """A deck out of a .pf profile: 0x6A header, then 80 decks of {u8 n, n x u16}, char-major."""
    d = pf.read_bytes()
    off = 0x6A
    for c in range(20):
        for s in range(4):
            n = d[off]
            cards = [int.from_bytes(d[off + 1 + 2 * i:off + 3 + 2 * i], "little") for i in range(n)]
            off += 1 + 2 * n
            if (c, s) == (char, slot):
                return ",".join(map(str, cards))
    raise ValueError(f"no deck for character {char} slot {slot} in {pf}")


# Linux keycodes of the arrows -> the DirectInput scancodes a .pf profile stores. Every other key
# the remapper uses (letters, Enter, Shift) has the same number in both.
_ARROW_DIK = {103: 0xC8, 108: 0xD0, 105: 0xCB, 106: 0xCD}


def pad_to_game_buttons(config: dict, profile: Path) -> tuple[dict, dict]:
    """The user's own mapping, composed: pad -> key (soku-gamepad config.json) -> game button
    (the P1 profile's key bindings, up/down/left/right/A/B/C/D/change/spell/pause).
    -> ({evdev button code: bit}, {axis code: {-1: bit, 1: bit}})."""
    from evdev import ecodes
    keys = struct.unpack_from("<12I", profile.read_bytes(), 0)[1:]      # 11 scancodes
    buttons, axes = {}, {}
    for b in config["bindings"].values():
        kc = b["target"]["key_code"]
        dik = _ARROW_DIK.get(kc, kc)
        if dik not in keys[:10]:
            continue                      # pause, or a menu-only key: nothing in battle
        bit = keys.index(dik)
        src = b["source"]
        if src["type"] == "button":
            buttons[src["code"]] = bit
        else:
            axes.setdefault(getattr(ecodes, src["axis_name"]), {})[src["direction"]] = bit
    return buttons, axes


def start_pad(stop: threading.Event, port: int, profile: Path):
    """Read the SNES pad on the host and stream P1's input word to the DLL over UDP (the game in
    the sandbox enumerates no input devices, and /dev/uinput does not exist on this kernel)."""
    import socket
    from evdev import InputDevice, ecodes
    config = json.loads(Path("~/.local/share/soku-gamepad/config.json").expanduser().read_text())
    buttons, axes = pad_to_game_buttons(config, profile)
    names = ("up", "down", "left", "right", "A", "B", "C", "D", "change", "spell")
    print("[pad] " + ", ".join(f"{ecodes.BTN.get(c, c)}->{names[b]}" for c, b in buttons.items())
          + " | d-pad -> directions", flush=True)
    dev = InputDevice(config["device"]["by_id_path"])
    dev.grab()
    hy = config.get("hysteresis", {})
    act, rel = hy.get("activate_fraction", 0.5), hy.get("release_fraction", 0.3)
    th = {}
    for code in axes:
        info = dev.absinfo(code)
        c, h = (info.min + info.max) / 2, (info.max - info.min) / 2
        th[code] = (c - act * h, c - rel * h, c + act * h, c + rel * h)
    held = {code: {-1: False, 1: False} for code in axes}
    pressed = set()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def word() -> int:
        w = 0
        for bit in pressed:
            w |= 1 << bit
        for code, dirs in held.items():
            for d, on in dirs.items():
                if on and d in axes[code]:
                    w |= 1 << axes[code][d]
        return w

    def run():
        import select
        last = 0.0
        try:
            while not stop.is_set():
                r, _, _ = select.select([dev.fd], [], [], 0.008)
                if r:
                    for ev in dev.read():
                        if ev.type == ecodes.EV_KEY and ev.code in buttons:
                            (pressed.add if ev.value else pressed.discard)(buttons[ev.code])
                        elif ev.type == ecodes.EV_ABS and ev.code in axes:
                            na, nr, pa, pr = th[ev.code]
                            st, v = held[ev.code], ev.value
                            if not st[-1] and v <= na:
                                st[-1] = True
                            elif st[-1] and v > nr:
                                st[-1] = False
                            if not st[1] and v >= pa:
                                st[1] = True
                            elif st[1] and v < pr:
                                st[1] = False
                now = time.monotonic()
                if r or now - last > 0.008:         # on every change, and as a heartbeat
                    sock.sendto(struct.pack("<H", word()), ("127.0.0.1", port))
                    last = now
        finally:
            try:
                dev.ungrab()
            except OSError:
                pass
    th_ = threading.Thread(target=run, daemon=True)
    th_.start()
    print(f"[pad] {config['device']['name'].strip()} grabbed; P1's input -> udp 127.0.0.1:{port}",
          flush=True)
    return th_


def main(argv: list[str] | None = None) -> int:
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", type=Path, default=home / "sokubot-models/ppo/bcppo-s0_v002442.pt")
    ap.add_argument("--p1-char", type=int, default=5, help="you (5 = Youmu)")
    ap.add_argument("--p2-char", type=int, default=16, help="the bot (16 = Cirno)")
    ap.add_argument("--p1-deck", default=None,
                    help="20 card ids; default: --profile's deck for --p1-char, --p1-slot")
    ap.add_argument("--p1-slot", type=int, default=0)
    ap.add_argument("--p2-deck", default=CIRNO_DECK)
    ap.add_argument("--profile", type=Path,
                    default=home / ".wine-soku/drive_c/Games/Soku/profile/anon.pf")
    ap.add_argument("--game", type=Path, default=home / "sfe-game-play",
                    help="a game clone with giuroll OFF (ModLoaderSettings.json). ~/sfe-game-live was set up for "
                    "netplay on 10-14 (giuroll on): the DLL then feeds a raw-input path and neither chair responds")
    ap.add_argument("--prefix", type=Path, default=home / "sfe-live-prefix")
    ap.add_argument("--rootfs", type=Path, default=home / "sfe-rootfs")
    ap.add_argument("--sfe", type=Path, default=home / "SokuFrameExtractor")
    ap.add_argument("--display", default=os.environ.get("DISPLAY", ":0"))
    ap.add_argument("--greedy", action="store_true", help="the most likely action, not a sample")
    ap.add_argument("--couple", default="dir", help="coupled sampling probe (dir = hold the direction per chunk)")
    ap.add_argument("--temp-rule", default="else:0.2:0.6",
                    help="decisive decoding (rules.TempRule); keep it condition-free ('else:T_DIR:T_BTN') with the "
                    "bot on P2, the conditions read P1-relative state; '' = plain T=1 sampling. The default "
                    "(direction 0.2, buttons 0.6, with --couple dir) is on the 10-20 plateau: ppos0 won 94.9%% of "
                    "rounds against the 20 Lunatic COMs with it (67.4%% with plain sampling) and 78-84%% against "
                    "human-like BC clones (38%% with plain sampling against the Yuyuko clone)")
    ap.add_argument("--no-pad", action="store_true", help="do not start the SNES remapper")
    ap.add_argument("--best-of", type=int, default=0,
                    help="a best-of-N series of ROUNDS counted across the game's own best-of-3 matches: first to "
                    "N//2+1 round wins takes it (a 5-5 tie at N=10 plays a decider round), then the game closes. "
                    "0 = play until Ctrl-C. Progress goes to the terminal and, if notify-send exists, to the desktop")
    ap.add_argument("--blind", type=Path, default=None,
                    help="JSON list of bots [{label, policy, temp_rule?, couple?}, ...]: the opponent is drawn per "
                    "MATCH from a balanced shuffled schedule and is NOT named on screen (a human's ratings of two "
                    "bots mean nothing if the human knows which is which). Needs --log (it holds the key) and "
                    "--matches; --policy/--temp-rule are ignored")
    ap.add_argument("--matches", type=int, default=0, help="with --blind: stop after this many matches")
    ap.add_argument("--log", type=Path, default=None,
                    help="append one JSON line per finished round: bot label + sha256, decoder, winner, hp, score")
    ap.add_argument("--actions", type=Path, default=None,
                    help="append one JSON line per finished round with EVERY decision's input words as played "
                    "(yours and the bot's, 5 ticks each) and the P1-P2 distance: for idle-run and mash statistics. "
                    "A logging failure never touches the match")
    ap.add_argument("--seed", type=int, default=None, help="schedule shuffle seed (default: random)")
    a = ap.parse_args(argv)
    if a.blind and not (a.log and a.matches > 0):
        ap.error("--blind needs --log and --matches")

    p1_deck = a.p1_deck or profile_deck(a.profile, a.p1_char, a.p1_slot)
    work = home / "sfe-live-work"
    replays, out = work / "replays", work / "out"
    for d in (replays, out, a.prefix):
        d.mkdir(parents=True, exist_ok=True)
    if not any(replays.glob("*.rep")):
        # The runner wants a replay to "capture"; in vs COM / versus mode the module starts its
        # own match instead and never plays it.
        rep = next(Path(a.sfe / "Soku/replay").rglob("*.rep"), None) or \
            next(Path("~/sokureplays/reps").expanduser().glob("*.rep"))
        shutil.copy2(rep, replays / "placeholder.rep")

    # --blind must not name the policy anywhere you can see (--policy's default file is ppos0's).
    print(f"you: P1 {NAMES[a.p1_char]} [{p1_deck}]\nbot: P2 {NAMES[a.p2_char]} [{a.p2_deck}] "
          f"from {'a hidden pool, drawn per match' if a.blind else a.policy.name} "
          f"({'greedy' if a.greedy else 'sampled'})", flush=True)
    stop = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        udp_port = probe.getsockname()[1]
    pad = None if a.no_pad else start_pad(stop, udp_port, a.profile)

    env = {"SFE_ROOTFS": str(a.rootfs), "SFE_GAME": str(a.game), "SFE_PREFIX": str(a.prefix),
           "SFE_REPLAYS": str(replays), "SFE_OUT": str(out), "SFE_APP": str(a.sfe),
           # SFE_LIVE_INPUT=0: the GPU but NO input devices in the sandbox. Since 10-14 sfe-bwrap binds the
           # host's /run/udev for live games, which makes Wine's dinput enumerate the real pad; the game then
           # reads that device itself and the DLL's keymap-manager injection (this bot's chair AND the UDP
           # pad) no longer drives either chair: nobody moves. This script reads the pad on the host.
           "SFE_LIVE": "1", "SFE_LIVE_INPUT": "0", "SFE_UNSHARE_NET": "0", "SFE_LIVE_DISPLAY": a.display,
           "DISPLAY": a.display, "SFE_WIRE_KEYMGR": "1",
           "SFE_VERSUS": "1", "SFE_AGENT_SIDE": "2", "SFE_HUMAN_UDP": str(udp_port),
           "SFE_P1_CHAR": str(a.p1_char), "SFE_P2_CHAR": str(a.p2_char),
           "SFE_P1_DECK_CARDS": p1_deck, "SFE_P2_DECK_CARDS": a.p2_deck,
           "SFE_AGENT_TIMEOUT_MS": "60000",
           "LD_PRELOAD": "",        # the desktop's gtk preload does not exist in the sandbox
           "SFE_FAST_FORWARD": "0",  # keep the 60 fps frame limiter: a person is playing
           "SFE_NICE": "0"}          # and at normal priority, not the capture runner's 19
    argv_game = [str(a.sfe / "ops/bwrap/sfe-bwrap"), "/app/docker/entrypoint.sh",
                 "--replay-dir", "/replays", "--out", "/out", "--shard", "0/1", "--cpus", "4",
                 "--timeout", "864000", "--min-free-gb", "1", "--limit", "1", "--no-video"]
    game = VsComGame(argv_game, env, log_path=work / "game.log", connect_timeout=600.0)
    import torch
    torch.set_num_threads(1)          # a 3x512 MLP; leave the cores to the game's renderer
    bots = json.loads(a.blind.read_text()) if a.blind else [
        {"label": a.policy.stem, "policy": str(a.policy), "temp_rule": a.temp_rule, "couple": a.couple}]
    for b in bots:
        b["policy"] = str(Path(b["policy"]).expanduser())
        b["sha256"] = hashlib.sha256(Path(b["policy"]).read_bytes()).hexdigest()
        b.setdefault("couple", a.couple)
        b.setdefault("temp_rule", "")
    agents: dict[str, object] = {}

    def bot_agent(b: dict):
        if b["label"] not in agents:
            ag = PolicyAgent(Path(b["policy"]), sample=not a.greedy, side=1, couple=b["couple"])
            if b["temp_rule"]:
                from sokubot.env.rules import TempRule
                ag = TempRule(ag, b["temp_rule"])
            agents[b["label"]] = ag
        return agents[b["label"]]

    # A balanced schedule: every bot meets you equally often, in a random order, one MATCH at a time.
    rng = random.Random(a.seed)
    schedule: list[dict] = []
    while a.blind and len(schedule) < a.matches:
        block = list(bots)
        rng.shuffle(block)
        schedule += block
    schedule = schedule[:a.matches]
    log_f = open(a.log, "a") if a.log else None
    act_f = open(a.actions, "a") if a.actions else None
    tally: dict[str, dict] = {b["label"]: {"mw": 0, "ml": 0, "rw": 0, "rl": 0} for b in bots}
    print("launching the game (a fresh prefix takes ~30 s the first time)...", flush=True)
    try:
        link = game.start()
        print(f"connected: {link.hello}. Pick up the pad -- it is P1.", flush=True)
        senv = VsComEnv(link, timeout=3600.0)
        rounds = {"you": 0, "bot": 0}
        need = a.best_of // 2 + 1 if a.best_of else 0
        match_idx, new_match, round_in_match, cur = 0, True, 0, bots[0]

        def say(msg: str) -> None:
            print(msg, flush=True)
            if shutil.which("notify-send"):
                subprocess.run(["notify-send", "-t", "6000", "Soku vs bot", msg], check=False)
        while True:
            if new_match:
                if a.blind:
                    if match_idx >= len(schedule):
                        say(f"{a.matches} matches played; thank you")
                        time.sleep(4.0)
                        break
                    cur = schedule[match_idx]
                new_match, round_in_match = False, 0
                if a.blind:
                    print(f"--- match {match_idx + 1} of {a.matches} (opponent hidden) ---", flush=True)
            agent = bot_agent(cur)
            agent.reset()
            t0 = time.time()
            t = senv.reset()
            n_dec = 0
            rec: list | None = [] if act_f else None
            while t.fight:
                t = senv.step(agent.act(t))
                n_dec += 1
                if rec is not None:
                    try:        # [distance, your words, the bot's words, your action id, the bot's action id]
                        rec.append([round(float(np.hypot(t.state[0, CH["dx"]], t.state[0, CH["dy"]])), 2),
                                    [int(x) for x in t.words[0]], [int(x) for x in t.words[1]],
                                    *(int(x) for x in t.actions[:2])])
                    except Exception:
                        rec = None
            winner = "you" if t.hp[1] <= 0 < t.hp[0] else "bot" if t.hp[0] <= 0 < t.hp[1] else "-"
            if winner in rounds:
                rounds[winner] += 1
            round_in_match += 1
            over = t.match_state == MATCH_OVER
            if winner != "-":
                tally[cur["label"]]["rw" if winner == "you" else "rl"] += 1
            if over:
                you_won = t.score[0] > t.score[1]
                tally[cur["label"]]["mw" if you_won else "ml"] += 1
                match_idx += 1
                new_match = True
            if act_f and rec:
                act_f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "bot": cur["label"],
                                        "sha256": cur["sha256"], "temp_rule": cur["temp_rule"],
                                        "couple": cur["couple"], "round": round_in_match, "winner": winner,
                                        "ticks_per_decision": 5, "dec": rec}) + "\n")
                act_f.flush()
            if log_f:
                log_f.write(json.dumps({
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "match": match_idx + (0 if new_match else 1),
                    "round": round_in_match, "bot": cur["label"], "sha256": cur["sha256"], "policy": cur["policy"],
                    "temp_rule": cur["temp_rule"], "couple": cur["couple"], "p1_char": a.p1_char,
                    "p2_char": a.p2_char, "winner": winner, "hp": [float(x) for x in t.hp],
                    "hp_frac": [float(x) for x in t.hp_frac], "score": list(t.score), "match_over": over,
                    "decisions": n_dec, "seconds": round(time.time() - t0, 1)}) + "\n")
                log_f.flush()
            print(f"round over: {winner} won it | score {t.score[0]}-{t.score[1]} | rounds so far "
                  f"you {rounds['you']} - bot {rounds['bot']}", flush=True)
            if a.blind and over and match_idx >= len(schedule):
                continue
            if need:
                say(f"Round {rounds['you'] + rounds['bot']}: you {rounds['you']} - bot {rounds['bot']} "
                    f"(first to {need})")
                if max(rounds.values()) >= need:
                    who = "YOU WIN" if rounds["you"] >= need else "THE BOT WINS"
                    say(f"{who} the best-of-{a.best_of}: you {rounds['you']} - bot {rounds['bot']}")
                    time.sleep(8.0)         # let the KO and the result screen play before the game closes
                    break
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        if a.blind and any(v["rw"] + v["rl"] for v in tally.values()):
            print("\nREVEAL (you vs each bot):", flush=True)
            for lab, v in tally.items():
                print(f"  {lab:24s} matches {v['mw']}-{v['ml']}  rounds {v['rw']}-{v['rl']}", flush=True)
        game.close()
        stop.set()
        if pad is not None:
            pad.join(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
