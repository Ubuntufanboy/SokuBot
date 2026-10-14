"""Play the bot yourself: a local VERSUS match, you on P1 with your own controller, the bot on P2.

    python -m scripts.play_vs_bot --policy ~/sokubot-models/bc/bc-cirno-s0.pt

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
import json
import os
import shutil
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

from scripts.vscom_play import CIRNO_DECK
from sokubot.env.vscom import PolicyAgent, VsComEnv, VsComGame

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
    ap.add_argument("--policy", type=Path, default=home / "sokubot-models/bc/bc-cirno-s0.pt")
    ap.add_argument("--p1-char", type=int, default=5, help="you (5 = Youmu)")
    ap.add_argument("--p2-char", type=int, default=16, help="the bot (16 = Cirno)")
    ap.add_argument("--p1-deck", default=None,
                    help="20 card ids; default: --profile's deck for --p1-char, --p1-slot")
    ap.add_argument("--p1-slot", type=int, default=0)
    ap.add_argument("--p2-deck", default=CIRNO_DECK)
    ap.add_argument("--profile", type=Path,
                    default=home / ".wine-soku/drive_c/Games/Soku/profile/anon.pf")
    ap.add_argument("--game", type=Path, default=home / "sfe-game-live")
    ap.add_argument("--prefix", type=Path, default=home / "sfe-live-prefix")
    ap.add_argument("--rootfs", type=Path, default=home / "sfe-rootfs")
    ap.add_argument("--sfe", type=Path, default=home / "K0NTR0L-2/SokuFrameExtractor")
    ap.add_argument("--display", default=os.environ.get("DISPLAY", ":0"))
    ap.add_argument("--greedy", action="store_true", help="the most likely action, not a sample")
    ap.add_argument("--couple", default="dir", help="coupled sampling probe (dir = hold the direction per chunk)")
    ap.add_argument("--temp-rule", default="vfar:0.4:0.4,far:0.6:0.6,else:0.8:0.8",
                    help="decisive decoding (rules.TempRule); distance-only conds, safe with the bot on P2; '' = off")
    ap.add_argument("--no-pad", action="store_true", help="do not start the SNES remapper")
    a = ap.parse_args(argv)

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

    print(f"you: P1 {NAMES[a.p1_char]} [{p1_deck}]\nbot: P2 {NAMES[a.p2_char]} [{a.p2_deck}] "
          f"from {a.policy.name} ({'greedy' if a.greedy else 'sampled'})", flush=True)
    stop = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        udp_port = probe.getsockname()[1]
    pad = None if a.no_pad else start_pad(stop, udp_port, a.profile)

    env = {"SFE_ROOTFS": str(a.rootfs), "SFE_GAME": str(a.game), "SFE_PREFIX": str(a.prefix),
           "SFE_REPLAYS": str(replays), "SFE_OUT": str(out), "SFE_APP": str(a.sfe),
           "SFE_LIVE": "1", "SFE_UNSHARE_NET": "0", "SFE_LIVE_DISPLAY": a.display,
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
    agent = PolicyAgent(a.policy, sample=not a.greedy, side=1, couple=a.couple)
    if a.temp_rule:
        from sokubot.env.rules import TempRule
        agent = TempRule(agent, a.temp_rule)
    print("launching the game (a fresh prefix takes ~30 s the first time)...", flush=True)
    try:
        link = game.start()
        print(f"connected: {link.hello}. Pick up the pad -- it is P1.", flush=True)
        senv = VsComEnv(link, timeout=3600.0)
        rounds = {"you": 0, "bot": 0}
        while True:
            agent.reset()
            t = senv.reset()
            while t.fight:
                t = senv.step(agent.act(t))
            winner = "you" if t.hp[1] <= 0 < t.hp[0] else "bot" if t.hp[0] <= 0 < t.hp[1] else "-"
            if winner in rounds:
                rounds[winner] += 1
            print(f"round over: {winner} won it | score {t.score[0]}-{t.score[1]} | rounds so far "
                  f"you {rounds['you']} - bot {rounds['bot']}", flush=True)
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        game.close()
        stop.set()
        if pad is not None:
            pad.join(timeout=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
