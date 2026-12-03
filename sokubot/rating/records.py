"""Turn the result files of vscom_play / the PPO actors into rated games.

A game is "P1's player beat (or lost to) P2's player". A player is a checkpoint (by label, from
players.json: sha256 and the paths it has lived at), a decoder (the sampling temperatures it was
played with), and, for the game's own AI, the Lunatic CPU. Rounds are the default unit; a match is
rebuilt from the round order of one game (a match ends when a side reaches 2 round wins).

Versus games whose P2 deck was never set were played with the P1 slot-0 deck against P2's starter
deck: they are flagged `deck_asym` and left out unless asked for (a mirror is only a mirror when
both chairs hold the same cards).
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

CPU = "CPU-L{level}"


@dataclass(frozen=True)
class Game:
    p1: str                 # the player on the P1 chair
    p2: str
    p1_won: bool
    src: str = ""           # the result tag it came from
    char2: int = -1         # P2's character (the COM's, per game)
    deck_asym: bool = False


def decoder_name(temp_rule: str = "", couple: str = "none", temperature: float = 1.0) -> str:
    """A short canonical decoder id: "plain", or "T0.3/0.6" for the single `else:` program
    (every program the evals used), with "+cd" for the direction coupling."""
    couple = couple or "none"
    suffix = "" if couple == "none" else "+c" + couple[0]
    if temp_rule:
        m = re.fullmatch(r"else:([\d.]+):([\d.]+)", temp_rule.strip())
        if m:
            return f"T{float(m[1]):g}/{float(m[2]):g}{suffix}"
        return "prog:" + re.sub(r"[^A-Za-z0-9.:,]", "", temp_rule) + suffix
    if temperature != 1.0:
        return f"T{temperature:g}/{temperature:g}{suffix}"
    return "plain" + suffix


class Registry:
    """label <-> checkpoint. Matches by sha256 prefix when the result has one, else by path tail."""

    def __init__(self, path: Path | None):
        self.entries: dict[str, dict] = json.loads(Path(path).read_text()) if path else {}

    def label(self, path: str | None, sha: str | None = None) -> str:
        if sha:
            for lab, e in self.entries.items():
                if e.get("sha256", "").startswith(sha[:12]) and e.get("sha256"):
                    return lab
        if path:
            for lab, e in self.entries.items():
                if any(path.endswith(t) for t in e.get("paths", [])):
                    return lab
        return Path(path).stem if path else "?"


def parse_extra(extra: str) -> dict:
    """The decoding flags of a plan line's extra args (grid_eval's `name path level char [args]`)."""
    toks = shlex.split(extra)
    out: dict = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("--temp-rule", "--couple", "--p2-temp-rule", "--p2-couple", "--p2-policy",
                 "--p2-deck-cards", "--temperature", "--seed"):
            out[t.lstrip("-").replace("-", "_")] = toks[i + 1]
            i += 2
        elif t == "--versus":
            out["versus"] = True
            i += 1
        else:
            i += 1
    return out


def load_plans(paths) -> dict[str, dict]:
    """tag -> {policy, level, char, **extra flags} from plan files."""
    plans: dict[str, dict] = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            f = line.split(None, 4)
            if len(f) < 4:
                continue
            name, pol, level, char = f[:4]
            d = {"policy": pol, "level": int(level), "char": int(char)}
            d.update(parse_extra(f[4] if len(f) > 4 else ""))
            plans[f"{name}_L{level}_c{char}"] = d
    return plans


def _rounds(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def matches_from_rounds(rows: list[dict]) -> list[tuple[int, bool]]:
    """(game id, P1 won the match) per finished match, from the round order of each game."""
    out, cur = [], {}
    for r in rows:
        g = r.get("game", 0)
        if r.get("round") == 1 and g in cur:
            cur.pop(g)                  # an unfinished match was cut off: drop it
        cur[g] = r
        s = r.get("score")
        if s and max(s) >= 2:
            out.append((g, s[0] > s[1]))
            cur.pop(g)
    return out


def games_from_result(json_path: Path, reg: Registry, plans: dict | None = None,
                      unit: str = "rounds") -> list[Game]:
    """The rated games of one `<tag>.json` (+ `<tag>.rounds.jsonl`). The JSON's own provenance
    fields (new runs) win over the plan line (older runs)."""
    meta = json.loads(json_path.read_text())
    tag = json_path.name[:-len(".json")]
    rp = json_path.with_name(tag + ".rounds.jsonl")
    if not rp.exists():
        return []
    plan = (plans or {}).get(tag, {})
    pol = meta.get("policy") or plan.get("policy")
    level = int(meta.get("level", plan.get("level", 3)))
    p1_dec = decoder_name(meta.get("temp_rule", plan.get("temp_rule", "")),
                          meta.get("couple", plan.get("couple", "none")),
                          float(meta.get("temperature", plan.get("temperature", 1.0))))
    p1 = f"{reg.label(pol, meta.get('p1_sha256'))}@{p1_dec}"
    versus = bool(meta.get("versus", plan.get("versus", False)))
    asym = False
    if versus:
        p2pol = meta.get("p2_policy") or plan.get("p2_policy")
        p2_dec = decoder_name(meta.get("p2_temp_rule", plan.get("p2_temp_rule", "")),
                              meta.get("p2_couple", plan.get("p2_couple", "none")))
        p2 = f"{reg.label(p2pol, meta.get('p2_sha256'))}@{p2_dec}"
        asym = not (meta.get("p2_deck_cards") or plan.get("p2_deck_cards"))
    else:
        p2 = CPU.format(level=level)
    rows = _rounds(rp)
    char2 = int(meta.get("p2_char", plan.get("char", -1)))
    if unit == "matches":
        return [Game(p1, p2, w, tag, char2, asym) for _, w in matches_from_rounds(rows)]
    # winner: 1 = P1, 2 = P2; anything else (a double KO, a cut-off round) is not a result.
    return [Game(p1, p2, r.get("winner", 1 if r.get("won") else 2) == 1, tag,
                 int(r.get("opponent", char2)), asym)
            for r in rows if r.get("winner", 1 if r.get("won") else 2) in (1, 2)]


def load_games(dirs, reg: Registry, plans=None, unit="rounds", include_asym=False,
               levels=(3,)) -> list[Game]:
    games: list[Game] = []
    for d in dirs:
        for jp in sorted(Path(d).rglob("*.json")):
            if jp.name.endswith(".rounds.jsonl") or jp.name in ("players.json",):
                continue
            try:
                gs = games_from_result(jp, reg, plans, unit)
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            games += [g for g in gs if include_asym or not g.deck_asym]
    if levels:
        keep = {CPU.format(level=lv) for lv in levels}
        games = [g for g in games if not g.p2.startswith("CPU-") or g.p2 in keep]
    return games


_CHARS = ["Reimu", "Marisa", "Sakuya", "Alice", "Patchouli", "Youmu", "Remilia", "Yuyuko", "Yukari", "Suika",
          "Reisen", "Aya", "Komachi", "Iku", "Tenshi", "Sanae", "Cirno", "Meiling", "Utsuho", "Suwako"]


def games_from_play_log(path: Path, reg: Registry, unit: str = "rounds", who: str = "human") -> list[Game]:
    """A person's rounds against the bots (scripts/play_vs_bot.py --log): the person is a player named
    `human@<character>` on the P1 chair, the bot is label@decoder on P2. A person on another character
    than the bot is a cross-matchup player: his rating mixes skill and matchup, but his results against
    two bots are directly comparable (same matchup, same person, interleaved blind)."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    out: list[Game] = []
    for r in rows:
        if r.get("winner") not in ("you", "bot"):
            continue
        bot = f"{reg.label(r.get('policy'), r.get('sha256'))}@{decoder_name(r.get('temp_rule', ''), r.get('couple', 'none'))}"
        me = f"{who}@{_CHARS[r.get('p1_char', 5)]}"
        if unit == "matches":
            if r.get("match_over"):
                out.append(Game(me, bot, r["score"][0] > r["score"][1], Path(path).name, r.get("p2_char", 16)))
        else:
            out.append(Game(me, bot, r["winner"] == "you", Path(path).name, r.get("p2_char", 16)))
    return out
