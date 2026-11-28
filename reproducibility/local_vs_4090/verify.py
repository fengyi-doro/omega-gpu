"""Replay JSON and PSQ independently with the repository's coordinate-based recursive referee."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from replay import cell, referee_fixtures, verdict

ARMS = {"same_card_v400": 400, "vs_rtx4090_v1800": 1800}
MASKS = {"controller": 4095, "omega": 3840, "shield": 255, "kata": 4095}
INITIAL, INC = 5_000_000_000, 150_000_000
BOOK = ROOT / "data/v3/balanced_official_100.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def expect(test, msg):
    if not test:
        raise ValueError(msg)


def selected():
    found = []
    for rule in (1, 2):
        by_mother = {}
        for item in read(BOOK):
            if item["rule"] == rule:
                by_mother.setdefault(item["mother"], item)
        found.extend(list(by_mother.values())[:4])
    return found


def board_result(grid, p, side, rule, names):
    xy = cell(p % 15, p // 15)
    if xy is None or xy in grid:
        return names[1-side], "illegal_coordinate"
    grid[xy] = side
    result = verdict(grid, xy, side, rule)
    if result:
        return (names[1-side] if result.startswith("forbidden") else names[side]), result
    if len(grid) == 225:
        return None, "full_board"
    if rule == 2 and side == 1:
        for q in range(225):
            probe = q % 15, q // 15
            if probe in grid:
                continue
            grid[probe] = 0
            value = verdict(grid, probe, 0, 2)
            del grid[probe]
            if value in (None, "five"):
                break
        else:
            return names[1], "no_legal_black"
    return None, None


def check_game(folder, game, arm, row, leg, frozen, previous):
    grid = {}
    prefix = row["moves"]
    rule = row["rule"]
    names = ("omega", "kata") if leg == 0 else ("kata", "omega")
    expect((game["opening"], game["mother"], game["leg"], game["rule"], game["black"], game["white"],
            game["opening_plies"], game["target"], game["arm"]) ==
           (row["id"], row["mother"], leg, rule, *names, len(prefix), ARMS[arm], arm), "Pair identity")
    expect(game["placement_before"]["masks"] == game["placement_after"]["masks"] == MASKS, "CPU isolation")
    expect(game["placement_before"]["pid"] == game["placement_after"]["pid"], "Process substitution")
    expect(min(game[k]["shield_os_threads"] for k in ("placement_before", "placement_after")) >= 8, "Shield")
    expect(all(any("B390" in line for line in game[key]) for key in ("omega_start", "kata_start")), "GPU identity")
    profile = game["omega_profile"]
    expect(profile["packaged"] and all(profile["values"][k] == float(v) for k, v in frozen.items()), "Frozen profile")
    for i, p in enumerate(prefix):
        expect(board_result(grid, p, i%2, rule, names) == (None, None), "Opening already terminal")
    history = prefix.copy()
    times_ms = [0] * len(prefix)
    bank, winner, reason = INITIAL, None, None
    stats = Counter()
    margins, roots = [], []
    for t in game["turns"]:
        side = len(history) % 2
        name = names[side]
        expect(reason is None and (t["ply"], t["player"], t["side"]) == (len(history)+1, name, side), "Turn order")
        cmd = "YXNBEST 1" if len(history) == len(prefix) else f"TURN {history[-1]%15},{history[-1]//15}"
        expect(t["command"] == cmd and t["sent_ns"] >= previous and t["wall_ns"] > 0, "Clock or move overlap")
        expect(t["limit_ns"] == (bank if name == "omega" else 900_000_000_000), "Clock sent")
        previous = t["sent_ns"] + t["wall_ns"]
        stats[name + "_turns"] += 1
        if t["receipt_ns"] is None:
            expect(name == "omega" and t["wall_ns"] >= bank and t["after_ns"] == 0, "Response deadline")
            winner, reason = "kata", "omega_timeout"
            continue
        expect(t["receipt_ns"] == previous and t["wall_ns"] <= t["limit_ns"], "Receipt time")
        if name == "omega":
            bank -= t["wall_ns"]
            margins.append(bank)
            bank += INC
            expect(t["after_ns"] == bank, "Fischer bank")
        meta = t["search"]
        expect(cell(t["x"], t["y"]) is not None and t["move"] == meta["move"] == t["y"]*15+t["x"], "Coordinate")
        if name == "kata":
            roots.append(meta["root_visits"])
            expect(meta["root_visits"] == ARMS[arm] and 0 <= meta["visits"] <= ARMS[arm], "Visit cap")
            expect(not meta["shield_started"] and meta["source"] in ("graph", "legal-search", "legal-policy"),
                   "Opponent is not pure search")
            # The eight-symmetry cold-root initialization itself can contribute one visit.
            stats["kata_turns_with_more_than_one_initial_visit"] += meta["root_visits"] - meta["visits"] > 1
        else:
            expect(meta["input_last"] == history[-1], "Omega history does not agree with the board")
        history.append(t["move"])
        times_ms.append(t["wall_ns"]//1_000_000)
        winner, reason = board_result(grid, t["move"], side, rule, names)
    expect(reason is not None and (winner, reason, history) == (game["winner"], game["reason"], game["moves"]),
           f"Referee disagreement: {winner}, {reason}")
    expected = ["Piskvorky 15x15, 0:0, 0",
                *[f"{p%15+1},{p//15+1},{ms}" for p, ms in zip(history, times_ms, strict=True)],
                f"{names[0]} - {names[1]}", f"{winner or 'draw'} ({reason})"]
    psq = folder / "psq" / f"{row['id']}_{leg}.psq"
    expect(psq.read_text(encoding="utf8").splitlines() == expected, "JSON/PSQ mismatch")
    stats.update(games=1, plies_including_openings=len(history), game_result_disagreements=0, psq_mismatches=0,
                 illegal_moves=int(reason == "illegal_coordinate" or reason.startswith("forbidden")),
                 renju_fouls=int(reason.startswith("forbidden")), omega_timeouts=int(reason == "omega_timeout"),
                 kata_visit_cap_failures=0)
    return stats, margins, roots, previous


def write_seal(path, data):
    if path.exists():
        expect(read(path) == data, f"Existing seal disagrees: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")
    tmp.replace(path)


def verify(out):
    psutil.Process().cpu_affinity(list(range(12)))
    expect(not sys.flags.optimize, "Disable Python -O")
    plan = read(out / "design.json")
    expect(plan["openings"] == selected() and plan["max_visits"] == ARMS and plan["affinity_masks"] == MASKS,
           "Predeclared design")
    for path, h in plan["sha256"].items():
        expect(digest(ROOT / path) == h, f"Frozen input changed: {path}")
    fixture_names = referee_fixtures()
    expect({"recursive_false_three", "recursive_true_three", "two_collinear_fours"}.issubset(fixture_names), "Rules")
    frozen = read(ROOT / "omega_gpu/v4/versions" / plan["release"] / "freeze.json")
    admission = [json.loads(line) for line in (out / "admission.jsonl").read_text().splitlines()]
    checks = {}
    totals = Counter()
    hashes = {}
    last_receipt, last_end = 0, None
    for arm in ARMS:
        folder = out / arm
        expect({p.name for p in folder.glob("*-[01].json")} == {f"{r['id']}-{l}.json" for r in selected() for l in (0, 1)}
               and len(list((folder / "psq").glob("*.psq"))) == 16, f"Expected 16 color-swapped games in {arm}")
        stats, margins, roots = Counter(), [], []
        for row in selected():
            for leg in (0, 1):
                path = folder / f"{row['id']}-{leg}.json"
                game = read(path)
                start = datetime.fromisoformat(game["started_utc"])
                end = datetime.fromisoformat(game["ended_utc"])
                expect(start <= end and (last_end is None or last_end <= start), "Game overlap")
                last_end = end
                gates = [e["owned_excluded"] for e in admission if not e["busy"] and
                         start <= datetime.fromisoformat(e["utc"]) <= end]
                expect(gates == [[], [game["placement_before"]["pid"]["omega"]]], "Pre-launch process checks")
                try:
                    s, m, rv, last_receipt = check_game(folder, game, arm, row, leg, frozen["profile"], last_receipt)
                except Exception as exc:
                    raise ValueError(f"{arm}/{path.name}: {exc}") from exc
                stats.update(s)
                margins.extend(m)
                roots.extend(rv)
                for item in (path, folder / "psq" / f"{row['id']}_{leg}.psq"):
                    hashes[item.relative_to(out).as_posix()] = digest(item)
        checks[arm] = dict(stats, min_omega_margin_ns=min(margins),
                           root_visits_histogram={str(k): v for k, v in sorted(Counter(roots).items())})
        totals.update(stats)
    attempt_files = [p for p in (out/"attempts").glob("*/*") if p.is_file()]
    for path in sorted(out.glob("checkpoint-before-resume-*.json")):
        checkpoint = read(path)
        originals = checkpoint["files_sha256"]
        games = {Path(name) for name in originals if name.endswith(".json")}
        psqs = {(p.parent / "psq" / (p.stem.replace("-", "_") + ".psq")).as_posix() for p in games}
        expect(len(games) == checkpoint["archived_games"] and
               set(originals) == {p.as_posix() for p in games} | psqs, f"Incomplete checkpoint: {path}")
        expect(all(hashes.get(name) == value for name, value in originals.items()),
               f"Archived game or PSQ changed after restart: {path}")
        attempt_files.append(path)
    attempt_files += [out/n for n in ("queue.jsonl", "supervisor_recovery.jsonl", "interrupted-S901-1.json", "interruptions_before_supervisor.json",
                    "preflight-before-first-move.json", "match.stdout.log", "match.stderr.log",
                    "postmatch.stdout.log", "postmatch.stderr.log") if (out/n).is_file()]
    supporting = ("scripts/datasets.py", "data/recursive_foul.json", "scripts/arena_fast.py",
                  "omega_gpu/arena_omega.py", "gpu_hybrid/results/cloud_model.json",
                  "omega_gpu/v3/prepare_rope.py", "omega_katagomo_ov/prepare_models.py")
    audited = dict(arms=checks, total=dict(totals), fixtures=fixture_names, referee_sha256=digest(ROOT / "scripts/replay.py"),
                   verifier_sha256=digest(Path(__file__)), machine_sha256=digest(out / "machine.json"),
                   design_sha256=digest(out / "design.json"), admission_sha256=digest(out / "admission.jsonl"),
                   supporting_files_sha256={name: digest(ROOT/name) for name in supporting},
                   attempt_sha256={p.relative_to(out).as_posix(): digest(p) for p in sorted(attempt_files)},
                   files=hashes)
    write_seal(out / "independent_replay.json", audited)
    print(json.dumps(dict(totals), ensure_ascii=False))
    return audited


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "measured")
    verify(p.parse_args().out.resolve())
