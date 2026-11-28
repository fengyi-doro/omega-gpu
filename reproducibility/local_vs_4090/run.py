"""Single-lane, externally timed Omega vs fixed-root-visits KataGomo matches on Windows."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KATA = ROOT / "omega_katagomo_ov"
RELEASE = "40212d82b9bd278eeed474cad2c26424ec46ee3c9f0c0f9f3bad5f7ec7c0a3c2"
HOME_V4 = ROOT / "omega_gpu/v4/versions" / RELEASE
EXE = KATA / "bin/katagomo-openvino.exe"
MODEL = KATA / "models/b24-full-f32.onnx"
BOOK = ROOT / "data/v3/balanced_official_100.json"
ARMS = {"same_card_v400": 400, "vs_rtx4090_v1800": 1800}
CPUS = list(range(12))
INITIAL, INCREMENT = 5_000_000_000, 150_000_000
KATA_LIMIT_MS = 900_000
RAW_MODEL = "92ec1e7cf101e41c128ec8b0093f6eec893ee5fa757730edeb619e5334c8147c"
KATA_EXE_SHA = "b6270b8e1aaf8914eab05c4f426c2c95399ec616989abbcb9ee9847feb992d87"
sys.path[:0] = [str(ROOT / "scripts"), str(KATA), str(ROOT / "omega_gpu")]
from arena import adjudicate, write_psq
from arena_omega import gpu_lane
from arena_fast import exclusive_output
from engine_io import Engine, COORD, board_command
from rules import BITS, bits, forbidden, valid_history


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def rows():
    book = read(BOOK)
    result = []
    for rule in (1, 2):
        seen = set()
        for row in book:
            if row["rule"] == rule and row["mother"] not in seen:
                require(valid_history(row["moves"], rule), row["id"])
                seen.add(row["mother"])
                result.append(row)
                if len(seen) == 4:
                    break
        require(len(seen) == 4, "Missing mothers")
    return result


def kata_args(target):
    # Pure graph settings from arc02. One search worker removes parallel cap overshoot.
    return [EXE, "--device", "GPU.0", "--model", MODEL, "--visits", str(target),
            "--threads", "1", "--batch", "8", "--requests", "2", "--root-symmetries", "8",
            "--cache-power", "18", "--performance-hint", "THROUGHPUT", "--static-batches",
            "--gpu-precision", "f16", "--cpuct", "1.0", "--uncertainty", "0.25"]


def design():
    fr = read(HOME_V4 / "freeze.json")
    build = read(HOME_V4 / "build_manifest.json")
    models = read(KATA / "models/manifest.json")["graphs"]
    expected = {
        HOME_V4 / "freeze.json": RELEASE, HOME_V4 / "build_manifest.json": fr["build_sha256"],
        HOME_V4 / "apex_profile.cfg": fr["profile_sha256"], HOME_V4 / "b24_rotary.onnx": fr["model"],
        HOME_V4 / "pbrain-omega-gpu-v4.exe": fr["omega"], HOME_V4 / "cpu/pbrain-rapfi-plus-v4.exe": fr["shield"],
        BOOK: fr["book_sha256"], ROOT / "scripts/replay.py": fr["referee_sha256"],
        ROOT / "gpu_hybrid/models/katagomo_b24c256h8tflrs.onnx": RAW_MODEL,
        KATA / "models/b24-original.onnx": RAW_MODEL, EXE: KATA_EXE_SHA, MODEL: models[MODEL.name],
        **{HOME_V4 / name: h for name, h in build["libraries"].items()},
        **{HOME_V4 / "cpu" / name: h for name, h in build["runtime"].items()},
        **{HOME_V4 / ".cache" / name: h for name, h in fr["gpu_blobs"].items()},
        **{ROOT / name: h for name, h in fr["arena_sources"].items() if name in
           ("scripts/arena.py", "scripts/rules.py", "omega_katagomo_ov/engine_io.py")}}
    pure = read(KATA / "results/arc02-profile.json")
    require(pure["model_sha256"] == models[MODEL.name], "Five-head graph identity")
    for path, digest in expected.items():
        require(sha(path) == digest, f"Input hash mismatch: {path}")
    inputs = list(expected) + [KATA / "src/protocol.cpp", KATA / "src/backend.cpp",
        KATA / "src/options.h", KATA / "src/evaluator.h", KATA / "upstream/cpp/search/search.cpp",
        KATA / "results/arc02-profile.json", KATA / "models/manifest.json", ROOT / "gpu_hybrid/fetch_model.py",
        *sorted((KATA / "bin").glob("*.dll")), Path(__file__).resolve()]
    return dict(release=RELEASE, sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
                openings=rows(), max_visits=ARMS, initial_ns=INITIAL, increment_ns=INCREMENT,
                kata_watchdog_ms=KATA_LIMIT_MS, kata_example_argv=[str(x).replace(str(ROOT), "<repo>") for x in kata_args(400)],
                kata_root_reuse="Search::makeMove on both players' moves", root_noise=False,
                chosen_move_temperature=0, chosen_move_temperature_early=0, search_seed="7351",
                affinity_masks=dict(controller=4095, omega=3840, shield=255, kata=4095),
                fresh_processes_per_game=True, ponder=False, seal_version=1)


def wait_clear(log, owned=()):
    while True:
        busy, idle = [], []
        for p in psutil.process_iter(["name"]):
            if p.pid in owned or not (p.info["name"] or "").lower().startswith(("pbrain-omega", "katagomo")):
                continue
            try:
                priority = p.nice()
                item = dict(pid=p.pid, name=p.info["name"], priority=int(priority))
                (idle if priority == psutil.IDLE_PRIORITY_CLASS else busy).append(item)
            except psutil.NoSuchProcess:
                continue
        log.write(json.dumps(dict(utc=utc(), busy=busy, ignored_idle=idle, owned_excluded=list(owned))) + "\n")
        log.flush()
        if not busy:
            return
        print("Yielding to existing engines", busy, flush=True)
        time.sleep(15)


def placement(omega, kata):
    children = [(p, p.name()) for p in omega.ps.children()]
    shields = [p for p, name in children if name.lower() == "pbrain-rapfi-plus-v4.exe"]
    require(len(shields) == 1, f"Shield identity: {[(p.pid, name) for p, name in children]}")
    shield = shields[0]
    require(sha(Path(shield.exe())) == read(HOME_V4 / "freeze.json")["shield"] and shield.num_threads() >= 8,
            "Missing frozen 8T shield")
    proc = {"omega": omega.ps, "shield": shield, "kata": kata.ps, "controller": psutil.Process()}
    masks = {name: sum(1 << i for i in p.cpu_affinity()) for name, p in proc.items()}
    require(masks == dict(omega=3840, shield=255, kata=4095, controller=4095), f"Placement differs: {masks}")
    return dict(masks=masks, pid={k: p.pid for k, p in proc.items()}, shield_os_threads=shield.num_threads())


def result_of(stones, history, p, side, rule, names):
    if not 0 <= p < 225 or (stones[0] | stones[1]) & BITS[p]:
        return names[1-side], "illegal_coordinate"
    verdict = adjudicate(stones, p, side, rule)
    stones[side] |= BITS[p]
    if verdict:
        return (names[1-side] if verdict.startswith("forbidden") else names[side]), verdict
    if len(history) == 225:
        return None, "full_board"
    if rule == 2 and side == 1 and not any(
            not forbidden(stones[0], stones[1], q, 2, 0) for q in range(225) if not (stones[0] | stones[1]) & BITS[q]):
        return names[1], "no_legal_black"
    return None, None


def play(folder, arm, row, leg, gate):
    target = ARMS[arm]
    history = row["moves"].copy()
    stones = list(bits(history))
    n = len(history)
    names = ("omega", "kata") if leg == 0 else ("kata", "omega")
    game = dict(arm=arm, target=target, opening=row["id"], mother=row["mother"], leg=leg, rule=row["rule"],
                opening_plies=n, moves=history, black=names[0], white=names[1], turns=[], started_utc=utc())
    print(arm, row["id"], leg, "start", flush=True)
    wait_clear(gate)
    with ExitStack() as stack:
        omega = stack.enter_context(Engine([HOME_V4 / "pbrain-omega-gpu-v4.exe"], HOME_V4))
        game["omega_start"], _ = omega.start()
        require(any("B390" in x for x in game["omega_start"]), "Omega GPU")
        profile_lines, _ = omega.exchange("YXAPEXPROFILE", lambda s: s.startswith("MESSAGE APEX_SETTINGS "), 10)
        live = json.loads(profile_lines[-1].removeprefix("MESSAGE APEX_SETTINGS "))
        frozen = read(HOME_V4 / "freeze.json")["profile"]
        require(live["packaged"] and all(live["values"].get(k) == float(v) for k, v in frozen.items()), "Omega profile")
        game["omega_profile"] = live
        wait_clear(gate, (omega.ps.pid,))
        kata = stack.enter_context(Engine(kata_args(target), EXE.parent))
        game["kata_start"], _ = kata.start()
        game["placement_before"] = placement(omega, kata)
        engines = {"omega": omega, "kata": kata}
        rule = 4 if row["rule"] == 2 else 1
        for name, e in engines.items():
            e.sync(f"INFO rule {rule}\nRESTART\nYXHASHCLEAR\nINFO pondering 0")
            timing = ("INFO timeout_turn 0\nINFO timeout_match 5000\nINFO time_left 5000\nINFO time_increment 150"
                      if name == "omega" else f"INFO timeout_turn {KATA_LIMIT_MS}\nINFO timeout_match 0\nINFO time_increment 0")
            e.sync(timing + "\n" + board_command(history))
        bank = INITIAL
        reason = None
        while reason is None:
            side = len(history) % 2
            name = names[side]
            engine = engines[name]
            limit = bank if name == "omega" else KATA_LIMIT_MS * 1_000_000
            if name == "omega":
                engine.sync(f"INFO time_left {bank//1_000_000}")
            cmd = "YXNBEST 1" if len(history) == n else f"TURN {history[-1]%15},{history[-1]//15}"
            start = engine.send(cmd)
            turn = dict(ply=len(history)+1, player=name, side=side, command=cmd, sent_ns=start, limit_ns=limit)
            game["turns"].append(turn)
            try:
                lines, ns = engine.collect(start, COORD.fullmatch, limit/1e9)
            except TimeoutError:
                if name == "kata":
                    raise RuntimeError("Kata watchdog expired; infrastructure failure, no forfeit")
                turn.update(wall_ns=time.perf_counter_ns()-start, receipt_ns=None, after_ns=0)
                engine.sync("STOP")
                winner, reason = "kata", "omega_timeout"
                break
            x, y = map(int, lines[-1].split(","))
            marker = "MESSAGE " + ("OMEGA" if name == "omega" else "KATA") + " "
            meta, = [json.loads(line[len(marker):]) for line in lines if line.startswith(marker)]
            p = y*15+x
            require(meta["move"] == p and 0 <= x < 15 and 0 <= y < 15, "Invalid engine telemetry/coordinates")
            turn.update(x=x, y=y, move=p, wall_ns=ns, receipt_ns=start+ns, search=meta)
            if name == "kata":
                require(meta["root_visits"] == target and 0 <= meta["visits"] <= target and not meta["shield_started"],
                        f"Kata visit cap: {target}, got {meta}")
            else:
                bank += INCREMENT-ns
                turn["after_ns"] = bank
            history.append(p)
            winner, reason = result_of(stones, history, p, side, row["rule"], names)
            save(folder / "progress.json", dict(arm=arm, opening=row["id"], leg=leg, ply=len(history),
                 last_player=name, last_move=p, omega_bank_ms=bank/1e6, last_wall_ms=ns/1e6, utc=utc()))
        game.update(winner=winner, reason=reason, placement_after=placement(omega, kata), ended_utc=utc())
    return game


def run(out):
    require(sys.platform == "win32" and not sys.flags.optimize, "Windows, with Python checks enabled, is required")
    psutil.Process().cpu_affinity(CPUS)
    require(psutil.Process().nice() != psutil.IDLE_PRIORITY_CLASS, "Run from a normal-priority shell")
    for key in list(os.environ):
        if key.startswith("OMEGA_"):
            del os.environ[key]
    plan = design()
    with exclusive_output(out), gpu_lane(), (out / "admission.jsonl").open("a", encoding="utf8") as gate:
        plan_path = out / "design.json"
        if plan_path.exists():
            require(plan == read(plan_path), "Saved series uses different binaries, code or settings")
        else:
            save(plan_path, plan)
        for arm in ARMS:
            folder = out / arm
            (folder / "psq").mkdir(parents=True, exist_ok=True)
            for row in plan["openings"]:
                for leg in (0, 1):
                    path = folder / f"{row['id']}-{leg}.json"
                    if path.exists():
                        continue
                    game = play(folder, arm, row, leg, gate)
                    write_psq(folder, game)
                    save(path, game)
                    print(arm, path.stem, game["winner"] or "draw", game["reason"], len(game["moves"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "measured")
    run(parser.parse_args().out.resolve())
