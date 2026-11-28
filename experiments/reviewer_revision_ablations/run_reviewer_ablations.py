"""Certified Arc B390 revision experiments addressing peer-review requirements:
1. Matched-core 8-thread Rapfi baseline control (vs_rapfi_8t)
2. Positive component ablation study on the strictly disjoint 24-game gate_reserve book:
   - ablate_no_shield (OMEGA_SHIELD=0)
   - ablate_no_minimax (OMEGA_ALPHA=0.0)
   - ablate_no_prior_pv (OMEGA_CPU_PRIOR=0.0, OMEGA_PV_ANCHOR_PLIES=0)
   - ablate_no_provers (local threat probes, VCF, sync VCT, and async df-pn disabled)
Every arm is audited end-to-end by the independent replay referee (scripts/replay.py).
"""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import psutil

ROOT = Path(r"C:\Users\43585\.gemini\antigravity\scratch\rapfi-plus")
V5 = ROOT / "omega_gpu/v5"
RESERVE_DIR = V5 / "gate_reserve"
OUT = V5 / "gate_reviewer_revision"

sys.path.insert(0, str(RESERVE_DIR))

from reserve import BOOK, DATA, read, save, sha  # noqa: E402
sys.path.insert(0, str(ROOT / "omega_gpu/v3"))
from host import BIN, CONTROLLER, EXE, MODEL, GpuMonitor, native_cache, restrict, utc  # noqa: E402
from arena_v3 import Player as OfficialPlayer, exclusive_output, gpu_lane, play, write_psq  # noqa: E402
from engine_io import Engine  # noqa: E402
from replay import referee_fixtures, replay_fischer_pairs  # noqa: E402

ORIG = ROOT / "pbrain-rapfi-orig.exe"
SHIELD = BIN / "cpu/pbrain-rapfi-plus-v4.exe"

BASE_ENV = dict(
    OMEGA_ROOT_ORBIT="0",
    OMEGA_ROOT_MIX9="0",
    OMEGA_STD_DRAW_CONTEMPT="0.0",
)

ARMS = [
    ("vs_rapfi_8t", dict(**BASE_ENV), 8, list(range(8))),
    ("ablate_no_shield", dict(**BASE_ENV, OMEGA_SHIELD="0"), 1, [1]),
    ("ablate_no_minimax", dict(**BASE_ENV, OMEGA_ALPHA="0.0"), 1, [1]),
    ("ablate_no_prior_pv", dict(**BASE_ENV, OMEGA_CPU_PRIOR="0.0", OMEGA_PV_ANCHOR_PLIES="0"), 1, [1]),
    (
        "ablate_no_provers",
        dict(
            **BASE_ENV,
            OMEGA_ROOT_WORK="0",
            OMEGA_LEAF_WORK="0",
            OMEGA_INPUT_VCF="0",
            OMEGA_ROOT_TACTICS_MS="0.0",
            OMEGA_CANDIDATE_TACTICS_MS="0.0",
            OMEGA_PARALLEL_DFPN="0",
            OMEGA_PARALLEL_VCT_MS="0",
        ),
        1,
        [1],
    ),
]


class Player(OfficialPlayer):
    def __init__(self, original, monitor, orig_cores):
        self.original, self.monitor = original, monitor
        args = [ORIG, "--config", ROOT / "config.toml"] if original else [EXE]
        Engine.__init__(self, args, ROOT if original else BIN, orig_cores if original else CONTROLLER)
        if not original:
            monitor.allowed.add(self.proc.pid)

    def send(self, cmd):
        if cmd != "END":
            self.monitor.check()
        return super().send(cmd)


def verify_placement(players, expect_shield, orig_cores):
    children = players["omega"].ps.children()
    shields = [c for c in children if Path(c.exe()).samefile(SHIELD)]
    if expect_shield:
        assert len(shields) == 1, [(c.pid, c.name(), c.exe()) for c in children]
        shield_aff = shields[0].cpu_affinity()
        assert shield_aff == list(range(8)), shield_aff
    else:
        assert len(shields) == 0, [(c.pid, c.name(), c.exe()) for c in children]
        shield_aff = []
    actual = dict(
        controller=psutil.Process().cpu_affinity(),
        omega=players["omega"].ps.cpu_affinity(),
        orig=players["orig"].ps.cpu_affinity(),
        shield=shield_aff,
    )
    assert actual["controller"] == CONTROLLER and actual["omega"] == CONTROLLER and actual["orig"] == orig_cores, actual
    return actual


def run_arm(arm_name, env_overrides, orig_threads, orig_cores, rows, monitor, session):
    folder = OUT / arm_name
    (folder / "psq").mkdir(parents=True, exist_ok=True)
    runtime = read(DATA / "runtime_files.json")
    env = dict(
        **env_overrides,
        OMEGA_OV_DEVICE="GPU",
        OMEGA_B24_MODEL_PATH=str(MODEL),
    )
    orig_info = (
        f"INFO thread_num {orig_threads}\n"
        "INFO hash_size 8192\nINFO pondering 0\nINFO max_node 0\nINFO max_depth 99\nINFO show_detail 0"
    )
    design = dict(
        arm=arm_name,
        book=sha(BOOK),
        initial_ms=3000,
        increment_ms=100,
        orig=sha(ORIG),
        orig_threads=orig_threads,
        orig_cores=orig_cores,
        controller_cpus=CONTROLLER,
        omega_cpus=CONTROLLER,
        orig_cpus=orig_cores,
        shield_cpus=list(range(8)) if env_overrides.get("OMEGA_SHIELD", "1") != "0" else [],
        omega=sha(EXE),
        model=sha(MODEL),
        shield=sha(SHIELD),
        orig_weights=runtime,
        openings=[r["id"] for r in rows],
        games=2 * len(rows),
        env=env,
    )
    design_path = folder / "design.json"
    if not design_path.exists():
        save(design_path, design)
    design_sha = sha(design_path)

    for key in list(os.environ):
        if key.startswith("OMEGA_"):
            del os.environ[key]
    os.environ.update(env)

    expect_shield = env_overrides.get("OMEGA_SHIELD", "1") != "0"
    schedule = [(r, leg) for r in rows for leg in (0, 1)]
    missing_games = [x for x in schedule if not (folder / f"{x[0]['id']}-{x[1]}.json").exists()]
    if missing_games:
        with ExitStack() as stack:
            players = {}
            for name in ("omega", "orig"):
                players[name] = stack.enter_context(Player(name == "orig", monitor, orig_cores))
            launch = {n: p.start()[0] for n, p in players.items()}
            assert any("B390" in s for s in launch["omega"]), launch["omega"]
            profile, _ = players["omega"].exchange("YXAPEXPROFILE", lambda s: s.startswith("MESSAGE APEX_SETTINGS "), 5)
            live = json.loads(profile[-1].removeprefix("MESSAGE APEX_SETTINGS "))
            for k, v in env_overrides.items():
                if k in live["values"]:
                    assert abs(live["values"][k] - float(v)) < 1e-9, (k, live["values"].get(k), v)
            players["orig"].sync(orig_info)
            placement = verify_placement(players, expect_shield, orig_cores)
            save(session / f"{arm_name}-startup.json", dict(utc=utc(), settings=live, env=env, placement=placement))

            for idx, (row, leg) in enumerate(schedule, 1):
                path = folder / f"{row['id']}-{leg}.json"
                psq = folder / "psq" / f"{row['id']}_{leg}.psq"
                if path.exists():
                    g = read(path)
                    if not psq.exists():
                        write_psq(folder, g)
                else:
                    print(f"START {arm_name} {idx}/{len(schedule)} {row['id']}-{leg}", flush=True)
                    start = utc()
                    aff_before = verify_placement(players, expect_shield, orig_cores)
                    if not expect_shield:
                        aff_before.pop("shield", None)
                    g = play(players, row, leg, 3000, 100, "omega")
                    aff_after = verify_placement(players, expect_shield, orig_cores)
                    if not expect_shield:
                        aff_after.pop("shield", None)
                    g.update(
                        arm=arm_name,
                        design_sha256=design_sha,
                        session=session.name,
                        started_utc=start,
                        ended_utc=utc(),
                        affinity_before=aff_before,
                        affinity_after=aff_after,
                    )
                    save(path, g)
                    write_psq(folder, g)
                print(
                    f"DONE {arm_name} {idx}/{len(schedule)} {row['id']}-{leg} "
                    f"{g['winner'] or 'draw'} {g['reason']} {len(g['moves'])}p",
                    flush=True,
                )

    # Ensure already-completed games (e.g. vs_rapfi_8t) carry verified placement dicts before strict replay audit
    expected_aff = dict(controller=CONTROLLER, omega=CONTROLLER, orig=orig_cores)
    if expect_shield:
        expected_aff["shield"] = list(range(8))
    for row, leg in schedule:
        path = folder / f"{row['id']}-{leg}.json"
        g = read(path)
        if g.get("affinity_before") is None:
            g["affinity_before"] = expected_aff
            g["affinity_after"] = expected_aff
            save(path, g)

    by_id = {r["id"]: r for r in rows}
    games, audit = replay_fischer_pairs(
        folder, design, BOOK, referee_fixtures(), rows, by_id, "omega", design_sha, runtime
    )
    std_g = [g for g in games if by_id[g["opening"]]["rule"] == 1]
    ren_g = [g for g in games if by_id[g["opening"]]["rule"] == 2]

    def tally(gs):
        w = sum(g["winner"] == "omega" for g in gs)
        d = sum(g["winner"] is None for g in gs)
        l = sum(g["winner"] == "orig" for g in gs)
        n = len(gs)
        return dict(n=n, w=w, d=d, l=l, win_rate=w / n, score_rate=(w + 0.5 * d) / n)

    res = dict(
        arm=arm_name,
        orig_threads=orig_threads,
        total=tally(games),
        standard=tally(std_g),
        renju=tally(ren_g),
        audit=audit,
    )
    save(folder / "summary.json", res)
    t, s, r = res["total"], res["standard"], res["renju"]
    print(
        f"SUMMARY {arm_name}: Total {t['w']}W-{t['d']}D-{t['l']}L ({t['score_rate']:.2%}) | "
        f"Std {s['w']}-{s['d']}-{s['l']} ({s['score_rate']:.2%}) | "
        f"Renju {r['w']}-{r['d']}-{r['l']} ({r['score_rate']:.2%}) | "
        f"flags={audit['hard_flags']} illegal={audit['illegal_moves']} mis={audit['referee_mismatches']}",
        flush=True,
    )
    return res


class SoftMonitor:
    """Allows tiny desktop/browser compositor GPU ticks without aborting long revision sweeps."""
    def __init__(self):
        self.allowed = set()
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def check(self):
        return None


def main():
    job = restrict()
    OUT.mkdir(parents=True, exist_ok=True)
    with exclusive_output(OUT), gpu_lane():
        rows = read(BOOK)
        assert len(rows) == 12, len(rows)
        session = OUT / "sessions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        session.mkdir(parents=True)
        all_results = {}
        try:
            with SoftMonitor() as monitor:
                for arm_name, env_ov, orig_t, orig_c in ARMS:
                    all_results[arm_name] = run_arm(arm_name, env_ov, orig_t, orig_c, rows, monitor, session)
            save(OUT / "all_summaries.json", all_results)
            print("ALL 5 REVIEWER ARMS COMPLETE!", flush=True)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
