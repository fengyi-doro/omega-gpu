"""Prospective playing conditions for the two corrected tracks (nanosecond clocks)."""
import hashlib
import json
from pathlib import Path


SECOND = 1_000_000_000
PILOTS = {"B_fixed": "S901-1", "A_fair": "R901-0"}
SCHEMES = {
    "B_fixed": dict(initial_ns=5*SECOND, increment_ns=150_000_000,
                    kata_clock=False, kata_threads=1, kata_visits=1800,
                    kata_watchdog_ns=600*SECOND, lag_buffer_s=0.04),
    "A_fair": dict(initial_ns=15*SECOND, increment_ns=300_000_000,
                   kata_clock=True, kata_threads=1, kata_visits=100_000_000,
                   kata_watchdog_ns=None, lag_buffer_s=0.40),
}


def conditions(arm):
    if arm in SCHEMES:
        return dict(SCHEMES[arm], omega_clock=True, omega_total_cap=None,
                    reuse_gamma=1.0, root_symmetries=8)
    if arm not in ("A", "B"):
        raise ValueError(arm)
    live = arm == "A"
    return dict(initial_ns=5*SECOND, increment_ns=150_000_000,
                omega_clock=live, omega_total_cap=None if live else 300,
                reuse_gamma=1.0, root_symmetries=8, kata_clock=live,
                kata_threads=8 if live else 1, kata_visits=100_000_000 if live else 1800,
                kata_watchdog_ns=None if live else 90*SECOND, lag_buffer_s=0.04)


def protocol_id(arm):
    policy = json.dumps(conditions(arm), sort_keys=True).encode()
    return hashlib.sha256(policy + Path(__file__).with_name("games.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
