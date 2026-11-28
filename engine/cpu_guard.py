"""Contain a build or an offline test and every child in one Windows Job."""
import ctypes as ct
from ctypes import wintypes as win
import os


class JobLimits(ct.Structure):
    _fields_ = [
        ("ProcessTime", ct.c_int64), ("JobTime", ct.c_int64), ("LimitFlags", win.DWORD),
        ("MinimumWorkingSet", ct.c_size_t), ("MaximumWorkingSet", ct.c_size_t),
        ("ActiveProcessLimit", win.DWORD), ("Affinity", ct.c_size_t),
        ("PriorityClass", win.DWORD), ("SchedulingClass", win.DWORD),
    ]


def restrict():
    k = ct.WinDLL("kernel32", use_last_error=True)
    def api(name, result, *args):
        f = getattr(k, name)
        f.restype, f.argtypes = result, args
        return f
    def check(value):
        if not value:
            raise ct.WinError(ct.get_last_error())
        return value
    proc = api("GetCurrentProcess", win.HANDLE)()
    check(api("SetProcessAffinityMask", win.BOOL, win.HANDLE, ct.c_size_t)(proc, 0x3000))
    check(api("SetPriorityClass", win.BOOL, win.HANDLE, win.DWORD)(proc, 0x40))
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OMEGA_OV_DEVICE"] = "CPU"
    job = check(api("CreateJobObjectW", win.HANDLE, win.LPVOID, win.LPCWSTR)(None, None))
    limits = JobLimits(LimitFlags=0x10 | 0x20, Affinity=0x3000, PriorityClass=0x40)
    check(api("SetInformationJobObject", win.BOOL, win.HANDLE, ct.c_int, win.LPVOID, win.DWORD)(
        job, 2, ct.byref(limits), ct.sizeof(limits)))
    check(api("AssignProcessToJobObject", win.BOOL, win.HANDLE, win.HANDLE)(job, proc))
    actual, system = ct.c_size_t(), ct.c_size_t()
    check(api("GetProcessAffinityMask", win.BOOL, win.HANDLE, win.LPVOID, win.LPVOID)(
        proc, ct.byref(actual), ct.byref(system)))
    if actual.value != 0x3000 or api("GetPriorityClass", win.DWORD, win.HANDLE)(proc) != 0x40:
        raise RuntimeError("CPU job placement failed")
    return {"affinity": hex(actual.value), "priority": "Idle", "OMP_NUM_THREADS": "1",
            "job_limits": ["AFFINITY", "PRIORITY_CLASS"]}
