// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdlib>
#include <stdexcept>

namespace omega {
inline void placeController(bool cpu) {
    const DWORD_PTR mask=cpu ? 0x3000 : 0xf00;
    DWORD_PTR actual=0,system=0;
    if (!GetProcessAffinityMask(GetCurrentProcess(),&actual,&system) ||
        (system & mask)!=mask || !SetProcessAffinityMask(GetCurrentProcess(),mask))
        throw std::runtime_error("unable to bind controller processors");
    if (cpu && (!SetPriorityClass(GetCurrentProcess(),IDLE_PRIORITY_CLASS) ||
                _putenv_s("OMP_NUM_THREADS","1") || _putenv_s("OMP_THREAD_LIMIT","1")))
        throw std::runtime_error("unable to set idle single-thread CPU mode");
}
}
