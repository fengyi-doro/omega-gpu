// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "f68_v5_combo.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near
#undef far
#include <array>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifndef OMEGA_F68_ARM
#define OMEGA_F68_ARM 2
#endif
static_assert(OMEGA_F68_ARM == 0 || OMEGA_F68_ARM == 2, "v5 supports stock and RootMix9");

// mix62.dll keeps one board per rule and process-wide resident weights.
namespace omega {
class RootMix9 {
    using Init = int (*)(const wchar_t*);
    using Start = int (*)(int, const unsigned char*, int);
    using Head = int (*)(const unsigned char*, int, int, float*, float*);
    HMODULE dll;
    Start start;
    Head head;
    std::mutex boardMutex;
    const std::filesystem::path home;

    template<class Fn> Fn symbol(const char* name) {
        auto p = GetProcAddress(dll, name);
        if (!p) throw std::runtime_error(std::string("missing Mix9 export ") + name);
        return reinterpret_cast<Fn>(p);
    }
    explicit RootMix9(const std::filesystem::path& dir) : home(dir) {
        dll = LoadLibraryW((home / "mix62.dll").c_str());
        if (!dll) throw std::runtime_error("cannot load bin/mix62.dll");
        try {
            start = symbol<Start>("mix_start");
            head = symbol<Head>("mix_head");
            if (symbol<Init>("mix_init")((home / "cpu").c_str()))
                throw std::runtime_error("cannot initialize Mix9 Standard/Renju weights");
        } catch (...) { FreeLibrary(dll); throw; }
    }
public:
    static RootMix9& resident(const std::filesystem::path& home) {
        static RootMix9 library(home);
        if (home != library.home) throw std::logic_error("Mix9 weight directory changed");
        return library;
    }
    template<class Map>
    void project(int rule, const std::vector<int>& history, std::array<float,225>& logits,
                 const Map& canonical) {
        std::array<unsigned char,225> moves;
        std::copy(history.begin(), history.end(), moves.begin());
        std::array<float,225> mix;
        std::array<float,3> unused;
        {
            std::lock_guard lock(boardMutex);
            if (start(rule, moves.data(), static_cast<int>(history.size())) ||
                head(nullptr, 0, 0, mix.data(), unused.data()))
                throw std::runtime_error("Mix9 root policy evaluation failed");
        }
        f68::root_policy(logits, mix.data(), canonical);
    }
};
}
