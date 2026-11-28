// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace omega {
inline bool cpuDevice() {
    const char* value = std::getenv("OMEGA_OV_DEVICE");
    if (!value || std::string_view(value) == "CPU") return true;
    if (std::string_view(value) == "GPU") return false;
    throw std::invalid_argument("OMEGA_OV_DEVICE must be CPU or GPU");
}

inline std::filesystem::path configuredB24Model() {
    const wchar_t* path = _wgetenv(L"OMEGA_B24_MODEL_PATH");
    return path ? path : L"";
}

inline std::filesystem::path b24Model(const std::filesystem::path& home, int batch,
                                      const std::filesystem::path& configured = configuredB24Model()) {
    namespace fs = std::filesystem;
    fs::path path = configured.empty() ? home / "b24_rotary.onnx" : fs::absolute(configured);
    auto name = path.filename().wstring();
    const auto marker = name.find(L"{batch}");
    if (marker != std::wstring::npos) {
        name.replace(marker, 7, std::to_wstring(batch));
        path = path.parent_path() / name;
    } else {
        auto stem = path.stem().wstring();
        if (stem.ends_with(L"_b1") || stem.ends_with(L"_b8")) {
            stem.back() = batch == 1 ? L'1' : L'8';
            path = path.parent_path() / (stem + path.extension().wstring());
        }
    }
    if (!fs::is_regular_file(path)) throw std::runtime_error("missing B24 model for batch " + std::to_string(batch));
    if (path.extension() == L".xml" && !fs::is_regular_file(fs::path(path).replace_extension(L".bin")))
        throw std::runtime_error("missing B24 IR weights for batch " + std::to_string(batch));
    return path;
}
}
