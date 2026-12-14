/*
* =========================================================================
* Project:       RayTrophi Studio
* File:          Api/RtApiResult.h
* License:       MIT
* =========================================================================
*
* The error model and version of the RtApi surface, split out of RtApi.h so
* that domain headers (RtApiGame*.h, Domain*Api.h, Player*.h ...) can return
* rtapi::Result without pulling the whole 7000-line facade into every TU.
* Keep this header tiny: <string> only. See docs/dev/RTAPI_HEADER_SPLIT.md.
*/
#pragma once
#include <string>
#include <utility>

struct UIContext;

namespace rtapi {

// ---------------------------------------------------------------------------
// Versioning — semantic; bump minor on additions, major on breaking changes.
// ---------------------------------------------------------------------------
struct Version {
    int major = 0;
    int minor = 5;
    int patch = 0;
};
Version version();

// ---------------------------------------------------------------------------
// Result — the error model of the whole API surface (no exceptions).
// ---------------------------------------------------------------------------
struct Result {
    bool ok = false;
    std::string error;

    static Result success() { return { true, {} }; }
    static Result fail(std::string msg) { return { false, std::move(msg) }; }
    explicit operator bool() const { return ok; }
};

} // namespace rtapi
