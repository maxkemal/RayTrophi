#pragma once

#include "Animation/RigMotionSolver.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace RigBody {
struct Part;
}

namespace MusclePose {

// The owner increments these when replacing the corresponding rest data.
struct Revision {
    std::uint64_t rig = 0;
    std::uint64_t cage = 0;
    std::uint64_t weights = 0;
    std::uint64_t profile = 0;
};

// Row-major 3x4, including inverse bind, in rig metres.
using Matrix = std::array<double, 12>;

struct Result {
    std::vector<double> coefficients;
    // Absolute pre-skin positions in Binding::indices() order, never cumulative deltas.
    std::vector<RigMotion::V3> points;
};

bool loadProfile(const std::filesystem::path& path, nlohmann::json& profile, std::string& error);

class Binding {
public:
    // One instance per body. Reuse only while all four owner revisions match.
    bool ensureBound(const RigMotion::Rig& rig, const RigBody::Part& part,
                     const nlohmann::json& body, const nlohmann::json& profile,
                     Revision revision, std::string& error);

    bool bind(const RigMotion::Rig& rig, const RigBody::Part& part,
              const nlohmann::json& body, const nlohmann::json& profile,
              Revision revision, std::string& error);

    bool matches(Revision revision) const;
    bool evaluate(const std::vector<Matrix>& matrices, Revision revision,
                  Result& result, std::string& error) const;

    const std::vector<std::size_t>& indices() const {
        return indices_;
    }

    const std::vector<std::string>& labels() const {
        return labels_;
    }

private:
    struct Driver {
        std::size_t origin;
        std::size_t insertion;
        RigMotion::V3 from;
        RigMotion::V3 to;
        double length;
    };

    struct Influence {
        std::size_t driver;
        double metres;
    };

    struct Vertex {
        RigMotion::V3 rest;
        RigMotion::V3 normal;
        std::size_t end;
    };

    Revision revision_;
    std::size_t boneCount_ = 0;
    std::vector<Driver> drivers_;
    std::vector<std::string> labels_;
    std::vector<std::size_t> indices_;
    std::vector<Vertex> vertices_;
    std::vector<Influence> influences_;
};

} // namespace MusclePose
