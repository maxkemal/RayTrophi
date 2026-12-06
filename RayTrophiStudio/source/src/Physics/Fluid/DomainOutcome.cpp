#include "Fluid/DomainOutcome.h"

#include "Fluid/DemBondCache.h"
#include "Fluid/FluidLevelSet.h"
#include "Fluid/MatterPhaseGrid.h"
#include "ParticleSimulation.h"
#include "Physics/SimDomainScheduler.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace RayTrophiSim::Fluid {
namespace {

constexpr char kSnapshotMagic[8] = {'R', 'T', 'D', 'O', 'M', 'S', 'N', '1'};
constexpr uint32_t kSnapshotVersion = 1u;
constexpr uint32_t kFlagParticles = 1u << 0;
constexpr uint32_t kFlagDemBonds  = 1u << 1;
constexpr uint32_t kFlagGasGrid   = 1u << 2;

struct SurfaceMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<uint32_t> indices;

    void clear() {
        positions.clear();
        normals.clear();
        indices.clear();
    }
    std::size_t triangleCount() const { return indices.size() / 3; }
};

// Marching Cubes tables (Paul Bourke, public domain)
static const int kEdgeTable[256] = {
    0x0,0x109,0x203,0x30a,0x406,0x50f,0x605,0x70c,0x80c,0x905,0xa0f,0xb06,0xc0a,0xd03,0xe09,0xf00,
    0x190,0x99,0x393,0x29a,0x596,0x49f,0x795,0x69c,0x99c,0x895,0xb9f,0xa96,0xd9a,0xc93,0xf99,0xe90,
    0x230,0x339,0x33,0x13a,0x636,0x73f,0x435,0x53c,0xa3c,0xb35,0x83f,0x936,0xe3a,0xf33,0xc39,0xd30,
    0x3a0,0x2a9,0x1a3,0xaa,0x7a6,0x6af,0x5a5,0x4ac,0xbac,0xaa5,0x9af,0x8a6,0xfaa,0xea3,0xda9,0xca0,
    0x460,0x569,0x663,0x76a,0x66,0x16f,0x265,0x36c,0xc6c,0xd65,0xe6f,0xf66,0x86a,0x963,0xa69,0xb60,
    0x5f0,0x4f9,0x7f3,0x6fa,0x1f6,0xff,0x3f5,0x2fc,0xdfc,0xcf5,0xfff,0xef6,0x9fa,0x8f3,0xbf9,0xaf0,
    0x650,0x759,0x453,0x55a,0x256,0x35f,0x55,0x15c,0xe5c,0xf55,0xc5f,0xd56,0xa5a,0xb53,0x859,0x950,
    0x7c0,0x6c9,0x5c3,0x4ca,0x3c6,0x2cf,0x1c5,0xcc,0xfcc,0xec5,0xdcf,0xcc6,0xbca,0xac3,0x9c9,0x8c0,
    0x8c0,0x9c9,0xac3,0xbca,0xcc6,0xdcf,0xec5,0xfcc,0xcc,0x1c5,0x2cf,0x3c6,0x4ca,0x5c3,0x6c9,0x7c0,
    0x950,0x859,0xb53,0xa5a,0xd56,0xc5f,0xf55,0xe5c,0x15c,0x55,0x35f,0x256,0x55a,0x453,0x759,0x650,
    0xaf0,0xbf9,0x8f3,0x9fa,0xef6,0xfff,0xcf5,0xdfc,0x2fc,0x3f5,0xff,0x1f6,0x6fa,0x7f3,0x4f9,0x5f0,
    0xb60,0xa69,0x963,0x86a,0xf66,0xe6f,0xd65,0xc6c,0x36c,0x265,0x16f,0x66,0x76a,0x663,0x569,0x460,
    0xca0,0xda9,0xea3,0xfaa,0x8a6,0x9af,0xaa5,0xbac,0x4ac,0x5a5,0x6af,0x7a6,0xaa,0x1a3,0x2a9,0x3a0,
    0xd30,0xc39,0xf33,0xe3a,0x936,0x83f,0xb35,0xa3c,0x53c,0x435,0x73f,0x636,0x13a,0x33,0x339,0x230,
    0xe90,0xf99,0xc93,0xd9a,0xa96,0xb9f,0x895,0x99c,0x69c,0x795,0x49f,0x596,0x29a,0x393,0x99,0x190,
    0xf00,0xe09,0xd03,0xc0a,0xb06,0xa0f,0x905,0x80c,0x70c,0x605,0x50f,0x406,0x30a,0x203,0x109,0x0
};

static const int kTriTable[256][16] = {
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,8,3,9,8,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,1,2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,2,10,0,2,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,8,3,2,10,8,10,9,8,-1,-1,-1,-1,-1,-1,-1},
    {3,11,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,11,2,8,11,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,2,3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,11,2,1,9,11,9,8,11,-1,-1,-1,-1,-1,-1,-1},
    {3,10,1,11,10,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,10,1,0,8,10,8,11,10,-1,-1,-1,-1,-1,-1,-1},
    {3,9,0,3,11,9,11,10,9,-1,-1,-1,-1,-1,-1,-1},
    {9,8,10,10,8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,7,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,3,0,7,3,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,8,4,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,1,9,4,7,1,7,3,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,8,4,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,4,7,3,0,4,1,2,10,-1,-1,-1,-1,-1,-1,-1},
    {9,2,10,9,0,2,8,4,7,-1,-1,-1,-1,-1,-1,-1},
    {2,10,9,2,9,7,2,7,3,7,9,4,-1,-1,-1,-1},
    {8,4,7,3,11,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,4,7,11,2,4,2,0,4,-1,-1,-1,-1,-1,-1,-1},
    {9,0,1,8,4,7,2,3,11,-1,-1,-1,-1,-1,-1,-1},
    {4,7,11,9,4,11,9,11,2,9,2,1,-1,-1,-1,-1},
    {3,10,1,3,11,10,7,8,4,-1,-1,-1,-1,-1,-1,-1},
    {1,11,10,1,4,11,1,0,4,7,11,4,-1,-1,-1,-1},
    {4,7,8,9,0,11,9,11,10,11,0,3,-1,-1,-1,-1},
    {4,7,11,4,11,9,9,11,10,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,0,8,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,5,4,1,5,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,5,4,8,3,5,3,1,5,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,9,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,1,2,10,4,9,5,-1,-1,-1,-1,-1,-1,-1},
    {5,2,10,5,4,2,4,0,2,-1,-1,-1,-1,-1,-1,-1},
    {2,10,5,3,2,5,3,5,4,3,4,8,-1,-1,-1,-1},
    {9,5,4,2,3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,11,2,0,8,11,4,9,5,-1,-1,-1,-1,-1,-1,-1},
    {0,5,4,0,1,5,2,3,11,-1,-1,-1,-1,-1,-1,-1},
    {2,1,5,2,5,8,2,8,11,4,8,5,-1,-1,-1,-1},
    {10,3,11,10,1,3,9,5,4,-1,-1,-1,-1,-1,-1,-1},
    {4,9,5,0,8,1,8,10,1,8,11,10,-1,-1,-1,-1},
    {5,4,0,5,0,11,5,11,10,11,0,3,-1,-1,-1,-1},
    {5,4,8,5,8,10,10,8,11,-1,-1,-1,-1,-1,-1,-1},
    {9,7,8,5,7,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,3,0,9,5,3,5,7,3,-1,-1,-1,-1,-1,-1,-1},
    {0,7,8,0,1,7,1,5,7,-1,-1,-1,-1,-1,-1,-1},
    {1,5,3,3,5,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,7,8,9,5,7,10,1,2,-1,-1,-1,-1,-1,-1,-1},
    {10,1,2,9,5,0,5,3,0,5,7,3,-1,-1,-1,-1},
    {8,0,2,8,2,5,8,5,7,10,5,2,-1,-1,-1,-1},
    {2,10,5,2,5,3,3,5,7,-1,-1,-1,-1,-1,-1,-1},
    {7,9,5,7,8,9,3,11,2,-1,-1,-1,-1,-1,-1,-1},
    {9,5,7,9,7,2,9,2,0,2,7,11,-1,-1,-1,-1},
    {2,3,11,0,1,8,1,7,8,1,5,7,-1,-1,-1,-1},
    {11,2,1,11,1,7,7,1,5,-1,-1,-1,-1,-1,-1,-1},
    {9,5,8,8,5,7,10,1,3,10,3,11,-1,-1,-1,-1},
    {5,7,0,5,0,9,7,11,0,1,0,10,11,10,0,-1},
    {11,10,0,11,0,3,10,5,0,8,0,7,5,7,0,-1},
    {11,10,5,7,11,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10,6,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,5,10,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,0,1,5,10,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,8,3,1,9,8,5,10,6,-1,-1,-1,-1,-1,-1,-1},
    {1,6,5,2,6,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,6,5,1,2,6,3,0,8,-1,-1,-1,-1,-1,-1,-1},
    {9,6,5,9,0,6,0,2,6,-1,-1,-1,-1,-1,-1,-1},
    {5,9,8,5,8,2,5,2,6,3,2,8,-1,-1,-1,-1},
    {2,3,11,10,6,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,0,8,11,2,0,10,6,5,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,2,3,11,5,10,6,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,1,9,2,9,11,2,9,8,11,-1,-1,-1,-1},
    {6,3,11,6,5,3,5,1,3,-1,-1,-1,-1,-1,-1,-1},
    {0,8,11,0,11,5,0,5,1,5,11,6,-1,-1,-1,-1},
    {3,11,6,0,3,6,0,6,5,0,5,9,-1,-1,-1,-1},
    {6,5,9,6,9,11,11,9,8,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,4,7,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,3,0,4,7,3,6,5,10,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,5,10,6,8,4,7,-1,-1,-1,-1,-1,-1,-1},
    {10,6,5,1,9,7,1,7,3,7,9,4,-1,-1,-1,-1},
    {6,1,2,6,5,1,4,7,8,-1,-1,-1,-1,-1,-1,-1},
    {1,2,5,5,2,6,3,0,4,3,4,7,-1,-1,-1,-1},
    {8,4,7,9,0,5,0,6,5,0,2,6,-1,-1,-1,-1},
    {7,3,9,7,9,4,3,2,9,5,9,6,2,6,9,-1},
    {3,11,2,7,8,4,10,6,5,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,4,7,2,4,2,0,2,7,11,-1,-1,-1,-1},
    {0,1,9,4,7,8,2,3,11,5,10,6,-1,-1,-1,-1},
    {9,2,1,9,11,2,9,4,11,7,11,4,5,10,6,-1},
    {8,4,7,3,11,5,3,5,1,5,11,6,-1,-1,-1,-1},
    {5,1,11,5,11,6,1,0,11,7,11,4,0,4,11,-1},
    {0,5,9,0,6,5,0,3,6,11,6,3,8,4,7,-1},
    {6,5,9,6,9,11,4,7,9,7,11,9,-1,-1,-1,-1},
    {10,4,9,6,4,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,10,6,4,9,10,0,8,3,-1,-1,-1,-1,-1,-1,-1},
    {10,0,1,10,6,0,6,4,0,-1,-1,-1,-1,-1,-1,-1},
    {8,3,1,8,1,6,8,6,4,6,1,10,-1,-1,-1,-1},
    {1,4,9,1,2,4,2,6,4,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,1,2,9,2,4,9,2,6,4,-1,-1,-1,-1},
    {0,2,4,4,2,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,3,2,8,2,4,4,2,6,-1,-1,-1,-1,-1,-1,-1},
    {10,4,9,10,6,4,11,2,3,-1,-1,-1,-1,-1,-1,-1},
    {0,8,2,2,8,11,4,9,10,4,10,6,-1,-1,-1,-1},
    {3,11,2,0,1,6,0,6,4,6,1,10,-1,-1,-1,-1},
    {6,4,1,6,1,10,4,8,1,2,1,11,8,11,1,-1},
    {9,6,4,9,3,6,9,1,3,11,6,3,-1,-1,-1,-1},
    {8,11,1,8,1,0,11,6,1,9,1,4,6,4,1,-1},
    {3,11,6,3,6,0,0,6,4,-1,-1,-1,-1,-1,-1,-1},
    {6,4,8,11,6,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,10,6,7,8,10,8,9,10,-1,-1,-1,-1,-1,-1,-1},
    {0,7,3,0,10,7,0,9,10,6,7,10,-1,-1,-1,-1},
    {10,6,7,1,10,7,1,7,8,1,8,0,-1,-1,-1,-1},
    {10,6,7,10,7,1,1,7,3,-1,-1,-1,-1,-1,-1,-1},
    {1,2,6,1,6,8,1,8,9,8,6,7,-1,-1,-1,-1},
    {2,6,9,2,9,1,6,7,9,0,9,3,7,3,9,-1},
    {7,8,0,7,0,6,6,0,2,-1,-1,-1,-1,-1,-1,-1},
    {7,3,2,6,7,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,11,10,6,8,10,8,9,8,6,7,-1,-1,-1,-1},
    {2,0,7,2,7,11,0,9,7,6,7,10,9,10,7,-1},
    {1,8,0,1,7,8,1,10,7,6,7,10,2,3,11,-1},
    {11,2,1,11,1,7,10,6,1,6,7,1,-1,-1,-1,-1},
    {8,9,6,8,6,7,9,1,6,11,6,3,1,3,6,-1},
    {0,9,1,11,6,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,8,0,7,0,6,3,11,0,11,6,0,-1,-1,-1,-1},
    {7,11,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,11,7,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,11,7,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,1,9,8,3,1,11,7,6,-1,-1,-1,-1,-1,-1,-1},
    {10,1,2,6,11,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,3,0,8,6,11,7,-1,-1,-1,-1,-1,-1,-1},
    {2,9,0,2,10,9,6,11,7,-1,-1,-1,-1,-1,-1,-1},
    {6,11,7,2,10,3,10,8,3,10,9,8,-1,-1,-1,-1},
    {7,2,3,6,2,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,0,8,7,6,0,6,2,0,-1,-1,-1,-1,-1,-1,-1},
    {2,7,6,2,3,7,0,1,9,-1,-1,-1,-1,-1,-1,-1},
    {1,6,2,1,8,6,1,9,8,8,7,6,-1,-1,-1,-1},
    {10,7,6,10,1,7,1,3,7,-1,-1,-1,-1,-1,-1,-1},
    {10,7,6,1,7,10,1,8,7,1,0,8,-1,-1,-1,-1},
    {0,3,7,0,7,10,0,10,9,6,10,7,-1,-1,-1,-1},
    {7,6,10,7,10,8,8,10,9,-1,-1,-1,-1,-1,-1,-1},
    {6,8,4,11,8,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,6,11,3,0,6,0,4,6,-1,-1,-1,-1,-1,-1,-1},
    {8,6,11,8,4,6,9,0,1,-1,-1,-1,-1,-1,-1,-1},
    {9,4,6,9,6,3,9,3,1,11,3,6,-1,-1,-1,-1},
    {6,8,4,6,11,8,2,10,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,3,0,11,0,6,11,0,4,6,-1,-1,-1,-1},
    {4,11,8,4,6,11,0,2,9,2,10,9,-1,-1,-1,-1},
    {10,9,3,10,3,2,9,4,3,11,3,6,4,6,3,-1},
    {8,2,3,8,4,2,4,6,2,-1,-1,-1,-1,-1,-1,-1},
    {0,4,2,4,6,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,2,3,4,2,4,6,4,3,8,-1,-1,-1,-1},
    {1,9,4,1,4,2,2,4,6,-1,-1,-1,-1,-1,-1,-1},
    {8,1,3,8,6,1,8,4,6,6,10,1,-1,-1,-1,-1},
    {10,1,0,10,0,6,6,0,4,-1,-1,-1,-1,-1,-1,-1},
    {4,6,3,4,3,8,6,10,3,0,3,9,10,9,3,-1},
    {10,9,4,6,10,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,9,5,7,6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,4,9,5,11,7,6,-1,-1,-1,-1,-1,-1,-1},
    {5,0,1,5,4,0,7,6,11,-1,-1,-1,-1,-1,-1,-1},
    {11,7,6,8,3,4,3,5,4,3,1,5,-1,-1,-1,-1},
    {9,5,4,10,1,2,7,6,11,-1,-1,-1,-1,-1,-1,-1},
    {6,11,7,1,2,10,0,8,3,4,9,5,-1,-1,-1,-1},
    {7,6,11,5,4,10,4,2,10,4,0,2,-1,-1,-1,-1},
    {3,4,8,3,5,4,3,2,5,10,5,2,11,7,6,-1},
    {7,2,3,7,6,2,5,4,9,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,0,8,6,0,6,2,6,8,7,-1,-1,-1,-1},
    {3,6,2,3,7,6,1,5,0,5,4,0,-1,-1,-1,-1},
    {6,2,8,6,8,7,2,1,8,4,8,5,1,5,8,-1},
    {9,5,4,10,1,6,1,7,6,1,3,7,-1,-1,-1,-1},
    {1,6,10,1,7,6,1,0,7,8,7,0,9,5,4,-1},
    {4,0,10,4,10,5,0,3,10,6,10,7,3,7,10,-1},
    {7,6,10,7,10,8,5,4,10,4,8,10,-1,-1,-1,-1},
    {6,9,5,6,11,9,11,8,9,-1,-1,-1,-1,-1,-1,-1},
    {3,6,11,0,6,3,0,5,6,0,9,5,-1,-1,-1,-1},
    {0,11,8,0,5,11,0,1,5,5,6,11,-1,-1,-1,-1},
    {6,11,3,6,3,5,5,3,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,9,5,11,9,11,8,11,5,6,-1,-1,-1,-1},
    {0,11,3,0,6,11,0,9,6,5,6,9,1,2,10,-1},
    {11,8,5,11,5,6,8,0,5,10,5,2,0,2,5,-1},
    {6,11,3,6,3,5,2,10,3,10,5,3,-1,-1,-1,-1},
    {5,8,9,5,2,8,5,6,2,3,8,2,-1,-1,-1,-1},
    {9,5,6,9,6,0,0,6,2,-1,-1,-1,-1,-1,-1,-1},
    {1,5,8,1,8,0,5,6,8,3,8,2,6,2,8,-1},
    {1,5,6,2,1,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,3,6,1,6,10,3,8,6,5,6,9,8,9,6,-1},
    {10,1,0,10,0,6,9,5,0,5,6,0,-1,-1,-1,-1},
    {0,3,8,5,6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10,5,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,5,10,7,5,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,5,10,11,7,5,8,3,0,-1,-1,-1,-1,-1,-1,-1},
    {5,11,7,5,10,11,1,9,0,-1,-1,-1,-1,-1,-1,-1},
    {10,7,5,10,11,7,9,8,1,8,3,1,-1,-1,-1,-1},
    {11,1,2,11,7,1,7,5,1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,1,2,7,1,7,5,7,2,11,-1,-1,-1,-1},
    {9,7,5,9,2,7,9,0,2,2,11,7,-1,-1,-1,-1},
    {7,5,2,7,2,11,5,9,2,3,2,8,9,8,2,-1},
    {2,5,10,2,3,5,3,7,5,-1,-1,-1,-1,-1,-1,-1},
    {8,2,0,8,5,2,8,7,5,10,2,5,-1,-1,-1,-1},
    {9,0,1,5,10,3,5,3,7,3,10,2,-1,-1,-1,-1},
    {9,8,2,9,2,1,8,7,2,10,2,5,7,5,2,-1},
    {1,3,5,3,7,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,7,0,7,1,1,7,5,-1,-1,-1,-1,-1,-1,-1},
    {9,0,3,9,3,5,5,3,7,-1,-1,-1,-1,-1,-1,-1},
    {9,8,7,5,9,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {5,8,4,5,10,8,10,11,8,-1,-1,-1,-1,-1,-1,-1},
    {5,0,4,5,11,0,5,10,11,11,3,0,-1,-1,-1,-1},
    {0,1,9,8,4,10,8,10,11,10,4,5,-1,-1,-1,-1},
    {10,11,4,10,4,5,11,3,4,9,4,1,3,1,4,-1},
    {2,5,1,2,8,5,2,11,8,4,5,8,-1,-1,-1,-1},
    {0,4,11,0,11,3,4,5,11,2,11,1,5,1,11,-1},
    {0,2,5,0,5,9,2,11,5,4,5,8,11,8,5,-1},
    {9,4,5,2,11,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,5,10,3,5,2,3,4,5,3,8,4,-1,-1,-1,-1},
    {5,10,2,5,2,4,4,2,0,-1,-1,-1,-1,-1,-1,-1},
    {3,10,2,3,5,10,3,8,5,4,5,8,0,1,9,-1},
    {5,10,2,5,2,4,1,9,2,9,4,2,-1,-1,-1,-1},
    {8,4,5,8,5,3,3,5,1,-1,-1,-1,-1,-1,-1,-1},
    {0,4,5,1,0,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,4,5,8,5,3,9,0,5,0,3,5,-1,-1,-1,-1},
    {9,4,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,11,7,4,9,11,9,10,11,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,4,9,7,9,11,7,9,10,11,-1,-1,-1,-1},
    {1,10,11,1,11,4,1,4,0,7,4,11,-1,-1,-1,-1},
    {3,1,4,3,4,8,1,10,4,7,4,11,10,11,4,-1},
    {4,11,7,9,11,4,9,2,11,9,1,2,-1,-1,-1,-1},
    {9,7,4,9,11,7,9,1,11,2,11,1,0,8,3,-1},
    {11,7,4,11,4,2,2,4,0,-1,-1,-1,-1,-1,-1,-1},
    {11,7,4,11,4,2,8,3,4,3,2,4,-1,-1,-1,-1},
    {2,9,10,2,7,9,2,3,7,7,4,9,-1,-1,-1,-1},
    {9,10,7,9,7,4,10,2,7,8,7,0,2,0,7,-1},
    {3,7,10,3,10,2,7,4,10,1,10,0,4,0,10,-1},
    {1,10,2,8,7,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,9,1,4,1,7,7,1,3,-1,-1,-1,-1,-1,-1,-1},
    {4,9,1,4,1,7,0,8,1,8,7,1,-1,-1,-1,-1},
    {4,0,3,7,4,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,8,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,10,8,10,11,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,9,3,9,11,11,9,10,-1,-1,-1,-1,-1,-1,-1},
    {0,1,10,0,10,8,8,10,11,-1,-1,-1,-1,-1,-1,-1},
    {3,1,10,11,3,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,11,1,11,9,9,11,8,-1,-1,-1,-1,-1,-1,-1},
    {3,0,9,3,9,11,1,2,9,2,11,9,-1,-1,-1,-1},
    {0,2,11,8,0,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,2,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,8,2,8,10,10,8,9,-1,-1,-1,-1,-1,-1,-1},
    {9,10,2,0,9,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,8,2,8,10,0,1,8,1,10,8,-1,-1,-1,-1},
    {1,10,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,3,8,9,1,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,9,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,3,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

static const int kCorner[8][3] = {
    {0,0,0},{1,0,0},{1,0,1},{0,0,1},{0,1,0},{1,1,0},{1,1,1},{0,1,1}
};
static const int kEdgeCorner[12][2] = {
    {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
};

bool extractLevelSetSurfaceMesh(const std::vector<float>& sdf,
                                int nx, int ny, int nz,
                                float voxel,
                                const Vec3& origin,
                                SurfaceMesh& out) {
    out.clear();
    if (nx < 2 || ny < 2 || nz < 2 || voxel <= 0.0f) return false;
    if (sdf.size() != static_cast<std::size_t>(nx) * ny * nz) return false;

    auto idx = [nx, ny](int i, int j, int k) -> std::size_t {
        return static_cast<std::size_t>(i) +
               static_cast<std::size_t>(j) * nx +
               static_cast<std::size_t>(k) * nx * ny;
    };
    auto val = [&](int i, int j, int k) -> float { return sdf[idx(i, j, k)]; };
    auto pos = [&](int i, int j, int k) -> Vec3 {
        return origin + Vec3((i + 0.5f) * voxel, (j + 0.5f) * voxel, (k + 0.5f) * voxel);
    };
    auto grad = [&](int i, int j, int k) -> Vec3 {
        const int ip = std::min(i + 1, nx - 1), im = std::max(i - 1, 0);
        const int jp = std::min(j + 1, ny - 1), jm = std::max(j - 1, 0);
        const int kp = std::min(k + 1, nz - 1), km = std::max(k - 1, 0);
        return Vec3(val(ip, j, k) - val(im, j, k),
                    val(i, jp, k) - val(i, jm, k),
                    val(i, j, kp) - val(i, j, km));
    };

    const float iso = 0.0f;
    out.positions.reserve(4096);
    out.normals.reserve(4096);
    out.indices.reserve(4096);

    for (int k = 0; k < nz - 1; ++k) {
        for (int j = 0; j < ny - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                float cv[8];
                int cubeindex = 0;
                for (int c = 0; c < 8; ++c) {
                    cv[c] = val(i + kCorner[c][0], j + kCorner[c][1], k + kCorner[c][2]);
                    if (cv[c] < iso) cubeindex |= (1 << c);
                }
                const int edges = kEdgeTable[cubeindex];
                if (edges == 0) continue;

                Vec3 cp[8];
                Vec3 cg[8];
                for (int c = 0; c < 8; ++c) {
                    const int ci = i + kCorner[c][0];
                    const int cj = j + kCorner[c][1];
                    const int ck = k + kCorner[c][2];
                    cp[c] = pos(ci, cj, ck);
                    cg[c] = grad(ci, cj, ck);
                }

                Vec3 ep[12], en[12];
                for (int e = 0; e < 12; ++e) {
                    if (!(edges & (1 << e))) continue;
                    const int a = kEdgeCorner[e][0], b = kEdgeCorner[e][1];
                    const float va = cv[a], vb = cv[b];
                    float t = (std::fabs(vb - va) > 1e-12f) ? (iso - va) / (vb - va) : 0.5f;
                    if (t < 0.0f) t = 0.0f;
                    else if (t > 1.0f) t = 1.0f;
                    ep[e] = cp[a] + (cp[b] - cp[a]) * t;
                    en[e] = cg[a] + (cg[b] - cg[a]) * t;
                }

                const int* tri = kTriTable[cubeindex];
                for (int t = 0; tri[t] != -1; t += 3) {
                    const int e0 = tri[t], e1 = tri[t + 1], e2 = tri[t + 2];
                    const uint32_t base = static_cast<uint32_t>(out.positions.size());
                    out.positions.push_back(ep[e0]);
                    out.positions.push_back(ep[e2]);
                    out.positions.push_back(ep[e1]);
                    auto unit = [](const Vec3& nrm) {
                        const float len = nrm.length();
                        return (len > 1e-8f) ? nrm * (1.0f / len) : Vec3(0.0f, 1.0f, 0.0f);
                    };
                    out.normals.push_back(unit(en[e0]));
                    out.normals.push_back(unit(en[e2]));
                    out.normals.push_back(unit(en[e1]));
                    out.indices.push_back(base);
                    out.indices.push_back(base + 1);
                    out.indices.push_back(base + 2);
                }
            }
        }
    }

    return !out.indices.empty();
}

bool findDomainMut(SceneData& scene,
                   const std::string& domain_name,
                   std::size_t& out_sys,
                   std::size_t& out_dom,
                   std::string& error) {
    if (domain_name.empty()) {
        error = "domain name is required";
        return false;
    }
    for (std::size_t s = 0; s < scene.particle_systems.size(); ++s) {
        auto& sys = scene.particle_systems[s];
        if (!sys.runtime) continue;
        const auto& descs = sys.runtime->gridDomains();
        for (std::size_t d = 0; d < descs.size(); ++d) {
            if (descs[d].name == domain_name) {
                out_sys = s;
                out_dom = d;
                return true;
            }
        }
    }
    error = "no simulation domain named '" + domain_name + "'";
    return false;
}

Vec2 boxProjectUv(const Vec3& p, const Vec3& n) {
    const float ax = std::fabs(n.x);
    const float ay = std::fabs(n.y);
    const float az = std::fabs(n.z);
    if (ay >= ax && ay >= az) return Vec2(p.x, p.z);
    if (ax >= ay && ax >= az) return Vec2(p.z, p.y);
    return Vec2(p.x, p.y);
}

int resolveCommitMaterial(const SimulationGridDomainDesc& desc, int requested) {
    if (requested >= 0) return requested;
    if (desc.fluid_surface_material_id >= 0) return desc.fluid_surface_material_id;
    if (desc.fluid_particle_material_id >= 0) return desc.fluid_particle_material_id;
    return 0;
}

std::shared_ptr<TriangleMesh> buildFlatTriangleMesh(const SurfaceMesh& src,
                                                    const std::string& name,
                                                    uint16_t mat_id) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    mesh->geometry = std::make_shared<DNA::GeometryDetail>();

    auto& geom = *mesh->geometry;
    const std::size_t vcount = src.positions.size();
    geom.resize_vertices(vcount);
    geom.add_attribute<Vec3>("P");
    geom.add_attribute<Vec3>("P_orig");
    geom.add_attribute<Vec3>("N");
    geom.add_attribute<Vec3>("N_orig");
    geom.add_attribute<Vec2>("uv");
    geom.add_attribute<uint16_t>("materialID");

    Vec3* p = geom.get_attribute_data_mut<Vec3>("P");
    Vec3* p_orig = geom.get_attribute_data_mut<Vec3>("P_orig");
    Vec3* n = geom.get_attribute_data_mut<Vec3>("N");
    Vec3* n_orig = geom.get_attribute_data_mut<Vec3>("N_orig");
    Vec2* uv = geom.get_attribute_data_mut<Vec2>("uv");
    uint16_t* mats = geom.get_attribute_data_mut<uint16_t>("materialID");

    for (std::size_t i = 0; i < vcount; ++i) {
        const Vec3& pos = src.positions[i];
        const Vec3& nrm = i < src.normals.size() ? src.normals[i] : Vec3(0.0f, 1.0f, 0.0f);
        if (p) p[i] = pos;
        if (p_orig) p_orig[i] = pos;
        if (n) n[i] = nrm;
        if (n_orig) n_orig[i] = nrm;
        if (uv) uv[i] = boxProjectUv(pos, nrm);
        if (mats) mats[i] = mat_id;
    }
    geom.indices.assign(src.indices.begin(), src.indices.end());
    mesh->build_local_bvh();
    return mesh;
}

void markSceneGeometryUpdated() {
    g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
    g_geometry_dirty = true;
    g_bvh_rebuild_pending = true;
    g_viewport_raster_rebuild_pending = true;
    g_vulkan_rebuild_pending = true;
    g_optix_rebuild_pending = true;
}

template <class T>
bool writePod(std::ostream& os, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>, "snapshot POD must be trivially copyable");
    os.write(reinterpret_cast<const char*>(&val), sizeof(T));
    return os.good();
}

template <class T>
bool readPod(std::istream& is, T& val) {
    static_assert(std::is_trivially_copyable_v<T>, "snapshot POD must be trivially copyable");
    is.read(reinterpret_cast<char*>(&val), sizeof(T));
    return is.good();
}

template <class T>
bool writeVector(std::ostream& os, const std::vector<T>& vec) {
    static_assert(std::is_trivially_copyable_v<T>, "snapshot column must be trivially copyable");
    const uint64_t count = static_cast<uint64_t>(vec.size());
    if (!writePod(os, count)) return false;
    if (count > 0) {
        os.write(reinterpret_cast<const char*>(vec.data()),
                 static_cast<std::streamsize>(count * sizeof(T)));
    }
    return os.good();
}

template <class T>
bool readVector(std::istream& is, std::vector<T>& vec, std::size_t max_count) {
    static_assert(std::is_trivially_copyable_v<T>, "snapshot column must be trivially copyable");
    uint64_t count = 0;
    if (!readPod(is, count)) return false;
    if (count > max_count) return false;
    vec.resize(static_cast<std::size_t>(count));
    if (count > 0) {
        is.read(reinterpret_cast<char*>(vec.data()),
                static_cast<std::streamsize>(count * sizeof(T)));
    }
    return is.good();
}

} // namespace

bool commitDomainOutcome(SceneData& scene,
                         const std::string& domain_name,
                         const DomainOutcomeCommitOptions& opts,
                         nlohmann::json& out,
                         std::string& error) {
    std::size_t sys_idx = 0;
    std::size_t dom_idx = 0;
    if (!findDomainMut(scene, domain_name, sys_idx, dom_idx, error)) {
        return false;
    }

    auto& sys = scene.particle_systems[sys_idx];
    auto& runtime = *sys.runtime;
    auto& descs = runtime.gridDomains();
    auto& states = runtime.gridDomainStatesMutable();
    if (dom_idx >= descs.size() || dom_idx >= states.size()) {
        error = "domain state out of range for '" + domain_name + "'";
        return false;
    }

    auto& desc = descs[dom_idx];
    runtime.syncDomainParticlesToHost(dom_idx, &scene.getSimulationWorld().compute());
    auto& state = states[dom_idx];
    if (!state.valid) {
        error = "domain '" + domain_name + "' is not built (invalid state)";
        return false;
    }
    if (state.particles.empty()) {
        error = "domain '" + domain_name + "' has no live particles to commit";
        return false;
    }

    const std::string target_name = opts.object_name.empty()
        ? (domain_name + "_Committed")
        : opts.object_name;
    if (scene.isEditorPendingDeleteObjectName(target_name)) {
        error = "target object '" + target_name + "' is pending deletion";
        return false;
    }

    std::size_t replace_slot = scene.world.objects.size();
    for (std::size_t i = 0; i < scene.world.objects.size(); ++i) {
        const auto& obj = scene.world.objects[i];
        if (!obj) continue;
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == target_name) {
                replace_slot = i;
                break;
            }
        }
    }
    if (replace_slot < scene.world.objects.size() && !opts.replace_existing) {
        error = "scene object '" + target_name + "' already exists (set replace_existing=true)";
        return false;
    }

    LevelSetParams ls = desc.fluid_level_set_params;
    if (opts.resolution_multiplier > 0) {
        ls.surface_resolution_multiplier = std::clamp(opts.resolution_multiplier, 1, 4);
    }
    if (opts.smoothing_iterations >= 0) {
        ls.smoothing_iterations = std::min(opts.smoothing_iterations, 32);
    }
    ls.anisotropy_enabled = opts.anisotropy_enabled;
    ls.gpu_build = false; // Readback-free host reconstruction from canonical state.particles

    const FluidSim::FluidGrid& grid = liquidGrid(state);
    std::vector<float> sdf;
    LevelSetStats stats;
    if (!buildLevelSet(state.particles, grid, ls, sdf, &stats)) {
        error = "failed to build level-set SDF for '" + domain_name + "'";
        return false;
    }

    SurfaceMesh surface_mesh;
    if (!extractLevelSetSurfaceMesh(
            sdf, stats.eff_nx, stats.eff_ny, stats.eff_nz, stats.eff_voxel,
            grid.origin, surface_mesh)) {
        error = "domain '" + domain_name + "' produced an empty surface mesh";
        return false;
    }

    const int mat_id = std::clamp(resolveCommitMaterial(desc, opts.material_id), 0, 65535);
    auto mesh = buildFlatTriangleMesh(surface_mesh, target_name, static_cast<uint16_t>(mat_id));
    if (!mesh || !mesh->geometry || mesh->geometry->indices.empty()) {
        error = "failed to construct committed TriangleMesh";
        return false;
    }

    Vec3 bmin(1.0e30f, 1.0e30f, 1.0e30f);
    Vec3 bmax(-1.0e30f, -1.0e30f, -1.0e30f);
    for (const Vec3& v : surface_mesh.positions) {
        bmin = Vec3::min(bmin, v);
        bmax = Vec3::max(bmax, v);
    }

    if (replace_slot < scene.world.objects.size()) {
        scene.world.objects[replace_slot] = mesh;
    } else {
        scene.world.objects.push_back(mesh);
    }
    markSceneGeometryUpdated();

    bool gpu_released = false;
    bool cleared = false;
    if (opts.retire_domain) {
        scene.retireDomainSurfaceRepresentation(sys, dom_idx);
        std::string dormant_err;
        DomainScheduler::requestDormant(scene, domain_name, /*force_manual=*/true, dormant_err);
        gpu_released = runtime.releaseGridDomainBuffers(
            dom_idx, &scene.getSimulationWorld().compute());
        if (opts.clear_particles) {
            state.particles.clear();
            state.foam.clear();
            ++state.version;
            cleared = true;
        }
        desc.enabled = false;
    }

    out = {
        {"ok", true},
        {"domain", domain_name},
        {"object_name", target_name},
        {"material_id", mat_id},
        {"vertices", surface_mesh.positions.size()},
        {"triangles", surface_mesh.triangleCount()},
        {"retired", opts.retire_domain},
        {"cleared_particles", cleared},
        {"gpu_buffers_released", gpu_released},
        {"bounds_min", {bmin.x, bmin.y, bmin.z}},
        {"bounds_max", {bmax.x, bmax.y, bmax.z}}
    };
    return true;
}

bool saveDomainSnapshot(SceneData& scene,
                        const std::string& domain_name,
                        const std::string& path,
                        nlohmann::json& out,
                        std::string& error) {
    if (path.empty()) {
        error = "snapshot path is required";
        return false;
    }
    std::size_t sys_idx = 0;
    std::size_t dom_idx = 0;
    if (!findDomainMut(scene, domain_name, sys_idx, dom_idx, error)) {
        return false;
    }
    auto& runtime = *scene.particle_systems[sys_idx].runtime;
    runtime.syncDomainParticlesToHost(dom_idx, &scene.getSimulationWorld().compute());
    const auto& descs = runtime.gridDomains();
    const auto& states = runtime.gridDomainStates();
    if (dom_idx >= descs.size() || dom_idx >= states.size()) {
        error = "domain state out of range";
        return false;
    }
    const auto& desc = descs[dom_idx];
    const auto& state = states[dom_idx];
    if (!state.valid) {
        error = "domain '" + domain_name + "' is not built";
        return false;
    }

    const std::filesystem::path fs_path(path);
    std::error_code ec;
    if (fs_path.has_parent_path()) {
        std::filesystem::create_directories(fs_path.parent_path(), ec);
    }

    std::ofstream os(fs_path, std::ios::binary | std::ios::trunc);
    if (!os.is_open()) {
        error = "cannot open snapshot for writing: " + path;
        return false;
    }

    const FluidSim::FluidGrid& gas = gasGrid(state);
    const bool has_particles = !state.particles.empty();
    const bool has_dem_bonds =
        !state.particles.dem_bonds.nodes.empty() || !state.particles.dem_bonds.edges.empty();
    const bool has_gas_grid = state.gas_lane_enabled && !gas.density.empty();
    const uint32_t flags = (has_particles ? kFlagParticles : 0u) |
                           (has_dem_bonds ? kFlagDemBonds : 0u) |
                           (has_gas_grid ? kFlagGasGrid : 0u);

    os.write(kSnapshotMagic, sizeof(kSnapshotMagic));
    bool ok = os.good() &&
        writePod(os, kSnapshotVersion) &&
        writePod(os, flags) &&
        writePod(os, state.bounds_min) &&
        writePod(os, state.bounds_max) &&
        writePod(os, state.resolution_x) &&
        writePod(os, state.resolution_y) &&
        writePod(os, state.resolution_z) &&
        writePod(os, state.voxel_size) &&
        writePod(os, state.render_physical_time) &&
        writePod(os, state.version) &&
        writePod(os, state.particles.next_particle_id) &&
        writePod(os, state.particles.uvw_step) &&
        writePod(os, state.particles.uvw_refresh_period) &&
        writePod(os, static_cast<uint64_t>(state.particles.size()));

    if (ok && has_particles) {
        state.particles.forEachStorageColumn([&](const auto& col) {
            if (ok) ok = writeVector(os, col);
        });
    }
    if (ok && has_dem_bonds) {
        ok = DemBond::writeCache(os, state.particles.dem_bonds);
    }
    if (ok && has_gas_grid) {
        ok = writePod(os, gas.nx) &&
             writePod(os, gas.ny) &&
             writePod(os, gas.nz) &&
             writePod(os, gas.voxel_size) &&
             writePod(os, gas.origin) &&
             writeVector(os, gas.density) &&
             writeVector(os, gas.temperature) &&
             writeVector(os, gas.fuel) &&
             writeVector(os, gas.interaction) &&
             writeVector(os, gas.vel_x) &&
             writeVector(os, gas.vel_y) &&
             writeVector(os, gas.vel_z);
    }
    os.flush();
    const std::streamoff bytes = os.tellp();
    if (!ok || !os.good()) {
        error = "failed writing snapshot to '" + path + "'";
        return false;
    }

    (void)desc;
    out = {
        {"ok", true},
        {"operation", "save"},
        {"domain", domain_name},
        {"path", path},
        {"particle_count", state.particles.size()},
        {"has_mpm_sidecars", !state.particles.granular_deformation_col0.empty()},
        {"has_dem_bonds", has_dem_bonds},
        {"has_gas_grid", has_gas_grid},
        {"bytes", bytes > 0 ? static_cast<uint64_t>(bytes) : 0ull}
    };
    return true;
}

bool loadDomainSnapshot(SceneData& scene,
                        const std::string& domain_name,
                        const std::string& path,
                        nlohmann::json& out,
                        std::string& error) {
    if (path.empty()) {
        error = "snapshot path is required";
        return false;
    }
    std::size_t sys_idx = 0;
    std::size_t dom_idx = 0;
    if (!findDomainMut(scene, domain_name, sys_idx, dom_idx, error)) {
        return false;
    }
    auto& runtime = *scene.particle_systems[sys_idx].runtime;
    auto& descs = runtime.gridDomains();
    auto& states = runtime.gridDomainStatesMutable();
    if (dom_idx >= descs.size() || dom_idx >= states.size()) {
        error = "domain state out of range";
        return false;
    }

    std::ifstream is(std::filesystem::path(path), std::ios::binary);
    if (!is.is_open()) {
        error = "cannot open snapshot for reading: " + path;
        return false;
    }

    char magic[8]{};
    is.read(magic, sizeof(magic));
    if (!is.good() || std::memcmp(magic, kSnapshotMagic, sizeof(kSnapshotMagic)) != 0) {
        error = "invalid domain snapshot header in '" + path + "'";
        return false;
    }

    uint32_t version = 0;
    uint32_t flags = 0;
    Vec3 bounds_min;
    Vec3 bounds_max;
    int rx = 0, ry = 0, rz = 0;
    float voxel_size = 0.0f;
    double physical_time = 0.0;
    uint64_t state_version = 0;
    uint64_t next_particle_id = 1;
    uint32_t uvw_step = 0;
    int uvw_refresh_period = 240;
    uint64_t particle_count = 0;

    bool ok = readPod(is, version) &&
              version == kSnapshotVersion &&
              readPod(is, flags) &&
              readPod(is, bounds_min) &&
              readPod(is, bounds_max) &&
              readPod(is, rx) &&
              readPod(is, ry) &&
              readPod(is, rz) &&
              readPod(is, voxel_size) &&
              readPod(is, physical_time) &&
              readPod(is, state_version) &&
              readPod(is, next_particle_id) &&
              readPod(is, uvw_step) &&
              readPod(is, uvw_refresh_period) &&
              readPod(is, particle_count);

    if (!ok || rx <= 0 || ry <= 0 || rz <= 0 || voxel_size <= 0.0f) {
        error = "corrupt domain snapshot metadata in '" + path + "'";
        return false;
    }

    constexpr std::size_t kMaxParticles = 50000000u;
    constexpr std::size_t kMaxGridFloats = 100000000u;
    if (particle_count > kMaxParticles) {
        error = "snapshot particle_count exceeds limit";
        return false;
    }

    FluidParticles loaded_particles;
    loaded_particles.next_particle_id = next_particle_id;
    loaded_particles.uvw_step = uvw_step;
    loaded_particles.uvw_refresh_period = uvw_refresh_period;

    if ((flags & kFlagParticles) != 0u) {
        loaded_particles.forEachStorageColumn([&](auto& col) {
            if (!ok) return;
            ok = readVector(is, col, static_cast<std::size_t>(particle_count));
            if (ok && !col.empty() && col.size() != static_cast<std::size_t>(particle_count)) {
                ok = false;
            }
        });
    }
    if (ok && (flags & kFlagDemBonds) != 0u) {
        ok = DemBond::readCache(is, loaded_particles.particle_id, loaded_particles.dem_bonds);
    }

    int gnx = 0, gny = 0, gnz = 0;
    float gvoxel = 0.0f;
    Vec3 gorigin;
    std::vector<float> g_density, g_temp, g_fuel, g_inter, g_vx, g_vy, g_vz;
    if (ok && (flags & kFlagGasGrid) != 0u) {
        ok = readPod(is, gnx) &&
             readPod(is, gny) &&
             readPod(is, gnz) &&
             readPod(is, gvoxel) &&
             readPod(is, gorigin) &&
             readVector(is, g_density, kMaxGridFloats) &&
             readVector(is, g_temp, kMaxGridFloats) &&
             readVector(is, g_fuel, kMaxGridFloats) &&
             readVector(is, g_inter, kMaxGridFloats) &&
             readVector(is, g_vx, kMaxGridFloats) &&
             readVector(is, g_vy, kMaxGridFloats) &&
             readVector(is, g_vz, kMaxGridFloats);
    }

    if (!ok) {
        error = "failed reading domain snapshot payload from '" + path + "'";
        return false;
    }

    auto& desc = descs[dom_idx];
    runtime.syncDomainParticlesToHost(dom_idx, &scene.getSimulationWorld().compute());
    auto& state = states[dom_idx];
    runtime.releaseGridDomainBuffers(dom_idx, &scene.getSimulationWorld().compute());

    desc.enabled = true;
    state.valid = true;
    state.bounds_min = bounds_min;
    state.bounds_max = bounds_max;
    state.resolution_x = rx;
    state.resolution_y = ry;
    state.resolution_z = rz;
    state.voxel_size = voxel_size;
    state.render_physical_time = physical_time;
    state.particles = std::move(loaded_particles);
    state.foam.clear();
    FluidSim::FluidGrid& gas = gasGrid(state);
    if ((flags & kFlagGasGrid) != 0u && gnx == rx && gny == ry && gnz == rz) {
        gas.density = std::move(g_density);
        gas.temperature = std::move(g_temp);
        gas.fuel = std::move(g_fuel);
        gas.interaction = std::move(g_inter);
        gas.vel_x = std::move(g_vx);
        gas.vel_y = std::move(g_vy);
        gas.vel_z = std::move(g_vz);
        gas.origin = gorigin;
        gas.voxel_size = gvoxel;
    }
    state.version = std::max(state.version + 1, state_version + 1);
    (void)DomainScheduler::requestWake(scene, domain_name, error);
    error.clear();

    out = {
        {"ok", true},
        {"operation", "load"},
        {"domain", domain_name},
        {"path", path},
        {"particle_count", state.particles.size()},
        {"has_mpm_sidecars", !state.particles.granular_deformation_col0.empty()},
        {"has_dem_bonds",
         !state.particles.dem_bonds.nodes.empty() || !state.particles.dem_bonds.edges.empty()},
        {"has_gas_grid", (flags & kFlagGasGrid) != 0u}
    };
    return true;
}

} // namespace RayTrophiSim::Fluid
