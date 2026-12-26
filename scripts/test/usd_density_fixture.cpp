// Standalone OpenVDB test data. Run in an empty scratch directory.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <filesystem>
#include <stdexcept>

int main() {
    if (std::filesystem::exists("test.vdb")) {
        throw std::runtime_error("Use an empty fixture directory");
    }
    openvdb::initialize();
    auto grid = openvdb::FloatGrid::create();
    grid->setName("density");
    grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    grid->getAccessor().setValue(openvdb::Coord(1, 2, 3), .625f);
    openvdb::io::File out("test.vdb");
    out.write(openvdb::GridPtrVec{grid});
    out.close();
}
