// Cold RT device after opening an RTP directly into Material. Uses actual
// packaged SPIR-V bytes and the production warmup code, without creating an RT
// image. The device spy counts creation calls/failures, not GPU execution.
#include "../../RayTrophiStudio/source/src/Backend/RtSkinningWarmup.h"
#include <iostream>
#include <stdexcept>
using namespace VulkanRT::RtSkinningWarmup;
struct Blas { bool hasSkinning; };
struct Device {
    bool ready=false, fail=false;
    int calls=0;
    std::string shapeShaderPath;
    std::vector<Blas> m_blasList;
    bool hasSkinningPipeline() const { return ready; }
    bool createSkinningPipeline(const std::vector<uint32_t>& words) {
        if(words.size()<5 || words.front()!=0x07230203u) throw std::runtime_error("SPIR-V");
        ++calls;return ready=!fail;
    }
};
std::filesystem::path Platform::executableDir() { return std::filesystem::current_path(); }
void check(bool ok) { if(!ok) throw std::runtime_error("warmup contract"); }
int main() {
    Device d;
    d.m_blasList={{false},{false}};
    check(beforeSkinnedBatch(d)==Status::Idle && d.calls==0 && d.shapeShaderPath.empty());
    d.m_blasList.push_back({true});
    check(beforeSkinnedBatch(d)==Status::Created && d.calls==1);
    check(std::filesystem::is_regular_file(d.shapeShaderPath));
    for(int i=0;i<100;++i)check(beforeSkinnedBatch(d)==Status::Ready);
    check(ensure(d,shaderDirectory())==Status::Ready && d.calls==1);
    Device cold; cold.m_blasList={{true}};cold.fail=true;
    check(beforeSkinnedBatch(cold)==Status::Failed && !cold.ready && cold.calls==1);
    check(ensure(cold,"__absent_shader_dir__")==Status::Missing && cold.calls==1);
    cold.fail=false;
    check(beforeSkinnedBatch(cold)==Status::Created && cold.calls==2);
    std::cout<<"PASS: no-skin skip, cold RT, real SPIR-V, 100 poses, render reuse, missing, failure/retry, device isolation\n";
}
