// Private implementation included only in Renderer.cpp.
#include "../Hair/HairSurfaceFrame.h"
#include "../Hair/HairRasterLines.h"
#include "../Hair/HairRasterGpu.h"
#include "../Hair/HairGuideDynamicsRuntime.h"
#include "../Hair/HairRtPhysicsUpload.h"
#include "../Hair/HairRtBlasSplit.h"
#include "../Hair/HairRenderVisibility.h"
#include "../Hair/HairUploadPolicy.h"
#include "../Hair/HairRasterPoseHandoff.h"
#include "Core/RenderStateManager.h"

void Renderer::uploadHairToGPU() {
    RTPERF_FRAME_SCOPE("render.hair.upload");
    if (!m_backend) return;

    extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
    auto* vpb = dynamic_cast<Backend::VulkanBackendAdapter*>(g_viewport_backend.get());
    auto* vulkanBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(m_backend);
#ifndef RT_PLAYER
    const bool rasterActive=vpb&&!Hair::UploadPolicy::forceRT()&&ui.viewport_settings.shading_mode!=2;
#else
    // Player has no editor line overlay; keep its existing RT hair producer.
    const bool rasterActive=false;
#endif
    const auto frameToken=hairSystem.dynamicsFrame();
    auto& route=Hair::UploadPolicy::state(this,m_backend);
    if(rasterActive&&vulkanBackend)route.defer();
    const auto* hf=Hair::RasterPoseHandoff::active;const bool orderedRt=hf&&hf->rt&&!rasterActive&&vulkanBackend;
    if((rasterActive||orderedRt)&&Hair::RasterPoseHandoff::deferUpload())return;
    if(!rasterActive||!Hair::GpuGuideGoal::ordered())Hair::GpuGuideGoal::syncAll(hairSystem);
    if(!Hair::GuideDynamics::gpuOrdered()||(!rasterActive&&!orderedRt))Hair::GuideDynamics::syncAll(hairSystem);
    if(!rasterActive&&vulkanBackend&&route.skipRT(frameToken,vulkanBackend->hairGpuActive()))return;
    auto displayColor = [](const Hair::HairGroom& groom) {
        // Compute display color from the groom's material
        const auto& mat = groom.material;
        float cr, cg, cb;
        if (mat.colorMode == Hair::HairMaterialParams::ColorMode::MELANIN) {
            float eu = mat.melanin * (1.0f - mat.melaninRedness);
            float ph = mat.melanin * mat.melaninRedness;
            cr = std::exp(-(eu * 0.506f + ph * 0.343f) * 0.5f);
            cg = std::exp(-(eu * 0.841f + ph * 0.733f) * 0.5f);
            cb = std::exp(-(eu * 1.653f + ph * 1.924f) * 0.5f);
        } else if (mat.colorMode == Hair::HairMaterialParams::ColorMode::ABSORPTION) {
            cr = std::exp(-mat.absorptionCoefficient.x * 0.5f);
            cg = std::exp(-mat.absorptionCoefficient.y * 0.5f);
            cb = std::exp(-mat.absorptionCoefficient.z * 0.5f);
        } else {
            cr = mat.color.x;
            cg = mat.color.y;
            cb = mat.color.z;
        }
        // Apply tint
        if (mat.tint > 0.0f) {
            float t = std::min(mat.tint, 1.0f);
            cr = cr * (1.0f - t) + mat.tintColor.x * t;
            cg = cg * (1.0f - t) + mat.tintColor.y * t;
            cb = cb * (1.0f - t) + mat.tintColor.z * t;
        }
        return Vec3(cr,cg,cb);
    };
    // ── Raster viewport hair line overlay ────────────────────────────────────
    // g_viewport_backend is the VulkanViewportBackend used for Solid/Matcap display.
    //
    // ONLY built for the raster viewport modes. This used to run unconditionally on every
    // hair upload — including in Rendered mode, where the line buffer it fills is never
    // drawn — and it regenerates every procedural child as line vertices, which is tens of
    // MB and a full pass over the groom. The Solid/Matcap transition in Main.cpp calls
    // uploadHairToGPU() again *after* switching the mode, so the overlay is still built
    // exactly when it becomes visible.
    {
        static thread_local Hair::RasterLines::Cache rasterBinding;
        bool bindingUsed=false;
        if (rasterActive) {
            RTPERF_FRAME_SCOPE("render.hair.raster_lines");
            const auto groomNames = Hair::RenderVisibility::names(hairSystem);
            bool gpuDone=false;
            {
                RTPERF_FRAME_SCOPE("render.hair.raster_pack_submit");
                auto attempt=[&](bool allowGather){
                Hair::RasterGpu::Batch batch;batch.allowGather=allowGather;
                bool valid=true;
                {
                RTPERF_FRAME_SCOPE("render.hair.raster_gpu_pack");
                for(const auto& name:groomNames){
                    const auto* g=hairSystem.getGroom(name);
                    if(!g||!g->isVisible||g->guides.empty())continue;
                    const uint32_t kids=hideInterpolatedHair?0u:g->params.interpolatedPerGuide;
                    const auto color=displayColor(*g);
                    Hair::ChildSurface::Surface empty;
                    const auto& surf=kids?Hair::ChildSurface::frameSurface(hairSystem,*g,&finalBoneMatrices,allowGather?Hair::ChildSurface::SurfaceNeed::Raster:Hair::ChildSurface::SurfaceNeed::Full):empty;
                    const bool goal=allowGather&&(Hair::GpuGuideGoal::has(hairSystem,name)||(Hair::GpuGuideGoal::ordered()&&std::getenv("RAYTROPHI_HAIR_GOAL_VERIFY")&&surf.rasterGoalRecords));
                    if(!batch.append(*g,surf,kids,54321u+uint32_t(name.length()),color.x,color.y,color.z,goal,allowGather?Hair::GuideDynamics::gpuView(hairSystem,name):Hair::GpuPhysics::View{})){valid=false;break;}
                }
                } // pack
                const bool used=!batch.gathers.empty()||!batch.physics.empty();
                return std::pair{valid&&batch.upload(*vpb),used};
                };
                auto result=attempt(true);gpuDone=result.first;
                if(!gpuDone&&(result.second||Hair::GpuGuideGoal::any(hairSystem))){Hair::GpuGuideGoal::syncAll(hairSystem);Hair::GuideDynamics::syncAll(hairSystem);gpuDone=attempt(false).first;}
            }
            if (!gpuDone) {
            Hair::GpuGuideGoal::syncAll(hairSystem);Hair::GuideDynamics::syncAll(hairSystem);
            std::vector<float> lineVerts;
            for (const auto& gName : groomNames) {
                const Hair::HairGroom* groom = hairSystem.getGroom(gName);
                if (!groom || !groom->isVisible || groom->guides.empty()) continue;
                const Matrix4x4& xf = groom->transform;
                const uint32_t vpChildren = hideInterpolatedHair ? 0u : groom->params.interpolatedPerGuide;
                const uint32_t vpBaseSeed = 54321u + static_cast<uint32_t>(gName.length());

                const auto& mat = groom->material;
                const auto color = displayColor(*groom);
                const float cr=color.x,cg=color.y,cb=color.z;

                auto emitLines = [&](const Hair::HairStrand& strand) {
                    const auto& pts = strand.points;
                    const size_t n = pts.size();
                    if (n < 2) return;
                    float sr = cr, sg = cg, sb = cb;
                    if (strand.hasCoatColor) {
                        sr = strand.coatColor.x;
                        sg = strand.coatColor.y;
                        sb = strand.coatColor.z;
                        if (mat.tint > 0.0f) {
                            float t = std::min(mat.tint, 1.0f);
                            sr = sr * (1.0f - t) + mat.tintColor.x * t;
                            sg = sg * (1.0f - t) + mat.tintColor.y * t;
                            sb = sb * (1.0f - t) + mat.tintColor.z * t;
                        }
                    }
                    const float invN = 1.0f / float(n - 1);
                    for (size_t i = 0; i + 1 < n; ++i) {
                        Vec3 p0 = xf.transform_point(pts[i].position);
                        Vec3 p1 = xf.transform_point(pts[i + 1].position);
                        // 8 floats per vertex: pos(3) + vcoord(1) + thickness(1) + color(3)
                        lineVerts.insert(lineVerts.end(),
                            { p0.x, p0.y, p0.z, float(i)     * invN, groom->params.rootRadius * 2.0f, sr, sg, sb,
                              p1.x, p1.y, p1.z, float(i + 1) * invN, groom->params.rootRadius * 2.0f, sr, sg, sb });
                    }
                };

                if (vpChildren > 0u) {
                    const auto& surface=Hair::ChildSurface::frameSurface(hairSystem,*groom,&finalBoneMatrices);
                    const size_t children = groom->guides.size() * size_t(vpChildren);
                    const size_t points = groom->params.pointsPerStrand;
                    // Pre-sized blocks are a speed path, not a new memory
                    // requirement for very sparse or exceptionally large imports.
                    const bool boundedStream = points >= 2 && children <= (size_t(512) << 20) / 64 / (points - 1);
                    if (surface.valid() && boundedStream) {
                        // At most one dense groom. Avoid persistent allocations for small
                        // grooms or an unbounded cache for arbitrary imported projects.
                        const bool retain = !bindingUsed && children>=131072 && children<=1048576
                            && surface.vertices.size()<=262144 && surface.faces.size()<=262144 && surface.nodes.size()<=65536;
                        bindingUsed |= retain;
                        Hair::RasterLines::emitChildren(lineVerts,*groom,surface,retain?&rasterBinding:nullptr,
                            vpBaseSeed,cr,cg,cb);
                        continue;
                    }
                    Hair::HairStrand childBuf;
                    for (size_t gi = 0; gi < groom->guides.size(); ++gi) {
                        const Hair::HairStrand& guide = groom->guides[gi];
                        if (guide.points.size() < 2) continue;
                        for (uint32_t c = 0; c < vpChildren; ++c) {
                            Hair::ChildSurface::generate(childBuf, *groom, surface, static_cast<uint32_t>(gi), c, vpBaseSeed);
                            emitLines(childBuf);
                        }
                    }
                } else {
                    for (const auto& strand : groom->guides) emitLines(strand);
                }
            }
            {
                RTPERF_FRAME_SCOPE("render.hair.raster_transfer");
                vpb->uploadHairViewportLines(lineVerts, uint32_t(lineVerts.size() / 8));
            }
            } // CPU fallback only
        }
        if(!bindingUsed)rasterBinding.release();
    }

    // ── Vulkan path ──────────────────────────────────────────────────────────
    if (vulkanBackend && rasterActive) {
        RTPERF_FRAME_SCOPE("render.hair.rt_deferred");
        return;
    }
    if (vulkanBackend) {
        RTPERF_FRAME_SCOPE("render.hair.rt_upload");
        route.publishRT(frameToken);
        const bool noHair = (hairSystem.getTotalStrandCount() == 0);
        auto groomNames = Hair::RenderVisibility::names(hairSystem);

        bool hasVisibleHair = false;
        for (const auto& name : groomNames) {
            const Hair::HairGroom* groom = hairSystem.getGroom(name);
            if (!groom || !groom->isVisible) continue;

            const auto& srcStrands = (!groom->interpolated.empty() && !hideInterpolatedHair)
                ? groom->interpolated : groom->guides;
            if (!srcStrands.empty()) {
                hasVisibleHair = true;
                break;
            }
        }

        // Only tear hair down when there is genuinely none left. This used to run
        // unconditionally — including when hair WAS present — which destroyed the hair
        // BLAS and invalidated the topology signature on every single upload, so
        // uploadHairStrands could never take its in-place refit path and every brush dab
        // paid a full vkDeviceWaitIdle + BLAS teardown + rebuild. uploadHairStrands does
        // its own clear when the topology actually changed.
        if (noHair || !hasVisibleHair) {
            vulkanBackend->clearHairGeometry(true);
            vulkanBackend->resetAccumulation();
            return;
        }

        // Build the per-groom hair material (shared by the GPU and CPU paths).
        auto buildHairMaterial = [&](const Hair::HairGroom* groom, uint32_t groomIndex) {
            const auto& mp = groom->material;
            Backend::IBackend::HairMaterialData mat;
            mat.color = mp.color;                 mat.melanin = mp.melanin;
            mat.melaninRedness = mp.melaninRedness; mat.roughness = mp.roughness;
            mat.radialRoughness = mp.radialRoughness; mat.ior = mp.ior;
            mat.cuticleAngle = mp.cuticleAngle * 3.14159f / 180.0f;
            mat.colorMode = Hair::CinematicLighting::packTransfer(
                (int)mp.colorMode,Hair::CinematicLighting::get(hairSystem,groom->name));
            mat.absorption = mp.absorptionCoefficient;
            mat.specularTint = mp.specularTint;   mat.diffuseSoftness = mp.diffuseSoftness;
            mat.selfShadow = mp.selfShadow;       mat.tint = mp.tint;
            mat.tintColor = mp.tintColor;         mat.coat = mp.coat;
            mat.coatTint = mp.coatTint;           mat.emission = mp.emission;
            mat.emissionStrength = mp.emissionStrength;
            mat.enableRootTipGradient = mp.enableRootTipGradient;
            mat.tipColor = mp.tipColor;           mat.rootTipBalance = mp.rootTipBalance;
            mat.randomHue = mp.randomHue;         mat.randomValue = mp.randomValue;
            if (mp.customAlbedoTexture && mp.customAlbedoTexture->is_loaded())
                mat.albedoTexture = reinterpret_cast<int64_t>(mp.customAlbedoTexture.get());
            if (mp.customRoughnessTexture && mp.customRoughnessTexture->is_loaded())
                mat.roughnessTexture = reinterpret_cast<int64_t>(mp.customRoughnessTexture.get());
            if (mp.colorMode == Hair::HairMaterialParams::ColorMode::ROOT_UV_MAP && mat.albedoTexture == -1) {
                auto& matMgr = MaterialManager::getInstance();
                const auto& all_mats = matMgr.getAllMaterials();
                int scalpMatID = groom->params.defaultMaterialID;
                if (scalpMatID >= 0 && (size_t)scalpMatID < all_mats.size()) {
                    const auto& scalpMat = all_mats[scalpMatID];
                    if (scalpMat) {
                        if (scalpMat->albedoProperty.texture && scalpMat->albedoProperty.texture->is_loaded())
                            mat.scalpAlbedoTexture = reinterpret_cast<int64_t>(scalpMat->albedoProperty.texture.get());
                        mat.scalpBaseColor = scalpMat->albedoProperty.color;
                    }
                }
            }
            (void)groomIndex;
            return mat;
        };

        // ── GPU expansion path (opt-in; falls back to the CPU path below) ────────
        // When the hair_expand compute pipeline is available, upload only the guide points
        // (tiny) + per-groom dispatch metadata; the GPU expands children + tessellates +
        // fills the segment/AABB buffers, and the ping-pong prepass refits the BLAS/TLAS.
        // CPU produces NO children/segments here.
        bool anyCoatColor = false;
        for (const auto& name : groomNames) {
            const Hair::HairGroom* g = hairSystem.getGroom(name);
            if (!g || !g->isVisible || g->guides.empty()) continue;
            for (const auto& s : g->guides) {
                if (s.hasCoatColor) {
                    anyCoatColor = true;
                    break;
                }
            }
            if (anyCoatColor) break;
        }
        if (vulkanBackend->hairGpuAvailable()) {
            using HairPush = VulkanRT::VulkanDevice::HairExpandPush;
            std::vector<float> guidePts;                 // vec4 flat: pos.xyz, radius (guide-major)
            std::vector<Hair::RtPhysicsUpload::Copy> physicsCopies;
            Hair::RasterGpu::Batch rtBatch;rtBatch.allowGather=false;
            bool splitPack=true,splitFailed=false;
            for(const auto& name:groomNames){const auto* g=hairSystem.getGroom(name);if(!g||!g->isVisible||g->guides.empty())continue;
                auto mesh=g->bound.meshes.size()==1?g->bound.meshes[0].lock():nullptr;
                if(!mesh||!mesh->transient||!mesh->nodeName.ends_with("__Anatomy_skin")||g->params.pointsPerStrand<4||g->params.pointsPerStrand>16||std::any_of(g->guides.begin(),g->guides.end(),[&](const auto& x){return x.points.size()!=g->params.pointsPerStrand;})){splitPack=false;break;}}
            std::vector<uint32_t> guideCoatColors;       // packedCoatColor per guide
            std::vector<HairPush> dispatches;
            std::vector<uint8_t> dynamicFlags;
            std::vector<Backend::IBackend::HairMaterialData> gpuMaterials;
            uint32_t groomIndex = 0, pointBase = 0, colorBase = 0, segBase = 0;
            bool anyDynamic = false;   // any dynamic groom → force hair BLAS MODE_BUILD (BVH health)

            {
            RTPERF_FRAME_SCOPE("render.hair.rt_pack");
            for (const auto& name : groomNames) {
                const Hair::HairGroom* groom = hairSystem.getGroom(name);
                if (!groom || !groom->isVisible || groom->guides.empty()) continue;

                const uint32_t P = groom->params.pointsPerStrand;
                const bool useBSpline = groom->params.useBSpline;
                const uint32_t extN = useBSpline ? (P + 4u) : P;
                if (P < 4 || extN < 4) continue;   // need >=4 control points for a span

                const uint32_t guideCount = (uint32_t)groom->guides.size();
                const uint32_t children   = hideInterpolatedHair ? 0u : groom->params.interpolatedPerGuide;
                const uint32_t Kmax  = useBSpline ? (1u << (std::min)(groom->params.subdivisions, 4u)) : 1u;
                const uint32_t spans = extN - 3u;
                const uint32_t kids  = children > 0u ? children : 1u;
                const uint32_t segThisGroom = guideCount * kids * spans * Kmax;

                const Matrix4x4& xf = groom->transform;
                float sx = Vec3(xf.m[0][0], xf.m[1][0], xf.m[2][0]).length();
                float sy = Vec3(xf.m[0][1], xf.m[1][1], xf.m[2][1]).length();
                float sz = Vec3(xf.m[0][2], xf.m[1][2], xf.m[2][2]).length();
                float avgScale = (sx + sy + sz) / 3.0f;

                Hair::ChildSurface::Surface empty;
                const auto& surface=children?Hair::ChildSurface::frameSurface(hairSystem,*groom,&finalBoneMatrices):empty;
                // Guide control points, raw local (pos + radius); pad short strands on legacy layout.
                const auto physics=orderedRt?Hair::GuideDynamics::gpuView(hairSystem,name):Hair::GpuPhysics::View{};
                if(splitPack){
                    if(!rtBatch.append(*groom,surface,children,54321u+uint32_t(name.length()),0,0,0,false,physics)){splitFailed=true;break;}
                }else{
                const bool borrowed=physics&&physics.size==uint64_t(guideCount)*P*16;
                if(borrowed){physicsCopies.push_back({physics,uint64_t(guidePts.size())*4});guidePts.resize(guidePts.size()+size_t(guideCount)*P*4);}
                else guidePts.reserve(guidePts.size() + (size_t)guideCount * P * 4);
                guideCoatColors.reserve(guideCoatColors.size() + guideCount);
                auto packU8 = [](float v) -> uint32_t {
                    float c = std::clamp(v, 0.0f, 1.0f);
                    return static_cast<uint32_t>(c * 255.0f + 0.5f) & 0xFFu;
                };
                for (const auto& g : groom->guides) {
                    uint32_t packedCoat = 0u;
                    if (g.hasCoatColor) {
                        packedCoat = packU8(g.coatColor.x)
                                   | (packU8(g.coatColor.y) << 8u)
                                   | (packU8(g.coatColor.z) << 16u)
                                   | 0xFF000000u;
                    }
                    guideCoatColors.push_back(packedCoat);
                    if(!borrowed)for (uint32_t p = 0; p < P; ++p) {
                        const Hair::HairPoint& hp = (p < g.points.size()) ? g.points[p] : g.points.back();
                        guidePts.push_back(hp.position.x);
                        guidePts.push_back(hp.position.y);
                        guidePts.push_back(hp.position.z);
                        guidePts.push_back(hp.radius);
                    }
                }

                // Surface data follows this groom's guide points; the existing descriptor
                // and ping-pong guideOffset rebasing cover both. Negative radius is an ABI
                // sentinel only, never a user-facing parameter.
                if (surface.hasSurface()) surface.append(guidePts, *groom);
                }
                HairPush pc=splitPack?rtBatch.jobs.back().pc:HairPush{};
                // Matrix4x4 is row-major (m[row][col]); GLSL mat4 is column-major.
                for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) pc.transform[c * 4 + r] = xf.m[r][c];
                pc.guideOffset      = splitPack?rtBatch.jobs.back().pc.guideOffset:pointBase;   // POINT-flat base (grooms may differ in P)
                pc.guideCount       = guideCount;
                pc.childrenPerGuide = children;
                pc.pointsPerStrand  = P;
                pc.Kmax             = Kmax;
                pc.useBSpline       = (useBSpline ? 1u : 0u)|(splitPack?0x80000000u:0u);
                if(splitPack&&rtBatch.jobs.back().rooted&&rtBatch.bindCount<0x20000000ull)
                    pc.useBSpline|=0x40000000u|(rtBatch.jobs.back().pc.useBSpline<<1u);
                pc.groomIndex       = groomIndex;
                pc.segmentBase      = segBase;
                pc.avgScale         = avgScale;
                pc.childRadius      = surface.hasSurface() ? -(std::max)(groom->params.childRadius, 0.f) - 1.f : groom->params.childRadius;
                pc.clumpiness       = groom->params.clumpiness;
                pc.frizz            = groom->params.frizz;
                pc.childBaseSeed    = 54321u + (uint32_t)name.length();
                pc.guideColorOffset = splitPack?rtBatch.jobs.back().pc.guideColorOffset:colorBase;
                dispatches.push_back(pc);
                // Micro boxes are for physically long, thin nominal segments,
                // not for every dynamic or high-point-count groom.
                const float nominalSpan=groom->params.length*avgScale/float(P-1u);
                const float nominalRadius=(std::max)(groom->params.rootRadius,groom->params.tipRadius)*avgScale;
                const bool longProxy=nominalSpan>0.008f&&nominalSpan>12.0f*nominalRadius;
                dynamicFlags.push_back((groom->params.useDynamics?1u:0u)|(longProxy?2u:0u));

                pointBase = static_cast<uint32_t>((splitPack?rtBatch.lanes.size():guidePts.size()) / 4u);
                colorBase += guideCount;
                segBase   += segThisGroom;
                anyDynamic |= groom->params.useDynamics;
                gpuMaterials.push_back(buildHairMaterial(groom, groomIndex));
                ++groomIndex;
            }

            if(splitPack&&!splitFailed){
                if(!rtBatch.finalizeRt())splitFailed=true;
                else{guidePts=rtBatch.lanes;guidePts.resize(rtBatch.fullFloats());guideCoatColors=rtBatch.colors;
                    for(const auto& c:rtBatch.physics)physicsCopies.push_back({c.source,c.offset});}
            }
            } // RT pack
            const uint32_t worstSegments = splitFailed?0:segBase;
            if (!dispatches.empty() && worstSegments > 0) {
                RTPERF_FRAME_SCOPE("render.hair.rt_transfer");
                if (!gpuMaterials.empty()) vulkanBackend->uploadHairMaterials(gpuMaterials);
                Hair::RtPhysicsUpload::Scope imports(physicsCopies,splitPack?&rtBatch:nullptr);
                Hair::RtBlasSplit::Scope partition(dynamicFlags);
                if (vulkanBackend->uploadHairGuidesGPU(guidePts, dispatches, worstSegments, anyDynamic, guideCoatColors)) {
                    static size_t s_lastGpuSeg = SIZE_MAX;
                    if (worstSegments != s_lastGpuSeg) {
                        s_lastGpuSeg = worstSegments;
                        SCENE_LOG_INFO("[Hair GPU/compute] " + std::to_string(dispatches.size())
                            + " grooms, worst-case " + std::to_string(worstSegments) + " segments");
                    }
                    return;   // GPU path handled everything (prepass refits each frame)
                }
                // uploadHairGuidesGPU failed — fall through to the CPU path below.
            }
        }

        // [FIX] Combine ALL visible grooms into ONE strand list so that only a
        // single AABB BLAS and a single segment SSBO are created.  The old
        // per-groom uploadHairStrands calls overwrote the segment SSBO on every
        // iteration, leaving only the last groom's segments in the buffer while
        // the earlier grooms' BLASes still referenced wrong segment indices.
        // Combining avoids the overwrite and eliminates extra BLAS objects.
        //
        // materialID is set to the groom index so each strand looks up the
        // correct entry in the per-groom hair material buffer.
        RTPERF_FRAME_SCOPE("render.hair.rt_cpu_fallback");
        Hair::GuideDynamics::syncAll(hairSystem);
        std::vector<Backend::HairStrandData> combinedStrands;
        std::vector<Backend::IBackend::HairMaterialData> allMaterials;

        // Pre-size: one entry per emitted strand (guides, or guides x children). Each
        // HairStrandData owns two heap vectors, so letting this array grow by doubling
        // moved hundreds of thousands of them per upload.
        {
            size_t expected = 0;
            for (const auto& name : groomNames) {
                const Hair::HairGroom* g = hairSystem.getGroom(name);
                if (!g || !g->isVisible || g->guides.empty()) continue;
                const uint32_t kids = hideInterpolatedHair ? 0u : g->params.interpolatedPerGuide;
                expected += g->guides.size() * (kids > 0u ? kids : 1u);
            }
            combinedStrands.reserve(expected);
        }

        uint32_t groomMaterialIndex = 0;
        for (const auto& name : groomNames) {
            const Hair::HairGroom* groom = hairSystem.getGroom(name);
            if (!groom || !groom->isVisible) continue;

            // Procedural interpolated children (#1, Vulkan-first): children are no longer
            // materialized in groom.interpolated — generate each child's geometry on the fly
            // from its guide via the shared generator and emit its segments here. This removes
            // the persistent millions-of-HairStrand RAM cost. hideInterpolatedHair (paint) or
            // interpolatedPerGuide==0 → render the guides themselves.
            if (groom->guides.empty()) continue;

            const Matrix4x4& transform = groom->transform;
            float sx = Vec3(transform.m[0][0], transform.m[1][0], transform.m[2][0]).length();
            float sy = Vec3(transform.m[0][1], transform.m[1][1], transform.m[2][1]).length();
            float sz = Vec3(transform.m[0][2], transform.m[1][2], transform.m[2][2]).length();
            float avgScale = (sx + sy + sz) / 3.0f;
            bool useBSpline = groom->params.useBSpline;
            const uint32_t childrenPerGuide = hideInterpolatedHair ? 0u : groom->params.interpolatedPerGuide;
            const uint32_t childBaseSeed    = 54321u + static_cast<uint32_t>(name.length());

            // Fill an EXISTING HairStrandData from a strand's local-space control points.
            // Writes through a reference so the parallel child loop below can target a
            // pre-sized slot instead of appending.
            auto fillStrand = [&](Backend::HairStrandData& sd,
                                  const std::vector<Hair::HairPoint>& pts, const Vec2& rootUV,
                                  bool hasCoat, const Vec3& coatCol) {
                if (pts.size() < 4) return;
                sd.materialID   = groomMaterialIndex;   // groom index into the hair material buffer
                sd.rootUV       = rootUV;
                sd.subdivisions = useBSpline ? groom->params.subdivisions : 0u;
                sd.hasCoatColor = hasCoat;
                sd.coatColor    = coatCol;
                sd.points.clear();
                sd.radii.clear();
                sd.points.reserve(pts.size() + (useBSpline ? 4 : 0));
                sd.radii.reserve(pts.size() + (useBSpline ? 4 : 0));

                auto addPoint = [&](const Hair::HairPoint& hp) {
                    Vec3 p = transform.transform_point(hp.position);
                    float r = std::max((hp.radius > 0.f ? hp.radius : 0.002f) * avgScale, 1e-5f);
                    sd.points.push_back(p);
                    sd.radii.push_back(r);
                };

                if (useBSpline) { addPoint(pts.front()); addPoint(pts.front()); }
                for (const auto& hp : pts) addPoint(hp);
                if (useBSpline) { addPoint(pts.back()); addPoint(pts.back()); }
            };

            auto emitStrand = [&](const Hair::HairStrand& s) {
                if (s.points.size() < 4) return;
                combinedStrands.emplace_back();
                fillStrand(combinedStrands.back(), s.points, s.rootUV, s.hasCoatColor, s.coatColor);
            };

            if (childrenPerGuide > 0u) {
                // Every child is generated from scratch here on EVERY upload — which on a
                // skinned animation is every frame — so this loop is the hot path for a
                // dense groom (guides x children strands). generateChildStrand is
                // deterministic per (guide, child) and writes only its own output, so fill
                // a pre-sized block in parallel instead of appending serially.
                const int guideCount = (int)groom->guides.size();
                const size_t base = combinedStrands.size();
                combinedStrands.resize(base + (size_t)guideCount * childrenPerGuide);
                const auto& surface=Hair::ChildSurface::frameSurface(hairSystem,*groom,&finalBoneMatrices);

                #pragma omp parallel for schedule(static)
                for (int gi = 0; gi < guideCount; ++gi) {
                    Hair::HairStrand childBuf;   // per-thread scratch; children never persist
                    const Hair::HairStrand& guide = groom->guides[gi];
                    const size_t slot0 = base + (size_t)gi * childrenPerGuide;
                    for (uint32_t c = 0; c < childrenPerGuide; ++c) {
                        Backend::HairStrandData& sd = combinedStrands[slot0 + c];
                        if (guide.points.size() < 4) continue;   // leaves an empty entry
                        Hair::ChildSurface::generate(childBuf, *groom, surface, static_cast<uint32_t>(gi), c, childBaseSeed);
                        fillStrand(sd, childBuf.points, childBuf.rootUV,
                                   childBuf.hasCoatColor, childBuf.coatColor);
                    }
                }

                // Drop the empty slots left by guides too short to emit (rare).
                combinedStrands.erase(
                    std::remove_if(combinedStrands.begin() + base, combinedStrands.end(),
                                   [](const Backend::HairStrandData& sd) { return sd.points.empty(); }),
                    combinedStrands.end());
            } else {
                for (const auto& s : groom->guides) emitStrand(s);
            }

            // Collect material for this groom
            const auto& mp = groom->material;
            Backend::IBackend::HairMaterialData mat;
            mat.color           = mp.color;
            mat.melanin         = mp.melanin;
            mat.melaninRedness  = mp.melaninRedness;
            mat.roughness       = mp.roughness;
            mat.radialRoughness = mp.radialRoughness;
            mat.ior             = mp.ior;
            mat.cuticleAngle    = mp.cuticleAngle * 3.14159f / 180.0f;
            mat.colorMode       = Hair::CinematicLighting::packTransfer(
                (int)mp.colorMode,Hair::CinematicLighting::get(hairSystem,groom->name));
            mat.absorption      = mp.absorptionCoefficient;
            mat.specularTint    = mp.specularTint;
            mat.diffuseSoftness = mp.diffuseSoftness;
            mat.selfShadow      = mp.selfShadow;
            mat.tint            = mp.tint;
            mat.tintColor       = mp.tintColor;
            mat.coat            = mp.coat;
            mat.coatTint        = mp.coatTint;
            mat.emission        = mp.emission;
            mat.emissionStrength = mp.emissionStrength;
            mat.enableRootTipGradient = mp.enableRootTipGradient;
            mat.tipColor        = mp.tipColor;
            mat.rootTipBalance  = mp.rootTipBalance;
            mat.randomHue       = mp.randomHue;
            mat.randomValue     = mp.randomValue;

            // 1. Albedo Texture
            if (mp.customAlbedoTexture && mp.customAlbedoTexture->is_loaded()) {
                mat.albedoTexture = reinterpret_cast<int64_t>(mp.customAlbedoTexture.get());
            }
            // 2. Roughness Texture
            if (mp.customRoughnessTexture && mp.customRoughnessTexture->is_loaded()) {
                mat.roughnessTexture = reinterpret_cast<int64_t>(mp.customRoughnessTexture.get());
            }
            // 3. Scalp Mesh Texture (Automatic detection for ROOT_UV_MAP mode)
            if (mp.colorMode == Hair::HairMaterialParams::ColorMode::ROOT_UV_MAP && mat.albedoTexture == -1) {
                auto& matMgr = MaterialManager::getInstance();
                const auto& all_mats = matMgr.getAllMaterials();
                int scalpMatID = groom->params.defaultMaterialID;
                if (scalpMatID >= 0 && (size_t)scalpMatID < all_mats.size()) {
                    const auto& scalpMat = all_mats[scalpMatID];
                    if (scalpMat) {
                        if (scalpMat->albedoProperty.texture && scalpMat->albedoProperty.texture->is_loaded()) {
                            mat.scalpAlbedoTexture = reinterpret_cast<int64_t>(scalpMat->albedoProperty.texture.get());
                        }
                        mat.scalpBaseColor = scalpMat->albedoProperty.color;
                    }
                }
            }

            allMaterials.push_back(mat);
            ++groomMaterialIndex;
        }

        if (!combinedStrands.empty()) {
            // Single upload call → single BLAS, single segment SSBO
            vulkanBackend->uploadHairStrands(combinedStrands, "combined_hair");
        }
        if (!allMaterials.empty()) {
            vulkanBackend->uploadHairMaterials(allMaterials);
        }

        // Only when the shape of the upload actually changes. This function runs on every
        // brush dab (15 Hz) and every animation frame, and the unconditional line buried
        // everything else in the console.
        {
            static size_t s_lastLoggedStrands = SIZE_MAX;
            static uint32_t s_lastLoggedGrooms = UINT32_MAX;
            if (combinedStrands.size() != s_lastLoggedStrands || groomMaterialIndex != s_lastLoggedGrooms) {
                s_lastLoggedStrands = combinedStrands.size();
                s_lastLoggedGrooms  = groomMaterialIndex;
                SCENE_LOG_INFO("[Hair GPU/Vulkan] " + std::to_string(groomMaterialIndex)
                    + " grooms, " + std::to_string(combinedStrands.size()) + " strands (combined)");
            }
        }
        vulkanBackend->resetAccumulation();
        return;
    }

    // ── OptiX / CUDA path ────────────────────────────────────────────────────
    if (!g_hasCUDA) return;

    auto optix_gpu = OfflineRenderBridge(m_backend);

    if (hairSystem.getTotalStrandCount() == 0) {
        if (optix_gpu) optix_gpu->clearHairGeometry();
        return;
    }
    
    // Clear previous hair states in OptiX
    if (optix_gpu) optix_gpu->clearHairGeometry();
    
    auto groomNames = Hair::RenderVisibility::names(hairSystem);
    bool first = true;
    
    for (const auto& name : groomNames) {
        std::vector<float> hairVertices4;
        std::vector<unsigned int> hairIndices;
        std::vector<uint32_t> hairStrandIDs;
        std::vector<float> hairTangents3;
        std::vector<float> hairRootUVs2;
        std::vector<float> hairStrandVs;
        size_t vertexCount = 0;
        size_t segmentCount = 0;
        Hair::HairMaterialParams matParams;
        int hairMatID = 0;
        int meshMatID = -1;
        
        // Call with all 13 arguments explicitly
        bool isSpline = hairSystem.getOptiXCurveDataByGroom(
            name,                   // 1
            hairVertices4,          // 2
            hairIndices,            // 3
            hairStrandIDs,          // 4
            hairTangents3,          // 5
            hairRootUVs2,           // 6
            hairStrandVs,           // 7
            vertexCount,            // 8
            segmentCount,           // 9
            matParams,              // 10
            hairMatID,              // 11
            meshMatID,              // 12
            !hideInterpolatedHair   // 13
        );
        
        if (segmentCount > 0) {
            // Convert to float4/float3 arrays
            std::vector<float4> vertices4(vertexCount);
            for (size_t i = 0; i < vertexCount; ++i) {
                vertices4[i] = make_float4(hairVertices4[i * 4 + 0], hairVertices4[i * 4 + 1], hairVertices4[i * 4 + 2], hairVertices4[i * 4 + 3]);
            }
            
            std::vector<float3> tangents3(segmentCount);
            for (size_t i = 0; i < segmentCount; ++i) {
                tangents3[i] = make_float3(hairTangents3[i * 3 + 0], hairTangents3[i * 3 + 1], hairTangents3[i * 3 + 2]);
            }
            
            std::vector<float2> rootUVs2(segmentCount);
            for (size_t i = 0; i < segmentCount; ++i) {
                rootUVs2[i] = make_float2(hairRootUVs2[i * 2 + 0], hairRootUVs2[i * 2 + 1]);
            }
            
            // Generate GPU Hair Material
            GpuHairMaterial hairMat = Hair::HairBSDF::convertToGpu(matParams);

            // Add this groom to OptiX
            if (optix_gpu) optix_gpu->buildHairGeometry(
                vertices4.data(),
                hairIndices.data(),
                hairStrandIDs.data(),
                tangents3.data(),
                rootUVs2.data(),
                hairStrandVs.data(),
                vertexCount,
                segmentCount,
                hairMat,
                name,
                hairMatID,
                meshMatID,
                isSpline,
                false
            );
        }
    }
    
   // SCENE_LOG_INFO("[Hair GPU] Integrated " + std::to_string(groomNames.size()) + " hair grooms into TLAS");
    m_backend->resetAccumulation();
}

void Renderer::updateHairGeometryOnGPU(bool forceRebuild) {
    if (!m_backend || !g_hasCUDA) return;
    
    // Without HairGPUManager, we always perform a full upload if anything changed.
    // In the future, we can implement a CPU-based vertex refit here.
    uploadHairToGPU();
}

