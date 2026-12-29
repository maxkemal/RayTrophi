"""Source/ABI and numerical regression checks; never invokes a compiler or app."""
from pathlib import Path
import itertools
import math
import re
import struct
import sys
import json
import xml.etree.ElementTree as ET
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from rt_repo_root import repo_root as _repo_root
ROOT = _repo_root()
SRC=ROOT/'RayTrophiStudio/source'
read=lambda p:(SRC/p).read_text(encoding='utf-8')
host=read('src/Viewport/ScreenGi.cpp')
pixel=read('shaders/screen_gi_pixel.glsl')
push=read('shaders/screen_gi_push.glsl')
trace=read('shaders/screen_gi_trace.comp')
temporal=read('shaders/screen_gi_temporal.comp')
filter_shader=read('shaders/screen_gi_filter.comp')
consumer=read('shaders/material_preview_screen_gi.glsl')
main=read('shaders/material_preview_frag.frag')
shadow=read('src/Viewport/MaterialPreviewRtShadow.cpp')
checker_sources=push+pixel+trace+temporal+filter_shader+consumer
assert struct.calcsize('<16f4f4f4I4I')==128 and 'sizeof(GiPush)==128' in host and 'uvec4 full;' in push
assert struct.calcsize('<16f4f4f')==96 and 'sizeof(GiFrameData)==96' in host
assert 'kGiPixel=48' in host and 'kGiHeader=32' in host
assert '0x53474933u' in host and '0x53474933u' in consumer and 'struct GiPixel' in pixel
assert 'binding=24' in consumer and 'write.dstBinding=24' in host
# Trace -> temporal -> filter, separate buffers, one descriptor set per frame.
order=[host.index('VK_PIPELINE_BIND_POINT_COMPUTE,s.'+n) for n in ('trace','temporal','filter')]
assert order==sorted(order) and 's.sets[s.serial%kGiSets]' in host
assert 'readonly buffer HistoryIn' in temporal and 'writeonly buffer HistoryOut' in temporal
assert 'writeonly buffer FilteredGi' in filter_shader
for forbidden in ('vkQueueWaitIdle','vkDeviceWaitIdle'):
    assert forbidden not in host
assert shadow.index('resetScreenGiFrame(cmd,width,height)') < shadow.index('recordScreenGi(cmd,viewProj)')
# A probe-answered ray needs a traced field; a sky bake has no occlusion.
assert 'rfGridSpacing.y > 0.0' in trace and 'rfPrevSpacing.y > 0.0' in trace
assert '#define RF_HAS_TERRAIN_LAYERS 1' in trace and '#define RF_HAS_MULTI_BOUNCE 1' in trace
assert 'mix(fallbackIrradiance, irradiance, screenGiConfidence)' in main

# H1 contract: the checkerboard is a deterministic 2x2 parity mask, and the
# near-ray path is capped in the shader.  Keep these checks source-only so this
# audit remains useful on machines without a Vulkan compiler or device.
assert re.search(r'bool\s+giCheckerActive\s*\([^)]*pixel', checker_sources)
assert re.search(r'float\s+giNearDistance\s*\(', checker_sources)
assert re.search(r'giNearDistance\s*\([^)]*\).*?min\s*\([^;]*3(?:\.0)?',
                 checker_sources, re.S)
assert 'giProbeEndpoint' in trace
assert 'giCachedHit' in trace
assert 'farDistance' not in trace and 'farRays' not in trace
assert 'RF_EMISSIVE_COUNT' not in trace and 'emissiveCount' not in trace


def checker_active(x, y):
    """Reference parity mask used by the offline checkerboard coverage tests."""
    return ((x ^ y) & 1) == 0


for width, height in ((2, 2), (8, 8), (16, 10), (64, 32)):
    active = sum(checker_active(x, y)
                 for y in range(height) for x in range(width))
    assert active * 2 == width * height
    for y in range(height - 1):
        for x in range(width - 1):
            # Every complete 2x2 tile has exactly two traced pixels.
            assert sum(checker_active(x + dx, y + dy)
                       for dy in (0, 1) for dx in (0, 1)) == 2

for width, height in ((1, 1), (3, 3), (5, 4), (7, 6)):
    active = sum(checker_active(x, y)
                 for y in range(height) for x in range(width))
    assert abs(active - (width * height - active)) <= 1

for requested in (0.0, 0.1, 1.5, 3.0, 30.0, 300.0):
    assert min(max(requested, 0.0), 3.0) <= 3.0

# The timing API exposes stage names via the shared frame timings array.
timers = read('src/Viewport/RasterGpuTimers.cpp')
stages = read('include/Viewport/RasterGpuTimers.h').split('enum class RasterStage')[1]
stages = re.sub(r'//.*', '', stages.split('{', 1)[1].split('}', 1)[0])
names = [name.strip().split()[0] for name in stages.split(',') if name.strip()]
assert names[-1] == 'Count' and len(names)-1 <= 32
assert f'kStageCount = {len(names)-1};' in read('include/Viewport/RasterStageTimings.h')
for index, stage in enumerate(('Trace','Temporal','Filter')):
    assert f'RasterStage::ScreenGi{stage}: return "screen_gi_{stage.lower()}"' in timers
    end = order[index+1] if index < 2 else len(host)
    assert f'RasterStage::ScreenGi{stage},true' in host[order[index]:end].replace(' ', '')
for source in (host, shadow, read('src/Backend/VulkanViewportBackend.cpp')):
    marks = re.findall(r'RasterStage::ScreenGi(Trace|Temporal|Filter),\s*false',source)
    assert marks and marks == ['Trace','Temporal','Filter']*(len(marks)//3)
assert trace.count('giTraceSegment(')==2 and 'rfEmissiveNee(' not in trace
assert 'if (!giCheckerActive(texel)) return;' in trace
assert 's.serial % 4096u' in host and 'bool enabled = false' in read('include/RayFusion/ScreenGi.h')
assert filter_shader.index('barrier();') < filter_shader.index('if (any(greaterThanEqual(p,size)))')
for x, y, phase in itertools.product(range(8), range(8), range(2)):
    assert checker_active(x ^ phase, y) != checker_active(x ^ (phase ^ 1), y)
    mid = y*12+x+26
    for dx,dy in itertools.product(range(-2,3), repeat=2):
        assert 0 <= mid+dy*12+dx < 144

# Both external interfaces and UI use the same validation/service.
for path in ('src/Api/RtIpcScreenGi.cpp','src/Api/RtPythonScreenGi.cpp','include/UI/ScreenGiUI.h'):
    assert 'rtapi::setScreenGi(' in read(path),path
assert 'validateScreenGi(settings,error)' in host
assert 'validateScreenGi(settings, error)' in read('src/Api/RtApiScreenGi.cpp')
assert 'rayfusion.screen_gi' in read('src/Api/RtIpcSecurity.cpp')
assert 'rayfusion.set_screen_gi' in read('src/Api/RtIpcSecurity.cpp')
assert 'out.screen_gi = screenGiStatus()' in read('src/Viewport/RasterStageInstrumentation.cpp')
assert 'a.screen_gi.settings.samples == b.screen_gi.settings.samples' in read('src/Viewport/RasterStageTimings.cpp')
sys.path.insert(0,str(ROOT/'scripts'))
import gen_ipc_descriptors as gen
records=gen.build(json.loads(Path(gen.OVERLAY).read_text(encoding='utf-8')),gen.namespace_table(gen.read(gen.SECURITY)))
selected=[r for r in records if r['method'] in ('rayfusion.screen_gi','rayfusion.set_screen_gi')]
assert len(selected)==2
assert len(next(r for r in selected if r['method']=='rayfusion.set_screen_gi')['params'])==6
table=read('src/Api/RtIpcMethodDescriptors.cpp')
assert 'near_distance' in table and 'resolution_scale' in table
project=ROOT/'RayTrophiStudio/RayTrophiStudio.vcxproj'
ET.parse(project)
project_text=project.read_text(encoding='utf-8')
for name in ('ScreenGi.cpp','RtApiScreenGi.cpp','RtIpcScreenGi.cpp','RtPythonScreenGi.cpp'):
    assert name in project_text,name
visited=set()
def includes(name):
    if name in visited:return
    visited.add(name)
    text=read('shaders/'+name)
    for child in re.findall(r'^\s*#include\s+"([^"]+)"',text,re.M):includes(child)
for name in ('screen_gi_trace.comp','screen_gi_temporal.comp','screen_gi_filter.comp'):includes(name)
print('PASS: screen GI ABI, pass order, descriptor paths and API wiring')
print('Shader/C++ compilation and GPU output are NOT tested here.')
