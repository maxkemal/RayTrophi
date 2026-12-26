"""Offline GPU check of the runtime compute kernel. No scene or renderer required."""
import pathlib
import statistics
import time
import moderngl
import numpy as np

ctx = moderngl.create_standalone_context(require=430)
source = (pathlib.Path(__file__).resolve().parents[2] /
          'RayTrophiStudio/source/shaders/tree_card_bake.comp').read_text()
source = source.replace("layout(push_constant)", "layout(std140, binding=4)")
kernel = ctx.compute_shader(source)
rng = np.random.default_rng(23)
count = 45000
tri = np.zeros((count, 28), dtype='f4')
pos = rng.uniform(-.45, .45, size=(count, 3))
pos[:, [0, 2]] *= (.47 - pos[:, 1:2])*.65
for i in range(3):
    tri[:, 8*i:8*i+3] = pos + rng.uniform(-.012, .012, (count, 3))
    tri[:, 8*i+3] = np.arange(count)%2 * .5
    tri[:, 8*i+4:8*i+7] = pos
tri.view('u4')[:, 24:] = (0, 2, 1, 128)
tex = np.array([0xff219865, 0x00ffffff], dtype='u4')
def load_glb(path):
    import io
    import json
    import struct
    from PIL import Image
    buf = pathlib.Path(path).read_bytes()
    length = struct.unpack_from('<I', buf, 12)[0]
    doc = json.loads(buf[20:20+length])
    data = memoryview(buf)[28+length:]

    def read(index, dims):
        a = doc['accessors'][index]
        v = doc['bufferViews'][a['bufferView']]
        dtype = np.dtype({5123:'<u2', 5125:'<u4', 5126:'<f4'}[a['componentType']])
        offset = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.ndarray((a['count'], dims), dtype, data, offset,
                          (v.get('byteStride', dims*dtype.itemsize), dtype.itemsize))

    meshes, palette = [], []
    for primitive in doc['meshes'][0]['primitives']:
        attrs = primitive['attributes']
        indices = read(primitive['indices'], 1).reshape(-1)
        vertices = np.concatenate([read(attrs['POSITION'], 3), read(attrs['NORMAL'], 3),
                                   read(attrs['TEXCOORD_0'], 2)], axis=1)
        values = vertices[indices][:,[0,1,2,6,3,4,5,7]]
        triangles = np.zeros((len(indices)//3, 28), dtype='f4')
        triangles[:, :24] = values.reshape(-1,24)
        mat = doc['materials'][primitive['material']]
        tex = mat['pbrMetallicRoughness']['baseColorTexture']['index']
        image = doc['images'][doc['textures'][tex]['source']]
        v = doc['bufferViews'][image['bufferView']]
        offset = v.get('byteOffset', 0)
        im = Image.open(io.BytesIO(data[offset:offset+v['byteLength']])).convert('RGBA')
        im.thumbnail((1024,1024))
        triangles.view('u4')[:,24:] = (sum(len(a) for a in palette), *im.size, 128)
        palette.append(np.array(im).view('u4').reshape(-1))
        meshes.append(triangles)
    triangles = np.concatenate(meshes)
    p = triangles[:, :24].reshape(-1, 3, 8)[:,:,:3]
    lo, hi = p.min(axis=(0,1)), p.max(axis=(0,1))
    p -= (lo+hi)*.5
    p *= .92/max(hi[1]-lo[1], 2*np.linalg.norm(p[:,:,[0,2]],axis=2).max())
    return triangles, np.concatenate(palette)


import sys
if len(sys.argv) > 1:
    tri, tex = load_glb(sys.argv[1])
    count = len(tri)
pixels = 8*160*160
bounds = [ctx.buffer(tri), ctx.buffer(tex), ctx.buffer(reserve=pixels*4),
          ctx.buffer(reserve=pixels*8)]
for i, buf in enumerate(bounds):
    buf.bind_to_storage_buffer(i)
constants = ctx.buffer(reserve=16)
constants.bind_to_uniform_block(4)
timings = []
for run in range(8):
    start = time.perf_counter()
    bounds[2].clear()
    bounds[3].clear()
    for phase in (0, 1):
        constants.write(np.array([count, phase, 0, 0], dtype='u4'))
        kernel.run((count+127)//128, 8)
        ctx.memory_barrier()
    data = bounds[3].read()
    timings.append((time.perf_counter()-start)*1000)
    if run:
        assert data == previous
    previous = data
    atlas = np.frombuffer(data, dtype='u4').reshape(8,160,160,2)
    assert np.all(np.any(atlas[:,:,:,0] != 0, axis=(1,2)))
    if len(sys.argv) == 1:
        assert np.all(np.isin(atlas[:,:,:,0], [0, tex[0]]))
    assert np.count_nonzero(atlas[:,:,:,1]) == np.count_nonzero(atlas[:,:,:,0])
    assert len(set(atlas[:,:,:,1].ravel())) > 500
print(ctx.info['GL_RENDERER'], count, 'triangles, 8 views, median dispatch/readback ms',
      round(statistics.median(timings[1:]), 3))

# Feed the actual lighting include a synthetic horizontal capture. Pitching
# the display quad must not change noon irradiance or flatten leaf contrast.
lighting = (pathlib.Path(__file__).resolve().parents[2] /
            'RayTrophiStudio/source/shaders/plant_card_lighting.glsl').read_text()
check = ctx.compute_shader("""#version 430
bool isPlantCard(uint id) { return true; }
""" + lighting + """
layout(local_size_x=1) in;
layout(std430, binding=0) writeonly buffer Result { float response[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    float a = radians(float(i) * 15.0);
    CardLighting c = plantCardLighting(1u, vec2(0.1), vec2(1,0), vec2(0,1),
                                       vec3(1,0,0), vec3(0,-cos(a),sin(a)));
    vec3 sun = vec3(0,1,0);
    vec3 n = plantCaptureNormal(c, vec3(0,-0.8,0.6));
    response[i*2u] = plantDiffuse(dot(n,sun));
    response[i*2u+1u] = plantDiffuse(dot(n,-sun));
}
""")
result = ctx.buffer(reserve=7*2*4)
result.bind_to_storage_buffer(0)
check.run(7)
ctx.memory_barrier()
responses = np.frombuffer(result.read(), dtype='f4').reshape(7,2)
np.testing.assert_allclose(responses, np.tile([.6, .2], (7,1)), atol=1e-5)
print("Card vs thin leaf, pitch 0..90 degrees:", responses.mean(axis=0))

# Offline proxy only: isolate the 160 -> 80 resolve under overhead light.
# No LOD simplification, shadows, tonemapping or scene exposure here.
if len(sys.argv) > 1:
    pixels8 = atlas.view("u1").reshape(8, 80, 2, 80, 2, 8).astype(float)
    mask = pixels8[..., 3:4] > 0
    coverage = mask.sum(axis=(2, 4))
    reduced = np.floor((pixels8 * mask).sum(axis=(2, 4)) / np.maximum(coverage, 1))

    def noon(image, weight):
        rgb = image[..., :3] / 255
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
        normal = image[..., 4:7] / 127.5 - 1
        cosine = -normal[..., 1] / np.maximum(np.linalg.norm(normal, axis=-1), .01)
        linear = (rgb @ [.2126, .7152, .0722]) * (
            np.maximum(cosine, 0) - .25 * cosine + .25)
        axes = tuple(range(1, linear.ndim))
        return (linear * weight[..., 0]).sum(axis=axes) / weight[..., 0].sum(axis=axes)

    srgb = pixels8[..., :3] / 255
    lin = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055)**2.4)
    avg = (lin * mask).sum(axis=(2, 4)) / np.maximum(coverage, 1)
    reduced[..., :3] = np.rint(255 * np.where(
        avg <= .0031308, avg * 12.92, 1.055 * avg**(1/2.4) - .055))
    error = noon(reduced, coverage) / noon(pixels8, mask) - 1
    print("Atlas resolve proxy only, per-sector noon luma delta (%)", (100*error).round(2))
    assert np.max(np.abs(error)) <= .10, error
