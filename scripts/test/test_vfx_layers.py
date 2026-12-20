"""Offline energy palette regression and optional copied-scene Player integration."""
import argparse
import struct
import time
from pathlib import Path


def palette():
    import moderngl as gl
    from preview_vfx_portal import shader, VERT

    ctx = gl.create_standalone_context(require=450)
    src = "#version 450\n" + shader("include/transient_vfx.glsl") + "\n"
    src += shader("include/vfx_tint.glsl")
    program = ctx.program(vertex_shader=VERT, fragment_shader=src + """
in vec2 uv;
out vec4 color;
void main() { color = vec4(energyColor(vec3(.125,.5,2.)),1.); }
""")
    vao = ctx.vertex_array(program, [])
    fb = ctx.simple_framebuffer((1, 1), components=4, dtype="f4")
    fb.use()
    buf = ctx.buffer(reserve=128)
    buf.bind_to_uniform_block(0)

    def render(seed):
        buf.write(struct.pack("=28f4I", *([0.] * 28), 16, seed, 0, 0))
        vao.render(vertices=3)
        return struct.unpack("=3f", fb.read(components=3, dtype="f4"))

    assert render(0xffffff) == (.125, .5, 2.)
    for channel, shift in enumerate((8, 15, 22)):
        rgb = render(0x80000011 | (127 << shift))
        assert rgb[channel] == sum(rgb) == 2.
    print("PASS legacy palette and RGB energy channels")


def live():
    from rt_ipc import RtIpc, RtIpcError, PLAYER_PIPE_NAME
    from probe_scale_vulkan import PROJECT

    ipc = RtIpc(PLAYER_PIPE_NAME)
    owned = False

    def effects(op, **config):
        return ipc.call("game.effects", operation=op, config=config)["vfx"]

    def rows():
        return [a for a in effects("status")["active"] if a["preview"]]

    def channel(mode, values):
        """Build the normalized lifetime curve shape used by the IPC contract."""
        return {"mode": mode,
                "keys": [[0., values[0]], [.5, values[1]], [1., values[2]]]}

    def curve_style():
        return {
            "scale": channel("linear", [.75, 2., 3.]),
            "emission": channel("smooth", [1., 4., 8.]),
            "bloom": channel("step", [0., 1., 2.]),
            "color": channel("linear", [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        }

    def constant_curve(mode, count, value):
        return {"mode": mode,
                "keys": [[index / (count - 1), value] for index in range(count)]}

    def visible_values(row):
        return (row["draw_radius"], row["draw_emission"], row["draw_bloom"],
                tuple(row["draw_color"]))

    try:
        path = ipc.call("project.path")
        if Path(path["path"] if isinstance(path, dict) else path).resolve() != PROJECT.resolve():
            raise RuntimeError("Expected disposable Player project")
        if rows():
            raise RuntimeError("Existing preview, refusing to replace")
        portal = dict(type="vfx.spawn", kind="portal", radius=1., emission=1.,
                      delay_s=.5, duration_s=2., position="$position")
        smoke = dict(type="vfx.spawn", kind="smoke", delay_s=2., duration_s=2.)
        first = dict(action=portal, color=[1, 0, 0], end_scale=2., end_emission=3.,
                     curves=curve_style())
        group = dict(type="vfx.spawn", kind="layers",
                     layers=[first, dict(action=smoke, enabled=False)])
        effects("preview", action=group, time_s=1.5, origin=[1, 2, 3])
        owned = True
        row, = rows()
        assert row["frozen"] and row["layer_index"] == 0 and row["position"] == [1, 2, 3]
        assert visible_values(row) == (2., 4., 1., (0., 1., 0.))

        # Quarter of the first interval, including the delay. Smoothstep(.25) = .15625.
        effects("preview", action=group, time_s=.75)
        assert visible_values(rows()[0]) == (1.0625, 1.46875, 0., (.75, .25, 0.))
        legacy = dict(first)
        del legacy["curves"]
        effects("preview", action=dict(group, layers=[legacy]), time_s=1.5)
        old, = rows()
        assert old["draw_radius"] == 1.5 and old["draw_emission"] == 2.
        assert old["draw_color"] == [1, 0, 0]
        effects("preview", action=group, time_s=1.5)

        # Every malformed curve must reject atomically and leave the active preview intact.
        invalid_curves = [
            dict(curve_style(), scale=channel("linear", [.04, 1., 2.])),
            dict(curve_style(), bloom=channel("linear", [0., 1., 2.01])),
            dict(curve_style(), emission=channel("linear", [0., 4., 8.01])),
            dict(curve_style(), color=channel("linear", [[0., 0., 0.], [1., 0., 0.],
                                                           [0., 0., 1.1]])),
            dict(curve_style(), scale={"mode": "bezier", "keys": [[0., 1.], [.5, 2.],
                                                                       [1., 3.]]}),
            dict(curve_style(), scale={"mode": "linear", "keys": [[0., 1.]]}),
            dict(curve_style(), scale={"mode": "linear", "keys": [[0., 1.], [.5, 2.],
                                                                       [.5, 3.], [1., 4.]]}),
            dict(curve_style(), scale={"mode": "linear", "keys": [[.01, 1.], [.5, 2.],
                                                                       [1., 3.]]}),
            dict(curve_style(), scale={"mode": "linear",
                                       "keys": [[i / 32., 1.] for i in range(33)]}),
        ]
        baseline = visible_values(row)
        bad_actions = ([dict(layers=[first] * 13),
                        dict(layers=[dict(action=group)]),
                        dict(layers=[dict(first, color=[2, 0, 0])])]
                       + [dict(layers=[dict(first, curves=bad)]) for bad in invalid_curves]
                       + [dict(layers=[dict(action=smoke,
                                            curves=curve_style())]), dict(solo=2)])
        for bad in bad_actions:
            try:
                effects("preview", action=dict(group, **bad) if "layers" in bad else group,
                        **({"solo": 2} if "solo" in bad else {}))
            except RtIpcError as exc:
                assert "vfx_invalid" in str(exc), exc
            else:
                raise AssertionError(bad)
            assert visible_values(rows()[0]) == baseline

        # The inclusive key-count bounds accept both the minimum and maximum payloads.
        edge_curves = {
            "scale": constant_curve("linear", 2, 2.),
            "emission": constant_curve("smooth", 32, 4.),
            "bloom": constant_curve("step", 2, 1.),
            "color": constant_curve("linear", 32, [0., 1., 0.]),
        }
        edge_group = dict(type="vfx.spawn", kind="layers",
                          layers=[dict(first, curves=edge_curves)])
        effects("preview", action=edge_group, time_s=1.5, origin=[1, 2, 3])
        assert visible_values(rows()[0]) == (2., 4., 1., (0., 1., 0.))
        effects("preview", action=group, time_s=1.5, origin=[1, 2, 3])
        time.sleep(.1)
        assert rows()[0]["age_s"] == 1.
        effects("preview", action=group, solo=1, time_s=2.5)
        assert [r["layer_index"] for r in rows()] == [1]
        effects("preview", action=group)
        before = rows()[0]["age_s"]
        time.sleep(.15)
        assert rows()[0]["age_s"] > before
        print("PASS curves, seek, atomic rejection, solo and playback")
    finally:
        if owned:
            effects("stop_preview")
        ipc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    live() if parser.parse_args().live else palette()
