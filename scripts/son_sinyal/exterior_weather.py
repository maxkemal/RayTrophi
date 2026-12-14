"""Outdoor atmosphere and project-relative weather audio for the sealed study."""
import json
import shutil
import wave


def atmosphere(root, assets, directory):
    world = root["world"]
    air = world["atmosphere"]
    air["climate"].update(surface_relative_humidity=.82, surface_temperature_k=284.,
                          wind_speed_mps=4.2, instability=.58)
    clouds = air["clouds"]
    clouds.update(derive_from_climate=False, raster_dome_enabled=True, shutter_s=.026)
    clouds["layers"][0].update(enabled=True, coverage=.34, base_altitude_m=1050.,
                                thickness_m=1360., type=.57, cell_size_m=1400.)
    clouds["quality"].update(realtime_steps=32, realtime_resolution_divisor=4,
                             realtime_interleave=2, rt_steps=48, rt_max_bounces=2)
    clouds["precipitation"].update(rate_mm_h=3.6, form="rain", snow=False, air_temperature_c=11.,
                                   ground_fraction=1., near_enabled=True, near_range_m=7.5)
    clouds["storms"].update(enabled=True, derive_from_climate=False, center_m=[0.,0.,-1700.],
                             extent_m=5400., max_cells=0, cell_radius_m=1800., intensity=.67,
                             cells=[dict(position_m=[-300.,0.,-1470.], radius_m=1750.,
                                         intensity=.82, birth_s=0., lifetime_s=0.)],
                             lifetime_s=1400., column=False, stratiform_rain=.22)
    clouds["lightning"].update(enabled=True, rate_per_minute=3., derive_rate_from_climate=False,
                                attach_to_scene=True, intensity=16., duration_s=.66, branching=.38,
                                horizontal_span_m=3500., ground_strike_fraction=.42)
    audio = root["audio"]
    target = directory/"weather"
    target.mkdir(exist_ok=True)
    def register(pack, name):
        source = assets/"audio"/pack
        meta = json.loads((source/(name+".asset.json")).read_bytes())
        file = source/meta["entry"]
        assert meta["license"] == "CC0-1.0"
        shutil.copyfile(file, target/file.name)
        key = f"audio_asset_{audio['next_id']}"
        audio["next_id"] += 1
        with wave.open(str(file)) as track:
            audio["assets"].append(dict(id=key, name=meta["name"], missing=False,
                path="exterior/weather/"+file.name, frames=track.getnframes(),
                duration=track.getnframes()/track.getframerate(), channels=track.getnchannels(),
                sample_rate=track.getframerate(), license=meta["license"], author=meta["author"],
                source=meta["source"], tags=meta["tags"]))
        return key

    wind = register("cc0_starter", "wind_loop_mono")
    rain = register("cc0_starter", "rain_loop_stereo")
    # Reuse two loop triggers; keep gameplay rule identities and the indoor scene intact.
    for e in audio["emitters"]:
        if e["id"] in ("audio_source_26","audio_source_27"):
            is_wind = e["id"] == "audio_source_26"
            e.update(name="R07 / Ridge wind" if is_wind else "R07 / Rain",
                     asset_id=wind if is_wind else rain, gain=.135 if is_wind else .19,
                     spatial=False, parent="", position=[0.,0.,0.], bus="Weather", loop=True)
            # Wind input is m/s. Rain input is ground rain in mm/h divided by 30.
            # Existing game actions start these loops. Only modulate their voices.
            e["reaction"].update(driver="wind" if is_wind else "rain", automatic=False,
                                 input_min=1.2 if is_wind else 0.,
                                 input_max=16. if is_wind else .4,
                                 gain_min=0., gain_max=1., response_seconds=1.4 if is_wind else .7)
        elif e["loop"] or e["id"] in ("audio_source_59", "audio_source_60",
                                      "audio_source_81", "audio_source_82"):
            e["gain"] = 0.
    def thunder(prefix):
        return [register("cc0_storm_thunder", "storm_"+prefix+"_"+v+"_mono") for v in "ab"]
    audio["thunder"].update(enabled=True, near_assets=thunder("crack_tail"),
                            far_assets=thunder("deep_roll"), reference_distance_m=750.,
                            crossover_m=2450., gain=.78, sound_speed_mps=343.)
