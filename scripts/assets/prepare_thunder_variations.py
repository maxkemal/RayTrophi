"""Render the offline thunder audition bank. Requires NumPy and SciPy only."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt


ROOT = Path(__file__).resolve().parents[2]
AUDIO = ROOT / "RayTrophiStudio/assets/audio"
BANK = AUDIO / "thunder_variations"
DEMO = ROOT / "docs/dev/thunder_audition"
RATE = 48000

# Family, title, length, source, source offset, speed, rolling return times.
# Source 0 is the real storm. The other numbers are from the SFXMint bank.
RECIPES = [
    ("crack", "Kuru çatlak", 2.4, 0, 0, 1.12, []),
    ("crack", "Çift kırılma", 2.9, 7, .69, 1.18, []),
    ("crack", "Keskin darbe", 2.2, 8, 1.85, 1.03, []),
    ("close", "Yakın patlama", 6.8, 8, 1.49, .91, []),
    ("close", "Sert başlangıç", 8.4, 0, 2.65, .96, []),
    ("close", "Tok darbe", 9.6, 6, .44, .85, []),
    ("deep", "Derin dalga", 12.8, 6, .07, .76, []),
    ("deep", "Alçak uğultu", 16.2, 3, .18, .72, []),
    ("deep", "Ağır yuvarlanma", 19.4, 0, 4.83, .78, []),
    ("distant", "Uzak cephe", 18.5, 1, 0, .81, []),
    ("distant", "Ufukta sağanak", 23.2, 2, .03, .68, []),
    ("distant", "Geçen fırtına", 27.6, 4, 0, .74, []),
    ("chain", "Üçlü darbe", 7.4, 7, .52, .95, [.44, 1.36]),
    ("chain", "Ardışık kırılma", 10.3, 0, .04, .88, [.17, 1.04, 3.19]),
    ("chain", "Kesik sağanak", 13.7, 8, 1.28, 1.08, [.62, 2.84, 3.11, 5.07]),
    ("valley", "Dar geçit", 12.6, 4, .32, .94, []),
    ("valley", "Karşı yamaç", 17.8, 0, 1.21, .86, []),
    ("valley", "Geniş vadi", 22.4, 3, .81, .81, []),
]


def source_path(key):
    if key == 0:
        return AUDIO / "cc0_storm_thunder/storm_crack_tail_a_mono.wav"
    return AUDIO / f"cc0_thunder/thunder_{key:02}_mono.wav"


@lru_cache(None)
def samples(key):
    with wave.open(str(source_path(key)), "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        data = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0
        return resample_poly(data, RATE, f.getframerate())


def band(x, lo, hi):
    return sosfilt(butter(3, [lo, hi], "bandpass", fs=RATE, output="sos"), x)


def unit(x):
    return x / max(np.sqrt(np.mean(x*x)), 1e-7)


def edge(x, attack, release):
    for side, duration in ((x, attack), (x[::-1], release)):
        n = min(len(x), round(RATE * duration))
        side[:n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    return x


def excerpt(key, offset, speed, length, high):
    start = round(offset * RATE)
    data = samples(key)[start:start + round(length * speed * RATE)]
    # The bank is already band limited before changing playback speed.
    data = band(data, 31, high)
    return unit(resample_poly(data, 100, round(100 * speed)))[:round(length * RATE)]


def add(dst, start, sound, gain):
    target = dst[round(start * RATE):][:len(sound)]
    target += sound[:len(target)] * gain


def cloud_returns(index, duration):
    # Use the recording only to excite the diffuse tail. Mixing the dry
    # transient back in makes rapid flashes sound like repeated knocks.
    rng = np.random.default_rng(7173 + index)
    offset = {1: 1.35, 2: 2.76, 3: .51, 4: .09, 5: 1.49, 6: .26,
              13: 2.765, 14: 1.355, 15: .515}[index]
    raw = excerpt(0, offset, rng.uniform(.73, .96), .78, 9500)
    t = np.arange(len(raw)) / RATE
    pressure = unit(band(raw, 42, 220)) * np.exp(-t / .23)
    tear = unit(band(raw, 230, 940)) * np.exp(-t / .075)
    edge_noise = unit(band(raw, 2400, 8500)) * np.exp(-t / .035)
    front = edge(pressure + .79 * tear + .60 * edge_noise, .0015, .25)
    front /= np.sqrt(np.mean(front[:int(.075 * RATE)] ** 2))

    # A dense field of overlapping returns, with high frequencies fading
    # earlier. No discrete delayed copy of the sharp transient.
    length = round(min(duration, rng.uniform(4.6, 6.8)) * RATE)
    rt = np.arange(length) / RATE
    returns = np.zeros(length)
    for lo, hi, decay, strength in [(38, 165, 2.15, 1), (145, 420, .86, .42),
                                    (400, 950, .27, .14)]:
        ir = rng.standard_normal(length)
        ir *= (1 - np.exp(-rt / .065)) * np.exp(-rt / decay)
        texture = fftconvolve(band(front, lo, hi), ir)[:length]
        texture /= max(np.sqrt(np.mean(texture[:RATE // 2] ** 2)), 1e-7)
        returns += texture * strength
    return edge(returns, .038, min(.95, duration * .33))


def add_near_crackle(x, index):
    # Keep the first tearing sound, well before the isolated second knock.
    # Take 14 reproduces the B audition. Vary timing and texture independently.
    speed, gain = {
        1: (109, 1.04), 2: (96, .93), 3: (116, 1.02),
        4: (87, .86), 5: (104, .95), 6: (79, .83),
        13: (92, .98), 14: (100, 1.), 15: (83, .90),
    }[index]
    raw = resample_poly(samples(0)[:int(.89 * RATE)], 100, speed)
    cut = edge(band(raw, 155, 7800), .009, .40)
    cut *= .094 / np.std(cut[:RATE // 4])

    rng = np.random.default_rng(461 + index)
    t = np.arange(len(raw)) / RATE
    env = np.zeros_like(t)
    for start in np.r_[.025, .044, .067, rng.uniform(.075, .78, 39)]:
        dt = np.maximum(t - start, 0)
        strength = rng.uniform(.35, 1.2) * np.exp(-start / .36)
        env += strength * (1 - np.exp(-dt / .002)) * np.exp(-dt / rng.uniform(.009, .055))
    noise = rng.standard_normal(len(t))
    spark = env * (unit(band(noise, 540, 2100)) + .55 * unit(band(noise, 2100, 8500)))
    scatter = unit(rng.standard_normal(7200)) * np.exp(-np.arange(7200) / 2600) / 36
    spark += .42 * fftconvolve(spark, scatter)[:len(t)]
    spark = edge(spark, .005, .49)
    spark *= .033 / np.std(spark[:RATE // 4])
    layer = .86 * cut + spark
    add(x, 0, layer, gain)

    rng = np.random.default_rng(876 + index)
    ir = edge(rng.standard_normal(60000) * np.exp(-np.arange(60000) / 16100), .065, .25)
    spread = fftconvolve(band(layer, 180, 1750), ir / np.linalg.norm(ir))
    add(x, .028, edge(spread, 0, .12), .52 * gain)


def render(index, recipe):
    family, _, duration, key, offset, speed, repeats = recipe
    rng = np.random.default_rng(20261213 + index)
    length = round(duration * RATE)
    x = np.zeros(length)
    near = family in ("crack", "close", "chain")
    cutoff = dict(crack=13000, close=7200, deep=680, distant=410, chain=1250, valley=2300)[family]
    used = {key}
    attack = .003 if near else (.12 if family == "valley" else rng.uniform(.38, 1.12))
    head = excerpt(key, offset, speed, duration * .72, cutoff)
    if near:
        # This layer supplies the rolling body only. Keep the attack out of
        # the reflection bus, otherwise it comes back as a train of knocks.
        head = band(head, 32, 390)
        attack = .085
    add(x, 0, edge(head, attack, .38 * len(head) / RATE), 1)
    if family == "chain":
        # One initial front followed by rolling returns. Re-triggering a
        # full-band attack on each return sounds like a pair of metal hits.
        # The returns overlap, with slower attacks and darker tails.
        for j, start in enumerate(repeats):
            other = int(rng.choice([0, 1, 3, 4, 6]))
            used.add(other)
            off = rng.uniform(5.5, 11) if other == 0 else rng.uniform(.1, .75)
            cut = excerpt(other, off, rng.uniform(.71, .94),
                          min(duration - start, rng.uniform(2.4, 4.6)), 430 / (1 + .16 * j))
            add(x, start, edge(cut, rng.uniform(.16, .38), len(cut) / RATE * .54),
                rng.uniform(.46, .8) / (1 + .12 * j))

    # Overlap irregular rolling sections. Avoid a stable oscillator or a
    # repeating loop and leave enough mid-bass for small speakers.
    t = np.arange(length) / RATE
    low = 32 if family == "deep" else 44
    bed = unit(band(rng.standard_normal(length), low, rng.uniform(83, 135)))
    bed += .52 * unit(band(rng.standard_normal(length), 111, 315))
    env = np.zeros(length)
    for j in range(4 + int(duration * .68)):
        start = rng.uniform(0, duration * .78) if j else 0
        width = min(duration * .19, rng.uniform(.42, 2.5))
        dt = np.maximum(0, t - start) / width
        env += rng.uniform(.38, 1) * (1 - np.exp(-dt * 7)) * np.exp(-dt)
    env *= np.exp(-t * (3.6 if near else 1.55) / duration)
    x += edge(bed * env / max(env), attack, duration * .22) * (.5 if near else .84)
    if family != "crack":
        for pos in np.linspace(.19, .73, max(2, int(duration / 3))):
            other = int(rng.choice([0, 1, 2, 3, 4, 6]))
            used.add(other)
            start = duration * (pos + rng.uniform(-.065, .065))
            off = rng.uniform(3, 12) if other == 0 else rng.uniform(0, .9)
            clip = excerpt(other, off, rng.uniform(.69, .97), duration - start,
                           min(cutoff, rng.uniform(320, 960)))
            seconds = len(clip) / RATE
            add(x, start, edge(clip, seconds * .25, seconds * .55),
                (1 - pos) * rng.uniform(.39, 1.1))

    # Diffuse early reflections and, for the valley, delayed clusters of
    # reflections from successively more distant slopes.
    valley = family == "valley"
    tail = min(duration * .43, 6.5 if valley else 1.7)
    rt = np.arange(round(tail * RATE)) / RATE
    impulse = np.exp(-rt * 5 / tail)
    if valley:
        for delay in (.46, 1.24, 2.7, 4.35):
            center = delay * rng.uniform(.79, 1.2)
            impulse += np.exp(-((rt - center) / (.09 + delay * .06))**2) / (1 + delay)
    impulse = edge(impulse * rng.standard_normal(len(rt)), .055, .14)
    impulse /= np.linalg.norm(impulse)
    wet = fftconvolve(band(x, 48, min(cutoff, 1450)), impulse)[:length]
    x += wet * (.86 if valley else .29)
    x = edge(band(x, 29, cutoff), .001, min(duration * .29, 3.4))
    # Control the active 250 ms RMS while preserving crest factor.
    blocks = np.array_split(x, round(duration * 4))
    level = np.percentile([np.sqrt(np.mean(b*b)) for b in blocks], 95)
    x *= (.087 if near else .084) / level
    if near:
        add(x, 0, cloud_returns(index, duration), .078)
        used.add(0)
    x = .79 * np.tanh(x / .79)
    if near:
        add_near_crackle(x, index)
        assert np.max(np.abs(x)) < .95, index
    sources = [key, *sorted(used - {key})] if near else sorted(used)
    return x, sources, "near" if near else "far"


def write_wav(path, x):
    pcm = np.rint(x * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    return sha256(path.read_bytes()).hexdigest()


def main():
    BANK.mkdir(parents=True, exist_ok=True)
    DEMO.mkdir(parents=True, exist_ok=True)
    records, previews, tracks = [], [], []
    for i, recipe in enumerate(RECIPES, 1):
        family, title, duration = recipe[:3]
        stem = f"{i:02}_{family}"
        x, used, role = render(i, recipe)
        digest = write_wav(BANK / (stem + ".wav"), x)
        sources = [json.loads(source_path(k).with_suffix(".asset.json").read_text("utf-8"))
                   for k in used]
        record = dict(id="rt_thunder_" + stem, name=title, type="asset", assetKind="audio",
                      category="audio", subcategory="thunder", format="wav", entry=stem + ".wav",
                      version=1, tags=["weather", "thunder", "mono", role, family],
                      duration=duration, channels=1, sampleRate=RATE, loopSuitable=False,
                      author="RayTrophi", source=sources[0]["source"],
                      license="Source samples: CC0-1.0",
                      sources=[dict(file=src["entry"], url=src["source"], author=src["author"],
                                    license=src["license"]) for src in sources],
                      description="Hybrid thunder audition, layered samples and synthesized noise",
                      packaged_sha256=digest)
        (BANK / (stem + ".asset.json")).write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf-8")
        records.append(record)
        peaks = [float(np.max(abs(block))) for block in np.array_split(x, 128)]
        tracks.append(dict(title=title, file=record["entry"], seconds=duration, role=role,
                           peaks=[round(100 * (v / max(peaks)) ** .62) for v in peaks]))
        print(stem, round(20*np.log10(max(abs(x))), 2), flush=True)
        if i in (2, 5, 7, 11, 14, 17):
            sample = x[:min(len(x), RATE * 6)].copy()
            previews.extend([edge(sample, .001, .65), np.zeros(RATE // 2)])
    write_wav(DEMO / "preview.wav", np.concatenate(previews))
    (DEMO / "bank.js").write_text(
        "const tracks = " + json.dumps(tracks, ensure_ascii=False) + ";\n", "utf-8")
    (BANK / "manifest.json").write_text(
        json.dumps({"assets": records}, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
