"""Render the historical Gulf case from forecast.py and Natural Earth 1:50m land."""

import argparse
import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

W, H = 1600, 900
MW, MH = 1160, 720
TOP = 102
FPS = 24
NAVY = "#081724"
MINT = "#79f3d2"
WHITE = "#f1fafc"
DIM = "#a6bbcc"
MONO = "Mono"
BOLD = "-Bold"


@lru_cache
def font(size, style):
    return ImageFont.truetype(
        str(
            Path(matplotlib.get_data_path())
            / "fonts"
            / "ttf"
            / f"DejaVuSans{style}.ttf"
        ),
        size,
    )


def label(draw, loc, text, size, fill=WHITE, style="", anchor="lm", shadow=False):
    draw.text(
        loc,
        str(text),
        font=font(size, style),
        fill=fill,
        anchor=anchor,
        stroke_width=2 if shadow else 0,
        stroke_fill=NAVY,
    )


def xy(lon, lat):
    return (round((lon + 101) * MW / 32), round((34 - lat) * MH / 18))


def coast(path):
    image = Image.new("RGBA", (MW, MH))
    draw = ImageDraw.Draw(image)
    for f in json.loads(path.read_text())["features"]:
        g = f["geometry"]
        for polygon in (
            g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        ):
            ring = [xy(*v[:2]) for v in polygon[0]]
            draw.polygon(
                ring, fill=(9, 22, 20, 55), outline=(223, 241, 239, 185), width=2
            )
    for x in range(-100, -69, 5):
        j, _ = xy(x, 0)
        draw.line((j, 0, j, MH), fill=(216, 237, 255, 36))
    for y in range(20, 34, 5):
        _, j = xy(0, y)
        draw.line((0, j, MW, j), fill=(216, 237, 255, 36))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("land", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    data = np.load(args.forecast)
    times = data["valid"]
    if (
        len(times) != 17
        or times[0] != 1728280800
        or not np.all(np.diff(times) == 21600)
    ):
        parser.error("Use the 17-step October 7 HRES example.")
    lat, lon = data["lat"], data["lon"] % 360
    if not (np.allclose(lat, np.arange(-90, 91)) and np.allclose(lon, np.arange(360))):
        parser.error("Expected the 1-degree Mini grid, south to north, starting at 0E.")

    # One additional cell on all sides for interpolation.
    def region(k):
        return data[k][:, 105:126, 258:293][:, ::-1, :].astype(np.float32)

    u, v = region("10m_u_component_of_wind"), region("10m_v_component_of_wind")
    pressure = region("mean_sea_level_pressure") / 100
    p = pressure[:, 1:-1, 1:-1]
    lows = p.min(axis=(1, 2))
    track = []
    for frame in p:
        i, j = np.unravel_index(frame.argmin(), frame.shape)
        track.append(xy(-101 + j, 34 - i))
    speed = np.hypot(u, v)
    palette = [
        "#081b36",
        "#123e68",
        "#006a89",
        "#00a69d",
        "#74d89c",
        "#ffdc72",
        "#ff883f",
        "#ee424e",
        "#c153ac",
    ]
    colors = np.array([ImageColor.getrgb(c) for c in palette])
    lut = np.stack(
        [
            np.interp(np.arange(301), np.linspace(0, 300, len(colors)), c)
            for c in colors.T
        ],
        1,
    ).astype("uint8")
    overlay = coast(args.land)
    ramp = Image.fromarray(lut[None]).resize((352, 15))
    rng = np.random.default_rng(42)
    x, y = rng.random((2, 2700)) * np.array([[MW], [MH]])
    age = rng.integers(0, 35, len(x))
    trail = np.zeros((MH, MW), dtype=np.uint8)
    base = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(base)
    label(d, (39, 35), "WeatherNext 2", 37, WHITE, BOLD)
    label(d, (380, 37), "MINI   /   1°", 19, MINT, MONO)
    label(d, (40, 76), "Gulf of Mexico    /    Hurricane Milton case study", 21, DIM)
    label(d, (1556, 35), "nxrt    /    NATIVE CPU", 23, MINT, MONO, "rm")
    label(
        d,
        (1556, 76),
        "Historical model forecast   •   Single member",
        19,
        WHITE,
        "",
        "rm",
    )
    d.line((MW, TOP, MW, TOP + MH), fill="#3a5166")
    left = 1204

    def line(y):
        d.line((left, y, 1556, y), fill="#304759")

    label(d, (left, 140), "VALID TIME    /    UTC", 18, DIM, MONO)
    line(273)
    label(d, (left, 309), "10 M WIND SPEED    /    m/s", 18, DIM, MONO)
    base.paste(ramp, (left, 343))
    for n in range(0, 31, 5):
        label(d, (left + 352 * n / 30, 381), n, 17, WHITE, MONO, "mm")
    line(417)
    label(d, (left, 452), "REGIONAL MINIMUM", 18, DIM, MONO)
    label(d, (left, 550), "Mean sea level pressure", 20, DIM)

    def chart(i, pr):
        return (left + int(i * 352 / 16), int(587 + (1005 - pr) * 3.1))

    for level in (1000, 980, 960):
        _, j = chart(0, level)
        d.line((left, j, 1556, j), fill="#2b4257")
        label(d, (left, j - 12), level, 14, DIM, MONO)
    label(d, (left, 776), "07 OCT", 16, DIM, MONO)
    label(d, (1556, 776), "11 OCT", 16, DIM, MONO, "rm")
    label(
        d,
        (40, 851),
        "INIT   07 OCT 2024   00 UTC      /      6 h steps   ·   interpolated display   ·   illustrative wind tracers",
        17,
        WHITE,
        MONO,
    )
    label(
        d,
        (40, 881),
        "Google DeepMind WeatherNext 2 Mini  /  Hugging Face community port  •  ECMWF HRES sample  •  Natural Earth",
        16,
        DIM,
    )
    label(d, (1556, 861), "RESEARCH DEMO", 16, DIM, MONO, "rm")
    grid = np.mgrid[0:MH:2, 0:MW:2].astype("float32")
    grid[0] = 1 + grid[0] * 18 / MH
    grid[1] = 1 + grid[1] * 32 / MW
    if not args.preview:
        video = ffmpeg.write_frames(
            str(args.movie),
            (W, H),
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        video.send(None)
    for idx in range(18 * FPS):
        t = np.clip(idx / FPS - 0.75, 0, 16)
        k = min(int(t), 15)
        a = t - k

        def mix(field, k=k, a=a):
            return field[k] * (1 - a) + field[k + 1] * a

        when = dt.datetime.fromtimestamp(mix(times), dt.UTC)
        wind = map_coordinates(mix(speed), grid, order=1)
        image = Image.fromarray(lut[np.clip(wind * 10, 0, 300).astype(int)]).resize(
            (MW, MH), Image.Resampling.BILINEAR
        )
        image.paste(overlay, mask=overlay)
        coords = np.array([1 + y * 18 / MH, 1 + x * 32 / MW])
        x0, y0 = x.copy(), y.copy()
        x += map_coordinates(mix(u), coords, order=1) * 0.34
        y -= map_coordinates(mix(v), coords, order=1) * 0.38
        age += 1
        reset = (age >= 35) | (x < 0) | (x >= MW) | (y < 0) | (y >= MH)
        age[reset] = 0
        x[reset] = rng.uniform(0, MW, reset.sum())
        y[reset] = rng.uniform(0, MH, reset.sum())
        trail[:] = (trail * 0.85).astype("uint8")
        valid = ~reset
        for part in np.linspace(0.1, 1, 6):
            xx = (x0 + part * (x - x0))[valid].astype(int)
            yy = (y0 + part * (y - y0))[valid].astype(int)
            bright = np.minimum(age[valid] * 16, 145)
            trail[yy, xx] = bright
            trail[(yy + 1) % MH, xx] = bright // 2
        if args.preview and idx != 258:
            continue
        image.paste((236, 255, 255), (0, 0, MW, MH), Image.fromarray(trail))
        m = ImageDraw.Draw(image)
        for name, lon0, lat0 in [
            ("Houston", -95.37, 29.76),
            ("New Orleans", -90.07, 29.95),
            ("Tampa", -82.46, 27.95),
            ("Miami", -80.19, 25.76),
            ("Havana", -82.37, 23.11),
            ("Mérida", -89.62, 20.97),
            ("Nassau", -77.35, 25.04),
        ]:
            xx, yy = xy(lon0, lat0)
            m.circle((xx, yy), 4, WHITE, NAVY, 2)
            label(m, (xx + 9, yy - 9), name, 17, WHITE, shadow=True)
        for name, lon0, lat0 in [
            ("M E X I C O", -98.6, 20),
            ("C U B A", -78.2, 21.2),
            ("F L O R I D A", -81.7, 29.9),
        ]:
            label(m, xy(lon0, lat0), name, 15, "#c3d7e7", BOLD, "mm", True)
        xx, yy = np.rint(mix(np.array(track))).astype(int)
        path = track[: k + 1] + [(int(xx), int(yy))]
        m.line(path, fill=NAVY, width=6)
        m.line(path, fill=WHITE, width=2)
        for pt in track[: k + 1]:
            m.circle(pt, 4, WHITE, NAVY)
        m.circle((xx, yy), 17, NAVY, WHITE, 3)
        label(m, (xx, yy), "L", 20, WHITE, BOLD, "mm")
        label(m, (27, 686), "L   /   Grid minimum track", 17, WHITE, MONO, shadow=True)
        frame = base.copy()
        frame.paste(image, (0, TOP))
        d = ImageDraw.Draw(frame)
        label(d, (left, 193), when.strftime("%d %b   %H:%M"), 39, WHITE, BOLD)
        label(d, (left, 241), f"Forecast   +{(t + 1) * 6:05.1f} h", 21, MINT, MONO)
        label(d, (left, 504), f"{mix(lows):.0f}", 54, WHITE, BOLD)
        label(d, (left + 164, 515), "hPa", 24, MINT)
        points = [chart(i, lows[i]) for i in range(k + 1)] + [chart(t, mix(lows))]
        d.line(points, fill=MINT, width=4)
        d.circle(points[-1], 6, MINT)
        d.rectangle((0, 822, int(W * (t + 1) / 17), 825), fill=MINT)
        if args.preview:
            frame.save(args.movie.with_suffix(".png"))
            return
        video.send(frame.tobytes())
    video.close()


if __name__ == "__main__":
    main()
