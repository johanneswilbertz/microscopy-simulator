r"""Make the README figures from the simulator itself (docs/figures/fig1-...fig8-*.png).

Every panel is a camera frame recorded by `VirtualMicroscope` with fixed seeds, so the
figures are reproducible and show exactly what the app shows. Run from the repository root:

    .venv\Scripts\python scripts\make_readme_figures.py            (all figures, ~15-20 minutes)
    .venv\Scripts\python scripts\make_readme_figures.py 3 5        (only figures 3 and 5)

Figures 1-6 take seconds each; 7 a few minutes and 8 (four Z-stacks) about ten.
Needs the runtime packages (numpy, Pillow); the labels use DejaVu Sans from matplotlib
when it is installed (for the "µ" sign), else Pillow's own font with "u".
The settings of every figure are in its function below (seed, power, exposure, stage, focus).
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from microscope_sim import presets
from microscope_sim.channels import SEQUENTIAL, SIMULTANEOUS, ChannelSetting, channel_acquisitions
from microscope_sim.display import auto_contrast_limits, false_color_overlay, scale_bar_length_um, scale_bar_label
from microscope_sim.microscope import ARABIDOPSIS, WORM, ZEBRAFISH, AcquisitionSettings, VirtualMicroscope
from microscope_sim.optics import field_of_view_um

OUT = Path("docs/figures")
LIVE = "Live cells (Hoechst, EGFP, mito-mCherry)"
FIXED = "Fixed cells (DAPI, EGFP, mCherry)"
CYTOSKELETON = "Fixed cells, cytoskeleton (DAPI, actin, tubulin)"
PANEL_PX = presets.IMAGE_SIZE_PX  # one camera frame, shown 1:1
GAP_PX, MARGIN_PX, HEADER_PX = 10, 12, 44
INK, MUTED, BACKGROUND = (17, 24, 39), (75, 85, 99), (255, 255, 255)
# Figure conventions (D1): at most three panels side by side (1580 px), so that GitHub, which
# shows the README about 880 px wide, draws these sizes at 12-16 px: still legible.
TITLE_PT, SCALE_PT, TAG_PT, SECTION_PT, NOTE_PT = 28, 26, 24, 30, 22
# Color-blind safe merges: blue, green and magenta (never red with green); a fourth label grey.
# The app shows Cy5 in red; the figures use magenta for it unless mCherry is in the same image.
BLUE, GREEN, MAGENTA, GREY = (0.25, 0.45, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.6, 0.6, 0.6)
FIGURE_COLORS = {"DAPI": BLUE, "GFP": GREEN, "mCherry": MAGENTA, "Cy5": MAGENTA}
AUTO_LEVELS = "linear, each channel from its 20th to its 99.9th percentile, set per panel"
GREY_LEVELS = "linear, grey, each panel from its 0.1st to its 99.9th percentile"


# --- recording ------------------------------------------------------------------------------
def fov_um(settings: AcquisitionSettings, microscope: VirtualMicroscope) -> float:
    magnification = presets.OBJECTIVES[settings.objective_name].magnification
    return field_of_view_um(PANEL_PX, microscope.camera_for(settings).pixel_size_um, magnification)


def grey(frame_adu: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    """White-on-black display between fixed (black, white) levels, as an RGB array."""
    black, white = limits
    level = np.clip((frame_adu.astype(np.float32) - black) / max(white - black, 1e-9), 0.0, 1.0)
    return np.repeat((level * 255).astype(np.uint8)[..., None], 3, axis=-1)


def multichannel(microscope, base, channels, mode=SEQUENTIAL):
    """{channel: frame} of a multi-channel acquisition (what the app records)."""
    return {name: microscope.acquire(s) for name, s in channel_acquisitions(base, channels, mode).items()}


def overlay_limits(frame_adu: np.ndarray, high_percentile: float = 99.9) -> tuple[float, float]:
    """Black at the 20th percentile, white at the 99.9th (or `high_percentile`) but at least 8 noise
    standard deviations above black, so a channel with hardly any signal shows dark instead of
    tinting the field. Noise from neighbouring-pixel differences: std(a - b) / sqrt(2)."""
    black, white = auto_contrast_limits(frame_adu, low_percentile=20.0, high_percentile=high_percentile)
    noise_adu = float(np.std(np.diff(frame_adu.astype(np.float32), axis=1))) / np.sqrt(2.0)
    return black, max(white, black + 8.0 * noise_adu)


def overlay(frames: dict[str, np.ndarray], colors: dict | None = None, high_percentile: float = 99.9) -> np.ndarray:
    """False-color merge of the channels (see overlay_limits for the display levels), in the
    figure colors (FIGURE_COLORS, or `colors` for some channels)."""
    names, palette = list(frames), {**FIGURE_COLORS, **(colors or {})}
    limits = [overlay_limits(frames[n], high_percentile) for n in names]
    return false_color_overlay([frames[n] for n in names], limits,
                               [palette[n] for n in names])


# --- drawing ----------------------------------------------------------------------------------
def _font_file(bold: bool) -> str | None:
    """DejaVu Sans (ships with matplotlib, has the "µ" glyph), if installed."""
    try:
        import matplotlib
    except ImportError:
        return None
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return str(path) if path.exists() else None


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = _font_file(bold)
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)


def micro(text: str) -> str:
    """Pillow's own font has no "µ": write "um" when DejaVu Sans is not available."""
    return text if _font_file(False) else text.replace("µ", "u")


def draw_scale_bar(image: Image.Image, field_um: float) -> None:
    """White bar with its length at the bottom right, outlined so it reads on bright areas."""
    bar_um = scale_bar_length_um(field_um)
    bar_px = round(image.width * bar_um / field_um)
    draw, label = ImageDraw.Draw(image), micro(scale_bar_label(bar_um))
    x1, y1 = image.width - 18, image.height - 18
    draw.rectangle([x1 - bar_px - 1, y1 - 9, x1 + 1, y1 + 1], fill=(0, 0, 0))
    draw.rectangle([x1 - bar_px, y1 - 8, x1, y1], fill=(255, 255, 255))
    text_font = font(SCALE_PT, bold=True)
    width = draw.textlength(label, font=text_font)
    x_text = min(x1 - bar_px / 2 - width / 2, x1 - width)  # a short bar: the label ends at the bar's end
    draw.text((x_text, y1 - 14 - SCALE_PT), label, font=text_font, fill=(255, 255, 255),
              stroke_width=3, stroke_fill=(0, 0, 0))


def draw_tag(image: Image.Image, text: str) -> None:
    """A short callout in the top left corner of a panel (on a dark box)."""
    draw, text_font = ImageDraw.Draw(image), font(TAG_PT)
    left, top, right, bottom = draw.textbbox((12, 12), text, font=text_font)
    draw.rounded_rectangle([left - 7, top - 6, right + 7, bottom + 6], radius=5, fill=(0, 0, 0, 170))
    draw.text((12, 12), text, font=text_font, fill=(255, 255, 255))


def panel(rgb: np.ndarray, title: str, field_um: float | None = None, tag: str | None = None) -> Image.Image:
    """One micrograph with its header above (and optional scale bar and corner tag)."""
    picture = Image.fromarray(rgb).convert("RGBA")
    if field_um:
        draw_scale_bar(picture, field_um)
    if tag:
        overlay_layer = Image.new("RGBA", picture.size)
        draw_tag(overlay_layer, tag)
        picture = Image.alpha_composite(picture, overlay_layer)
    title_font = font(TITLE_PT, bold=True)
    title_px = round(ImageDraw.Draw(picture).textlength(micro(title), font=title_font)) + 4
    # a narrow picture (a side view) gets a wider tile, so its title is never cut off
    tile = Image.new("RGB", (max(picture.width, title_px), picture.height + HEADER_PX), BACKGROUND)
    draw = ImageDraw.Draw(tile)
    draw.text((2, 6), micro(title), font=title_font, fill=INK)
    tile.paste(picture.convert("RGB"), (0, HEADER_PX))
    return tile


def grid(tiles: list[Image.Image], columns: int) -> Image.Image:
    """Panels in rows of `columns`."""
    return column([row(tiles[i:i + columns]) for i in range(0, len(tiles), columns)], gap_px=GAP_PX)


def _wrap(draw: ImageDraw.ImageDraw, text: str, text_font, width_px: int) -> list[str]:
    """Greedy word wrap to lines of at most width_px."""
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if draw.textlength(trial, font=text_font) <= width_px or not lines[-1]:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


def note(block: Image.Image, text: str) -> Image.Image:
    """The figure with a small grey note below it (light, display levels: stated, not hidden)."""
    text_font, probe = font(NOTE_PT), ImageDraw.Draw(block)
    lines = _wrap(probe, micro(text), text_font, block.width)
    line_px = round(NOTE_PT * 1.35)
    out = Image.new("RGB", (block.width, block.height + 10 + line_px * len(lines)), BACKGROUND)
    out.paste(block, (0, 0))
    draw = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        draw.text((0, block.height + 10 + i * line_px), line, font=text_font, fill=MUTED)
    return out


def legend(block: Image.Image, items: list[tuple[tuple[float, float, float], str]]) -> Image.Image:
    """A color key under the figure: a square in each channel's merge color, then its label."""
    text_font, line_px, square_px = font(NOTE_PT), round(NOTE_PT * 1.6), NOTE_PT - 4
    probe, x, y, places = ImageDraw.Draw(block), 0, 0, []
    for color, label in items:
        width = square_px + 8 + probe.textlength(label, font=text_font)
        if x and x + width > block.width:
            x, y = 0, y + line_px
        places.append((x, y, color, label))
        x += width + 28
    out = Image.new("RGB", (block.width, block.height + 12 + y + line_px), BACKGROUND)
    out.paste(block, (0, 0))
    draw, top = ImageDraw.Draw(out), block.height + 12
    for x, y, color, label in places:
        fill = tuple(round(255 * c) for c in color)
        draw.rectangle([x, top + y + 4, x + square_px, top + y + 4 + square_px], fill=fill, outline=INK)
        draw.text((x + square_px + 8, top + y), label, font=text_font, fill=INK)
    return out


def row(tiles: list[Image.Image], gap_px: int = GAP_PX) -> Image.Image:
    width = sum(t.width for t in tiles) + gap_px * (len(tiles) - 1)
    out = Image.new("RGB", (width, max(t.height for t in tiles)), BACKGROUND)
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + gap_px
    return out


def column(blocks: list[Image.Image], gap_px: int = 2 * GAP_PX) -> Image.Image:
    width = max(b.width for b in blocks)
    out = Image.new("RGB", (width, sum(b.height for b in blocks) + gap_px * (len(blocks) - 1)), BACKGROUND)
    y = 0
    for b in blocks:
        out.paste(b, (0, y))
        y += b.height + gap_px
    return out


def section(title: str, block: Image.Image) -> Image.Image:
    """A labelled group of panels (e.g. "A  Fading at 10x and 100x")."""
    title_font = font(SECTION_PT, bold=True)
    width_px = max(block.width, round(ImageDraw.Draw(block).textlength(title, font=title_font)) + 4)
    head = Image.new("RGB", (width_px, SECTION_PT + 18), BACKGROUND)
    ImageDraw.Draw(head).text((0, 4), title, font=title_font, fill=MUTED)
    return column([head, block], gap_px=4)


def save(figure: Image.Image, name: str) -> None:
    """Add a white margin and write an optimized 256-color PNG. Error-diffusion dithering keeps
    smooth color gradients (haze, glow) free of visible bands."""
    framed = Image.new("RGB", (figure.width + 2 * MARGIN_PX, figure.height + 2 * MARGIN_PX), BACKGROUND)
    framed.paste(figure, (MARGIN_PX, MARGIN_PX))
    path = OUT / name
    palette = framed.quantize(colors=256, method=Image.Quantize.MEDIANCUT)  # Pillow dithers only onto a given palette
    framed.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)
    print(f"  -> {path} ({path.stat().st_size / 1e3:.0f} kB, {framed.width} x {framed.height} px)")


# --- figures ----------------------------------------------------------------------------------
OBJECTIVES_4 = ("10x / 0.30 Dry", "40x / 0.75 Dry", "63x / 1.40 Oil", "100x / 1.45 Oil")
THREE_COLORS = ("DAPI", "GFP", "mCherry")
FOCUS_UM = 1.5  # the app's start focus: the cells' middle plane
# stage positions on a nucleus (the specimen layout does not depend on the seed), so every
# panel, even at 100x, has a cell in the middle
NUCLEUS_XY_UM = (24.0, -18.7)  # live cells
FIXED_NUCLEUS_XY_UM = (14.3, 25.1)  # fixed cells
CYTOSKELETON_NUCLEUS_XY_UM = (-4.3, -4.1)  # cytoskeleton cells: the nucleus nearest the origin
CYTOSKELETON_PLANE_UM = 0.35  # focal plane in the sample: the stress fibres near the glass (z 0.2-0.4 µm)


def fig1_magnifications() -> Image.Image:
    """Fixed cells (DAPI, actin, tubulin), one nucleus centered, at four magnifications."""
    microscope = VirtualMicroscope(seed=1)
    channels = [ChannelSetting(name, 0.05, 100.0) for name in ("DAPI", "GFP", "Cy5")]
    tiles = []
    for objective in OBJECTIVES_4:
        base = AcquisitionSettings(CYTOSKELETON, objective, 0.0, 0.05, 100.0, stage_xy_um=CYTOSKELETON_NUCLEUS_XY_UM)
        # every lens refocused on the fibres, as a user would (their parfocal errors differ)
        base = replace(base, focus_um=focus_for_depth(microscope, base, CYTOSKELETON_PLANE_UM))
        frames = multichannel(microscope, base, channels)
        na = presets.OBJECTIVES[objective].numerical_aperture
        tiles.append(panel(overlay(frames, high_percentile=99.0), f"{objective.split(' /')[0]}  ·  NA {na:.2f}",
                           fov_um(base, microscope)))
    keyed = legend(grid(tiles, 2), [(BLUE, "DAPI (DNA)"), (GREEN, "phalloidin-Alexa 488 (actin)"),
                                    (MAGENTA, "anti-tubulin-Alexa 647 (microtubules)")])
    return note(keyed, "Same light in every panel: 0.05 mW per laser, 100 ms, one color at a time. Each lens "
                       "focused on the actin fibres near the coverslip. Display: linear, each channel from its "
                       "20th to its 99th percentile, set per panel.")


def fig2_immersion() -> Image.Image:
    """Mitochondria (mito-mCherry): oil lens with and without oil; dry lens dry and with a stray oil drop."""
    microscope = VirtualMicroscope(seed=2)
    cube = dict(filter_cube_name="mCherry (561 / 610-60)", lasers_on_nm=(561.0,))
    pairs = [("63x / 1.40 Oil", [(None, "63x oil lens, with oil"), ("Air", "63x oil lens, no oil")]),
             ("40x / 0.75 Dry", [(None, "40x dry lens, dry"), ("Immersion oil", "40x dry lens, oil drop")])]
    groups = []
    for objective, cases in pairs:
        settings = AcquisitionSettings(LIVE, objective, FOCUS_UM, 0.1, 100.0, stage_xy_um=NUCLEUS_XY_UM, **cube)
        frames = [microscope.acquire(replace(settings, immersion_name=m)) for m, _ in cases]
        good, bad = (auto_contrast_limits(f) for f in frames)
        # each panel auto-contrasted (else the mistake is plain black); the tag says how much was boosted
        boost = (good[1] - good[0]) / max(bad[1] - bad[0], 1.0)
        field = fov_um(settings, microscope)
        groups.append(row([panel(grey(frames[0], good), cases[0][1], field),
                           panel(grey(frames[1], bad), cases[1][1], field, tag=f"display brightened {boost:.0f}x")]))
    return note(column(groups, gap_px=GAP_PX),
                "Mitochondria (mCherry channel), 0.1 mW, 100 ms. Display: "
                f"{GREY_LEVELS}; the tag says how much more the mistake was brightened than its good partner.")


def fig3_low_light() -> Image.Image:
    """The same cells with too little light and with enough light (EGFP, 40x)."""
    microscope = VirtualMicroscope(seed=3)
    cases = [(0.02, 20.0, "Too little light"), (0.05, 200.0, "Enough light")]
    tiles = []
    for power_mw, exposure_ms, title in cases:
        settings = AcquisitionSettings(LIVE, "40x / 0.75 Dry", FOCUS_UM, power_mw, exposure_ms,
                                       stage_xy_um=NUCLEUS_XY_UM)
        frame = microscope.acquire(settings)
        peak = float(np.percentile(microscope.mean_photon_image(settings), 99.9))
        tiles.append(panel(grey(frame, auto_contrast_limits(frame)), title, fov_um(settings, microscope),
                           tag=f"{power_mw:g} mW · {exposure_ms:g} ms · ~{peak:.0f} photons"))
    return note(row(tiles), "EGFP channel, 40x. Photons: mean per pixel at the brightest spots (99.9th "
                            f"percentile). Display: {GREY_LEVELS}.")


def fig4_crosstalk() -> Image.Image:
    """Fixed cells: the GFP channel, and the mCherry channel recorded sequentially and simultaneously."""
    microscope = VirtualMicroscope(seed=4)
    base = AcquisitionSettings(FIXED, "63x / 1.40 Oil", FOCUS_UM, 0.05, 100.0, stage_xy_um=FIXED_NUCLEUS_XY_UM)
    channels = [ChannelSetting(name, 0.05, 100.0) for name in THREE_COLORS]
    sequential = multichannel(microscope, base, channels, SEQUENTIAL)
    simultaneous = multichannel(microscope, base, channels, SIMULTANEOUS)
    field = fov_um(base, microscope)
    # both mCherry frames on the same levels: from the background up to the brightest leak
    limits = (float(np.median(sequential["mCherry"])), float(np.percentile(simultaneous["mCherry"], 99.5)))
    tiles = row([
        panel(grey(sequential["GFP"], auto_contrast_limits(sequential["GFP"])), "GFP channel", field),
        panel(grey(sequential["mCherry"], limits), "mCherry, sequential", field, tag="561 nm only"),
        panel(grey(simultaneous["mCherry"], limits), "mCherry, simultaneous", field, tag="405 + 488 + 561 nm"),
    ])
    return note(tiles, "Fixed cells, 63x, 0.05 mW per laser, 100 ms. Display: linear, grey; GFP from its 0.1st "
                       "to its 99.9th percentile; both mCherry panels on the same levels (from the background "
                       "to the 99.5th percentile of the simultaneous frame).")


BLEACH_TIMES_S = (0.0, 10.0, 30.0)


def bleaching_series(objective: str, seed: int) -> list[Image.Image]:
    """EGFP under continuous 1 mW light at one spot; every frame on the levels of the first."""
    microscope = VirtualMicroscope(seed=seed)
    settings = AcquisitionSettings(FIXED, objective, FOCUS_UM, 1.0, 100.0, stage_xy_um=FIXED_NUCLEUS_XY_UM)
    tiles, limits, elapsed_s = [], None, 0.0
    for t_s in BLEACH_TIMES_S:
        microscope.illuminate([(settings, 1.0)], t_s - elapsed_s, bleach=True)
        elapsed_s = t_s
        frame = microscope.acquire(settings)
        limits = limits or auto_contrast_limits(frame)
        tiles.append(panel(grey(frame, limits), f"{objective.split(' /')[0]}  ·  {t_s:g} s of light",
                           fov_um(settings, microscope)))
    return tiles


def draw_boundary(tile: Image.Image, x_px: int) -> None:
    """Dashed vertical line through a panel (below its header)."""
    draw = ImageDraw.Draw(tile)
    for y in range(HEADER_PX + 40, tile.height, 16):
        draw.line([(x_px, y), (x_px, min(y + 8, tile.height - 1))], fill=(255, 210, 0), width=2)


def fig5_photobleaching() -> Image.Image:
    """A: fading at 10x and 100x at the same laser power. B: the dark spot left behind (40x)."""
    part_a = column([row(bleaching_series(o, seed=5)) for o in ("10x / 0.30 Dry", "100x / 1.45 Oil")], gap_px=GAP_PX)
    microscope = VirtualMicroscope(seed=6)
    x_um, y_um = FIXED_NUCLEUS_XY_UM
    here = AcquisitionSettings(FIXED, "40x / 0.75 Dry", FOCUS_UM, 1.0, 100.0)
    field = fov_um(here, microscope)
    # bleach a quarter field left of the cell, then center the cell: the old edge runs through it
    here = replace(here, stage_xy_um=(x_um - 0.25 * field, y_um))
    moved = replace(here, stage_xy_um=(x_um + 0.25 * field, y_um))
    before = microscope.acquire(here)
    limits = auto_contrast_limits(before)
    microscope.illuminate([(here, 1.0)], 120.0, bleach=True)
    shifted = panel(grey(microscope.acquire(moved), limits), "Stage moved half a field", field,
                    tag="bleached  |  fresh")
    draw_boundary(shifted, PANEL_PX // 2)  # the edge of the old field of view
    part_b = row([panel(grey(before, limits), "40x  ·  fresh field", field),
                  panel(grey(microscope.acquire(here), limits), "40x  ·  after 120 s", field), shifted])
    return note(column([section("A   Same laser power (1 mW) at 10x and 100x", part_a),
                        section("B   Shutter left open, then the stage moves on", part_b)]),
                "Fixed cells, EGFP channel, 1 mW, 100 ms frames. Display: linear, grey; in each row every "
                "frame on the levels of its first frame (0.1st to 99.9th percentile).")


def fig6_transmitted() -> Image.Image:
    """Unstained live cells at 40x: brightfield, phase contrast (Ph2 lens and annulus), DIC."""
    microscope = VirtualMicroscope(seed=7)
    light = dict(illumination="Transmitted light", lasers_on_nm=())
    cases = [("40x / 0.75 Dry", "Brightfield", "Brightfield"), ("40x / 0.75 Dry Ph2", "Ph2", "Phase contrast (Ph2)"),
             ("40x / 0.75 Dry", "DIC", "DIC")]
    tiles = []
    for objective, condenser, title in cases:
        settings = AcquisitionSettings(LIVE, objective, FOCUS_UM, 0.0, 20.0, condenser=condenser,
                                       stage_xy_um=NUCLEUS_XY_UM, **light)
        frame = microscope.acquire(settings).astype(np.float32)
        background = float(np.median(frame))
        limits = (0.4 * background, 1.6 * background)  # the same +/-60 % around the background for all three
        tiles.append(panel(grey(frame, limits), title, fov_um(settings, microscope)))
    return note(row(tiles), "Unstained live cells, 40x, transmitted light, 20 ms. Display: linear, grey, the "
                            "same range for all three: the background ± 60 %.")


# (sample, short name, labels recorded, (10x focus, stage), (63x focus, stage)): focus is the
# focus-knob position; every 63x view lies inside its 10x view
THICK_SAMPLES = (
    (WORM, "C. elegans", ("DAPI", "GFP", "mCherry"), (30.0, (0.0, 0.0)), (25.0, (0.0, -17.0))),
    (ZEBRAFISH, "Zebrafish embryo", ("GFP", "mCherry"), (80.0, (0.0, 0.0)), (72.0, (-75.0, 0.0))),
    (ARABIDOPSIS, "Arabidopsis leaf", ("DAPI", "GFP", "mCherry", "Cy5"), (6.0, (0.0, 0.0)), (6.0, (35.5, -11.6))),
)


def fig7_thick_samples() -> Image.Image:
    """The three thick samples (worm, zebrafish embryo, Arabidopsis leaf) at 10x and 63x, all labels merged."""
    columns = []
    for specimen, short, labels, *views in THICK_SAMPLES:
        microscope = VirtualMicroscope(seed=10)  # a fresh microscope per sample frees the last one's memory
        channels = [ChannelSetting(name, 0.5, 100.0) for name in labels]
        tiles = []
        for objective, (focus_um, stage_xy_um) in zip(("10x / 0.30 Dry", "63x / 1.40 Oil"), views):
            base = AcquisitionSettings(specimen, objective, focus_um, 0.5, 100.0, stage_xy_um=stage_xy_um)
            frames = multichannel(microscope, base, channels)
            # chlorophyll (Cy5) grey: the leaf's mCherry nuclei are already magenta
            tiles.append(panel(overlay(frames, colors={"Cy5": GREY}), f"{short}  ·  {objective.split(' /')[0]}",
                               fov_um(base, microscope)))
        columns.append(column(tiles, gap_px=GAP_PX))
    return note(row(columns), "Colors: blue DAPI channel, green GFP, magenta mCherry, grey Cy5 (chlorophyll). "
                              "0.5 mW per laser, 100 ms, one color at a time. Display: "
                              f"{AUTO_LEVELS}.")


# --- figure 8: a thick sample (zebrafish embryo) ---------------------------------------------
FISH_LABELS = ("GFP", "mCherry")
TRUNK_XY_UM = (-75.0, 0.0)  # an intersegmental vessel pair in the trunk (left and right side of the fish)
SIDE_DEPTH_UM, SIDE_UM_PER_PX = 180.0, 0.3  # side views: 0-180 um deep, true proportions
SIDE_WIDTH_UM = {"10x": 150.0}  # the 10x side view shows only the middle of its field


def fish_settings(objective: str, stage_xy_um: tuple[float, float], focus_um: float = 0.0) -> AcquisitionSettings:
    return AcquisitionSettings(ZEBRAFISH, objective, focus_um, 0.5, 100.0, stage_xy_um=stage_xy_um)


def focus_for_depth(microscope: VirtualMicroscope, settings: AcquisitionSettings, depth_um: float) -> float:
    """Focus-knob position that puts the focal plane depth_um into the sample: f = z / scale - parfocal error."""
    return depth_um / microscope.axial_scale(settings) - presets.OBJECTIVES[settings.objective_name].parfocal_error_um


def fish_view(microscope, objective, depth_um, title, tag=None) -> Image.Image:
    """One en-face trunk view at a depth in the sample, both labels merged."""
    base = fish_settings(objective, TRUNK_XY_UM)
    base = replace(base, focus_um=focus_for_depth(microscope, base, depth_um))
    frames = multichannel(microscope, base, [ChannelSetting(n, 0.5, 100.0) for n in FISH_LABELS])
    return panel(overlay(frames), title, fov_um(base, microscope), tag=tag)


def side_section(microscope, base: AcquisitionSettings, step_um: float):
    """Record a Z-stack from the coverslip up to SIDE_DEPTH_UM (or until the lens touches the
    coverslip) and keep the middle row of every frame: (depths in the sample, {label: (planes, width)})."""
    acquisitions = channel_acquisitions(base, [ChannelSetting(n, 0.5, 100.0) for n in FISH_LABELS], SEQUENTIAL)
    depths, rows = [], {n: [] for n in acquisitions}
    for knob_um in np.arange(focus_for_depth(microscope, base, 0.0), 1e4, step_um):
        plane = replace(base, focus_um=float(knob_um))
        depth_um = microscope.focal_plane_um(plane)
        if depth_um > SIDE_DEPTH_UM or (depths and depth_um <= depths[-1]):
            break  # deep enough, or the lens touches the coverslip (the focal plane stops moving)
        depths.append(depth_um)
        for name, settings in acquisitions.items():
            rows[name].append(microscope.acquire(replace(settings, focus_um=float(knob_um)))[PANEL_PX // 2])
    return np.array(depths), {n: np.array(r, dtype=np.float32) for n, r in rows.items()}


def side_view(depths_um, sections, field_um, width_um, title) -> Image.Image:
    """Side view in true proportions, coverslip at the bottom; depths the lens cannot reach are hatched."""
    out_depth = np.arange(SIDE_DEPTH_UM, 0.0, -SIDE_UM_PER_PX)  # top row = deepest
    out_x = np.arange(-width_um / 2, width_um / 2, SIDE_UM_PER_PX)
    in_x = (np.arange(PANEL_PX) + 0.5 - PANEL_PX / 2) * field_um / PANEL_PX
    grids = []
    for name in FISH_LABELS:
        lateral = np.array([np.interp(out_x, in_x, r) for r in sections[name]])  # (planes, out width)
        nearest = np.abs(depths_um[:, None] - out_depth[None, :]).argmin(axis=0)
        grids.append(lateral[nearest])  # each recorded plane shown as one band, as in the app's side view
    rgb = false_color_overlay(grids, [overlay_limits(g) for g in grids], [FIGURE_COLORS[n] for n in FISH_LABELS])
    stopped_early = depths_um[-1] < SIDE_DEPTH_UM - 5.0  # the lens touched the coverslip before 180 um
    unreachable = (out_depth > depths_um[-1] + SIDE_UM_PER_PX) & stopped_early
    stripes = (np.add.outer(np.arange(len(out_depth)), np.arange(len(out_x))) // 6) % 2 == 0
    rgb[unreachable[:, None] & stripes] = (70, 70, 70)
    rgb[unreachable[:, None] & ~stripes] = (25, 25, 25)
    return panel(rgb, title, width_um)


def fig8_zebrafish_depth() -> Image.Image:
    """Zebrafish embryo trunk: haze and depth en face, and side views from Z-stacks at 10x, 40x and 63x."""
    microscope = VirtualMicroscope(seed=11)
    part_a = row([fish_view(microscope, "10x / 0.30 Dry", 62.0, "10x  ·  62 µm deep"),
                  fish_view(microscope, "63x / 1.40 Oil", 62.0, "63x  ·  62 µm deep", tag="near-side vessel"),
                  fish_view(microscope, "63x / 1.40 Oil", 99.0, "63x  ·  99 µm deep", tag="far-side vessel")])
    strips = []
    for objective, step_um, title in (("10x / 0.30 Dry", 2.0, "10x  ·  NA 0.30"),
                                      ("40x / 0.75 Dry", 1.0, "40x  ·  NA 0.75"),
                                      ("63x / 1.40 Oil", 1.5, "63x  ·  NA 1.40")):
        base = fish_settings(objective, TRUNK_XY_UM)
        field_um = fov_um(base, microscope)
        depths_um, sections = side_section(microscope, base, step_um)
        width_um = SIDE_WIDTH_UM.get(objective.split(" /")[0], field_um)
        strips.append(side_view(depths_um, sections, field_um, width_um, title))
    return note(column([section("A   Same fish, two objectives, two depths (trunk)", part_a),
                        section("B   Side views from Z-stacks (true proportions, coverslip at the bottom)",
                                row(strips))]),
                "Green: blood vessels (GFP), magenta: muscle (mCherry); 0.5 mW per laser, 100 ms. Display: "
                f"{AUTO_LEVELS}. Side views: each recorded plane is one band; hatched: deeper than the lens "
                "can focus.")


FIGURES = {
    1: ("fig1-magnifications-cytoskeleton.png", fig1_magnifications),
    2: ("fig2-immersion-mistake.png", fig2_immersion),
    3: ("fig3-low-light-noise.png", fig3_low_light),
    4: ("fig4-channel-crosstalk.png", fig4_crosstalk),
    5: ("fig5-photobleaching-combined.png", fig5_photobleaching),
    6: ("fig6-transmitted-light.png", fig6_transmitted),
    7: ("fig7-thick-samples.png", fig7_thick_samples),
    8: ("fig8-zebrafish-depth.png", fig8_zebrafish_depth),
}


def main() -> None:
    import time
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = [int(a) for a in sys.argv[1:]] or list(FIGURES)
    for number in chosen:
        name, make = FIGURES[number]
        start = time.perf_counter()
        print(f"Figure {number}: {make.__doc__.splitlines()[0]}")
        save(make(), name)
        print(f"  {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
