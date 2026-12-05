"""Render a photograph as plain ASCII text, a PNG and a font-independent SVG using Pillow.

Example (from the repository root):
    python scripts/generate_ascii.py .git/profile-inputs/portrait.png --preset jinansh
For another photograph, omit the preset and optionally supply --crop L T R B.
"""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


PAPER, INK = "black", "white"
CELL = (9, 23)  # Approximate column width and line spacing in the dark editor.
RAMPS = {"classic": "@%#*+=-:.", "short": "@#+:.", "fine": "@MW%&#8BOoa*+=;:-,."}


# Left and right silhouette edges traced on a 372 x 542 preview of the preset crop.
# Each row is (height, left edge, right edge); the ears and collar are included.
PORTRAIT_EDGES = [
    (26, 159, 179), (31, 141, 211), (39, 116, 243), (49, 99, 263),
    (68, 81, 290), (80, 72, 309), (91, 53, 321), (111, 39, 330),
    (145, 31, 339), (174, 29, 344), (198, 34, 342), (220, 42, 335),
    (243, 49, 325), (265, 49, 320), (266, 37, 319), (277, 31, 318),
    (282, 30, 328), (289, 28, 332), (326, 31, 327), (351, 32, 326),
    (362, 36, 325), (370, 51, 320), (382, 55, 311), (385, 56, 303),
    (410, 63, 297), (435, 74, 285), (452, 84, 272), (462, 84, 263),
    (490, 81, 258), (501, 77, 257), (511, 67, 258), (516, 52, 259),
    (531, 37, 268), (541, 10, 282),
]


FACE_AXIS = 181  # Horizontal center on the 372-pixel-wide reference crop.


def balance_face(image):
    """Align paired landmarks in the preset crop using a smooth, local mesh."""
    # Source coordinates on the same 372 x 542 reference as the silhouette.
    # The first and last rows anchor the forehead and chin.
    landmarks = [
        ((108, 198), (254, 198)),
        ((108, 235), (259, 250)),  # brow arches
        ((116, 279), (253, 287)),  # pupils
        ((146, 373), (198, 375)),  # nostrils
        ((109, 418), (240, 415)),  # mouth corners
        ((111, 465), (251, 465)),
    ]
    scale = image.width / 372
    mesh = []
    # Use fixed output columns. Map each pair back to its source positions,
    # keeping their separation and moving their midpoint to the facial axis.
    axis = FACE_AXIS
    for (a, b), (c, d) in zip(landmarks, landmarks[1:]):
        top, bottom = round((a[1] + b[1]) * scale / 2), round((c[1] + d[1]) * scale / 2)
        # Narrow strips approximate a continuous inverse warp across each row.
        def source(x, left, right):
            mid_y = (left[1] + right[1]) / 2
            half_span = (right[0] - left[0]) / 2
            anchors = [(57, (57, mid_y)), (axis - half_span, left),
                       (axis + half_span, right), (306, (306, mid_y))]
            for (x0, p0), (x1, p1) in zip(anchors, anchors[1:]):
                if x <= x1:
                    t = (x - x0) / (x1 - x0)
                    return tuple(scale * (v + t * (w - v)) for v, w in zip(p0, p1))
        for x in range(57, 306, 3):
            end = min(x + 3, 306)
            box = (round(x * scale), top, round(end * scale), bottom)
            quad = (*source(x, a, b), *source(x, c, d),
                    *source(end, c, d), *source(end, a, b))
            mesh.append((box, quad))
    warped = image.transform(image.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)
    bounds = (round(57 * scale), round(198 * scale), round(306 * scale), round(465 * scale))
    image.paste(warped.crop(bounds), bounds)
    return image


def balance_neck(gray):
    """Reflect the right neck and collar across the same axis as the face."""
    # A single integer reflection keeps corresponding ASCII cells aligned.
    mirror_sum = round(2 * FACE_AXIS * gray.width / 372 - 1)
    for y in range(gray.height):
        ref_y = (y + 0.5) * 542 / gray.height
        if ref_y <= 452:
            continue
        for x in range((mirror_sum + 1) // 2):
            distance = FACE_AXIS - (x + 0.5) * 372 / gray.width
            # Follow the curved jaw: the neck begins higher beside the cheeks.
            jaw_y = max(452, 510 - 58 * (distance / 95) ** 2)
            weight = min(1, max(0, (ref_y - jaw_y) / 10))
            original = gray.getpixel((x, y))
            opposite = gray.getpixel((mirror_sum - x, y))
            gray.putpixel((x, y), round(original + weight * (opposite - original)))
    return gray


def sample(photo, crop, preset, columns):
    photo = ImageOps.exif_transpose(photo).convert("RGBA")
    mask = photo.getchannel("A")
    if preset == "jinansh":
        if photo.size != (1792, 2390):
            raise ValueError("The jinansh preset requires the original 1792 x 2390 photo.")
        crop = (435, 345, 1365, 1700)
    if crop:
        left, top, right, bottom = crop
        if not (0 <= left < right <= photo.width and 0 <= top < bottom <= photo.height):
            raise ValueError("Crop coordinates must form a rectangle inside the photo.")
        photo, mask = photo.crop(crop), mask.crop(crop)
    if not mask.getbbox():
        raise ValueError("The selected image area is transparent.")
    rows = max(1, round(columns * photo.height / photo.width * CELL[0] / CELL[1]))
    size = (columns, rows)
    # Composite before resampling to keep invisible RGB values out of the edges.
    paper = Image.new("RGB", photo.size, PAPER)
    paper.paste(photo.convert("RGB"), mask=mask)
    gray = paper.convert("L")
    if preset == "jinansh":
        gray = balance_face(gray)
    gray = gray.resize(size, Image.Resampling.LANCZOS)
    gray = ImageOps.autocontrast(gray, cutoff=(2, 2))
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=125, threshold=3))
    if preset == "jinansh":
        left_edge = [(left, y) for y, left, right in PORTRAIT_EDGES]
        right_edge = [(right, y) for y, left, right in reversed(PORTRAIT_EDGES)]
        silhouette = Image.new("L", (372, 542))
        ImageDraw.Draw(silhouette).polygon(left_edge + right_edge, fill=255)
        cells = silhouette.resize(size, Image.Resampling.BOX).point(lambda v: 255 if v >= 128 else 0)
        # Mask after tone processing so the original face shading stays intact.
        gray = Image.composite(gray, Image.new("L", size), cells)
        gray = balance_neck(gray)
    return gray



def glyph_tiles(ramp):
    # Use normal-weight editor glyphs with one baseline for letters and punctuation.
    try:
        font = ImageFont.truetype("consola.ttf", 16)
    except OSError:
        font = ImageFont.load_default(size=15)
    tiles = {}
    for char in ramp:
        tile = Image.new("1", CELL)
        ImageDraw.Draw(tile).text((0, 16), char, font=font, fill=1, anchor="ls")
        tiles[char] = tile
    return tiles


def glyph_path(tile):
    # One SVG subpath per horizontal run of ink. The viewer needs no installed font.
    runs = []
    for y in range(tile.height):
        x = 0
        while x < tile.width:
            start = x
            while x < tile.width and tile.getpixel((x, y)):
                x += 1
            if x > start:
                runs.append(f"M{start} {y}h{x-start}v1h{start-x}z")
            x += 1
    return "".join(runs)


def render(gray, ramp, prefix):
    tiles = glyph_tiles(" " + ramp)
    area = {char: sum(tile.histogram()[1:]) for char, tile in tiles.items()}
    # Match the measured ink area of each glyph to the brightness of the source pixel on a dark background.
    max_ink = max(area.values())
    chars = [min(area, key=lambda char: abs(area[char] - max_ink * (v / 255)))
             for v in range(256)]
    width, height = gray.width * CELL[0], gray.height * CELL[1]
    png = Image.new("1", (width, height), PAPER)
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width),
                     height=str(height), viewBox=f"0 0 {width} {height}")
    svg.set("xmlns:xlink", "http://www.w3.org/1999/xlink")
    ET.SubElement(svg, "title").text = "Single-ink ASCII portrait"
    ET.SubElement(svg, "rect", width="100%", height="100%", fill=PAPER)
    defs = ET.SubElement(svg, "defs")
    for index, char in enumerate(ramp):
        ET.SubElement(defs, "path", id=f"g{index}", d=glyph_path(tiles[char]))
    letters = ET.SubElement(svg, "g", fill=INK)
    rows = []
    for y in range(gray.height):
        row = "".join(chars[gray.getpixel((x, y))] for x in range(gray.width))
        rows.append(row)
        for x, char in enumerate(row):
            if char == " ":
                continue
            left, top = x * CELL[0], y * CELL[1]
            box = (left, top, left + CELL[0], top + CELL[1])
            png.paste(255, box, tiles[char])
            ET.SubElement(letters, "use", x=str(left), y=str(top),
                          attrib={"xlink:href": f"#g{ramp.index(char)}"})
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".txt").write_text("\n".join(rows) + "\n", encoding="ascii")
    png.save(prefix.with_suffix(".png"), optimize=True)
    ET.ElementTree(svg).write(prefix.with_suffix(".svg"), encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    framing = parser.add_mutually_exclusive_group()
    framing.add_argument("--preset", choices=["jinansh"])
    framing.add_argument("--crop", nargs=4, type=int, metavar=("L", "T", "R", "B"))
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--ramp", choices=RAMPS, default="fine")
    parser.add_argument("--output", type=Path, default=Path("assets/hero/portrait-ascii"),
                        help="Output filename prefix for TXT, PNG and SVG")
    args = parser.parse_args()
    if not 8 <= args.columns <= 240:
        parser.error("--columns must be between 8 and 240")
    try:
        with Image.open(args.photo) as photo:
            gray = sample(photo, args.crop, args.preset, args.columns)
        render(gray, RAMPS[args.ramp], args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
