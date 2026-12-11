"""Image preparation and visual comparison for screenshot recognition."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from data import INK_THRESHOLD, grayscale_on_white


@dataclass(frozen=True)
class Screenshot:
    ink: Image.Image
    needs_adaptation: bool

    def rescaled_inputs(self):
        # These are raw heights, before the model preprocessing halves them.
        largest = min(self.ink.height, 104)
        heights = (largest, *(height for height in (68, 84, 52) if height < largest))
        return rescale_ink(self.ink, heights)


def rescale_ink(ink, heights):
    for height in heights:
        width = max(1, round(ink.width * height / ink.height))
        yield ink.resize((width, height), Image.Resampling.LANCZOS)


def ink_bounds(image, threshold):
    return image.point(lambda value: 255 if value < threshold else 0).getbbox()


def inspect_screenshot(image):
    gray = grayscale_on_white(image)
    reduced = np.asarray(gray.resize((32, 32), Image.Resampling.BOX))
    edges = np.concatenate((reduced[0], reduced[-1], reduced[:, 0], reduced[:, -1]))
    inverted = np.median(edges) < 110 and np.median(reduced) < 140
    if inverted:
        gray = ImageOps.invert(gray)

    full_bounds = ink_bounds(gray, INK_THRESHOLD)
    if full_bounds is None:
        raise ValueError("image contains no pixels below the ink threshold")
    threshold = 235
    tight_bounds = ink_bounds(gray, threshold)
    if tight_bounds is None:
        tight_bounds = full_bounds
        threshold = INK_THRESHOLD
    full_width, full_height = full_bounds[2] - full_bounds[0], full_bounds[3] - full_bounds[1]
    ink = gray.crop(tight_bounds)

    histogram = np.cumsum(ink.histogram()[:threshold])
    dark = int(np.searchsorted(histogram, max(1.0, 0.05 * histogram[-1])))
    white = max(244, threshold + 1)
    values = [min(255, max(0, round((value - dark) * 255 / (white - dark))))
              for value in range(256)]
    ink = ink.point(values)
    has_frame = full_width > 1.10 * ink.width or full_height > 1.10 * ink.height
    return Screenshot(ink, bool(inverted or has_frame or ink.height > 122 or dark > 55))


def tight_part(image, box):
    part = image.crop(box)
    bounds = ink_bounds(part, 205)
    return part.crop(bounds) if bounds else None


def split_fraction(ink):
    """Locate a wide fraction rule with substantial ink above and below it."""
    width, height = ink.size
    if width < 80 or height < 44:
        return None
    mask = np.asarray(ink) < 145
    top, bottom = round(height * 0.20), round(height * 0.80)
    min_width = max(42, 0.31 * width)
    rules = []
    for y in range(top, bottom):
        edges = np.flatnonzero(np.diff(np.r_[False, mask[y], False]))
        rules.extend((end - start, start, end, y) for start, end in edges.reshape(-1, 2)
                     if end - start >= min_width)
    if not rules:
        return None
    length, left, right, center = max(rules)
    bar_rows = [y for size, start, end, y in rules if size >= 0.8 * length
                and abs(start - left) + abs(end - right) <= 0.12 * length]
    if max(bar_rows) - min(bar_rows) > max(5, 0.05 * height):
        return None
    if any(size >= 0.75 * length and abs(y - center) > 0.08 * height
           for size, _, _, y in rules):
        return None

    numerator = tight_part(ink, (left, 0, right, min(bar_rows)))
    denominator = tight_part(ink, (left, max(bar_rows) + 1, right, height))
    if any(part is None or part.height < 0.18 * height or part.width < 0.20 * length
           for part in (numerator, denominator)):
        return None

    prefix = tight_part(ink, (0, 0, left, height)) if left else None
    # Ignore the one-pixel antialiased edge of the bar when looking for a suffix.
    suffix = tight_part(ink, (right + 2, 0, width, height)) if right + 2 < width else None
    return prefix, numerator, denominator, suffix


def split_at_wide_gap(ink):
    columns = (np.asarray(ink) < 195).any(axis=0)
    runs = np.flatnonzero(np.diff(np.r_[False, columns, False])).reshape(-1, 2)
    if len(runs) < 2:
        return None
    gaps = runs[1:, 0] - runs[:-1, 1]
    index = int(gaps.argmax())
    if gaps[index] < max(5, 0.12 * ink.height):
        return None
    cut = int((runs[index, 1] + runs[index + 1, 0]) // 2)
    if min(cut, ink.width - cut) < 0.4 * ink.height:
        return None
    return tight_part(ink, (0, 0, cut, ink.height)), tight_part(ink, (cut, 0, ink.width, ink.height))


def visual_mask(ink):
    canvas = Image.new("L", (424, 112))
    scale = min(412 / ink.width, 100 / ink.height)
    size = max(1, round(ink.width * scale)), max(1, round(ink.height * scale))
    resized = ink.resize(size, Image.Resampling.LANCZOS)
    strokes = resized.point(lambda value: 255 if value < 195 else 0)
    canvas.paste(strokes, ((canvas.width - size[0]) // 2, (canvas.height - size[1]) // 2))
    return np.asarray(canvas) != 0, np.asarray(canvas.filter(ImageFilter.MaxFilter(9))) != 0


def visual_match(reference_mask, rendered):
    try:
        candidate_mask = visual_mask(inspect_screenshot(rendered).ink)
    except ValueError:
        return 0.0
    reference, near_reference = reference_mask
    candidate, near_candidate = candidate_mask
    if not reference.any() or not candidate.any():
        return 0.0
    recall, precision = near_candidate[reference].mean(), near_reference[candidate].mean()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def repetitive_output(tokens, termination):
    # A few literal spacing tokens are valid LaTeX. A dominant uninterrupted
    # run indicates that another input variant is worth trying.
    limit = max(40, 0.65 * len(tokens))
    spacing = {"~", r"\!", r"\,", r"\;", r"\quad", r"\qquad", r"\\"}
    return any((termination == "length_cap" or token in spacing) and sum(1 for _ in run) >= limit
               for token, run in groupby(tokens))
