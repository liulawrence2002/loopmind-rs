#!/usr/bin/env python3
"""SVG figure to a vector PDF for the paper: svg2pdf.py in.svg out.pdf

The title drawn inside the figure is removed and the space it took is cropped, because the
paper's caption does that job. Uses the system's librsvg and cairo libraries directly
(present on a desktop Linux; librsvg2-2 and libcairo2 on Debian and Ubuntu).
"""

import ctypes
import re
import sys
from pathlib import Path

TITLE_HEIGHT = 30


def without_title(svg):
    """Drop a bold text element in the top strip, and crop the strip."""
    title = re.search(r'<text\b[^>]*\by="(\d+(?:\.\d+)?)"[^>]*font-weight="600"[^>]*>[^<]*</text>\s*', svg)
    box = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    if not title or not box or float(title[1]) > TITLE_HEIGHT:
        return svg
    width, height = float(box[1]), float(box[2]) - TITLE_HEIGHT
    svg = svg.replace(title[0], "", 1)
    svg = re.sub(r'viewBox="[^"]*"', f'viewBox="0 {TITLE_HEIGHT} {width:g} {height:g}"', svg, count=1)
    return re.sub(r'(<svg\b[^>]*?)\bheight="[\d.]+"', rf'\g<1>height="{height:g}"', svg, count=1)


class Rectangle(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("x", "y", "width", "height")]


def function(library, name, result, *arguments):
    f = getattr(library, name)
    f.restype, f.argtypes = result, arguments
    return f


def main(source, target):
    try:
        rsvg, cairo = ctypes.CDLL("librsvg-2.so.2"), ctypes.CDLL("libcairo.so.2")
    except OSError as err:
        sys.exit(f"cannot convert SVG: {err}. Install librsvg2-2 and libcairo2.")
    ptr, dbl = ctypes.c_void_p, ctypes.c_double
    load = function(rsvg, "rsvg_handle_new_from_data", ptr, ctypes.c_char_p, ctypes.c_size_t, ptr)
    size = function(rsvg, "rsvg_handle_get_intrinsic_size_in_pixels", ctypes.c_int, ptr,
                    ctypes.POINTER(dbl), ctypes.POINTER(dbl))
    render = function(rsvg, "rsvg_handle_render_document", ctypes.c_int, ptr, ptr,
                      ctypes.POINTER(Rectangle), ptr)
    surface_new = function(cairo, "cairo_pdf_surface_create", ptr, ctypes.c_char_p, dbl, dbl)
    context_new = function(cairo, "cairo_create", ptr, ptr)
    context_free = function(cairo, "cairo_destroy", None, ptr)
    finish = function(cairo, "cairo_surface_finish", None, ptr)
    status = function(cairo, "cairo_surface_status", ctypes.c_int, ptr)
    surface_free = function(cairo, "cairo_surface_destroy", None, ptr)

    data = without_title(Path(source).read_text(encoding="utf-8")).encode()
    handle = load(data, len(data), None)
    width, height = dbl(), dbl()
    if not handle or not size(handle, ctypes.byref(width), ctypes.byref(height)):
        sys.exit(f"{source} is not an SVG with a width and height")
    view = Rectangle(0, 0, width.value * 0.75, height.value * 0.75)  # px to pt
    surface = surface_new(str(target).encode(), view.width, view.height)
    context = context_new(surface)
    drawn = render(handle, context, ctypes.byref(view), None)
    context_free(context)
    finish(surface)
    failed = status(surface)
    surface_free(surface)
    if not drawn or failed:
        sys.exit(f"could not render {source} to {target}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
