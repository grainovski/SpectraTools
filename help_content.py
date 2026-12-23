"""Builds the three Help-menu pages (HowTo, Knowledge Database, About) as
self-contained HTML strings, and opens a generated page in the system's
default web browser. No external files, no external links -- Knowledge
Database's figures (help_figures.py) are embedded as base64 data URIs, so
a generated page has zero dependencies once written to disk."""

import base64
import functools
import html
import os
import shutil
import subprocess
import re
import sys
import tempfile
import unicodedata

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

from help_figures import (
    align_figure,
    anatomy_of_a_fit_figure,
    calibration_curve_figure,
    efficiency_band_figure,
    efficiency_models_figure,
    gain_match_figure,
    integration_background_figure,
    labr_self_activity_figure,
    matrix_projection_cut_figure,
    multiplet_figure,
    sigma_fwhm_figure,
    tail_effect_figure,
    time_windows_figure,
)


def _embed_png(png_bytes):
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


_PAGE_CSS = """
body {
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    max-width: 900px;
    margin: 2rem auto;
    padding: 0 1.5rem;
    line-height: 1.5;
    color: #1a1a1a;
}
h1 { border-bottom: 2px solid #ccc; padding-bottom: 0.3rem; }
h2 { margin-top: 2.5rem; border-bottom: 1px solid #ddd; padding-bottom: 0.2rem; }
.toc { margin: 1rem 0; }
.toc ul { margin: 0.2rem 0; padding-left: 1.4rem; }
.toc-title { margin-bottom: 0.2rem; }
.toc-up { text-align: right; font-size: 0.85em; margin: 1rem 0 0; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #ccc; padding: 0.4rem 0.7rem; text-align: left; }
th { background: #f0f0f0; }
kbd {
    background: #eee;
    border: 1px solid #bbb;
    border-radius: 3px;
    padding: 0.1rem 0.4rem;
    font-family: monospace;
    font-size: 0.9em;
}
figure { margin: 1.5rem 0; text-align: center; }
figure img { max-width: 100%; border: 1px solid #ddd; }
figcaption { font-size: 0.9em; color: #555; margin-top: 0.4rem; }
@media (prefers-color-scheme: dark) {
    :root { color-scheme: dark; }
    body { background: #1e1e1e; color: #e0e0e0; }
    h1 { border-bottom-color: #555; }
    h2 { border-bottom-color: #444; }
    th, td { border-color: #555; }
    th { background: #2d2d2d; }
    kbd { background: #333; border-color: #666; }
    figure img { background: #fff; border-color: #555; }
    figcaption { color: #b0b0b0; }
}
"""


_HEADING_RE = re.compile(r"<h([23])>(.*?)</h\1>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _slug(heading_html):
    """Readable ascii id from a heading's HTML: tags and entities are
    resolved to text, accents folded, anything else non-alphanumeric
    (the Greek in a gamma-gamma title, a radical sign) dropped."""
    text = html.unescape(_TAG_RE.sub("", heading_html))
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "section"


def _with_contents(page_html, before=None, back_level="2"):
    """Gives every <h2>/<h3> of a page a unique id and inserts a clickable,
    nested Contents list before the <h2> whose text is `before` (None: the
    first <h2>, after the intro), plus a small back-link before each later
    heading of level `back_level` ("2" or "3"; the first such heading from
    the list onwards has none) and at the end. Nothing before the list gets
    a back-link. Built from the page's own headings, so a section added
    later appears by itself."""
    used = {"contents"}
    entries = []

    def add_id(m):
        level, inner = m.group(1), m.group(2)
        base = _slug(inner)
        slug, n = base, 2
        while slug in used:
            slug = f"{base}-{n}"
            n += 1
        used.add(slug)
        entries.append((level, slug, inner))
        return f'<h{level} id="{slug}">{inner}</h{level}>'

    out = _HEADING_RE.sub(add_id, page_html)
    items, open_li = [], False
    for level, slug, inner in entries:
        link = f'<a href="#{slug}">{inner}</a>'
        if level == "2":
            if open_li:
                items.append("</ul></li>" if open_li == "ul" else "</li>")
            items.append(f"<li>{link}")
            open_li = "li"
        else:
            if open_li == "li":
                items.append("<ul>")
                open_li = "ul"
            items.append(f"<li>{link}</li>")
    if open_li:
        items.append("</ul></li>" if open_li == "ul" else "</li>")
    toc = (
        '<div id="contents" class="toc">\n<p class="toc-title"><b>Contents</b></p>\n<ul>\n'
        + "\n".join(items)
        + "\n</ul>\n</div>\n"
    )
    up = '<p class="toc-up"><a href="#contents">&uarr; Contents</a></p>\n'
    if before is None:
        first = out.index("<h2 ")
    else:
        m = re.search(rf'<h2 id="[^"]*">{re.escape(before)}</h2>', out)
        if m is None:
            raise ValueError(f"no <h2> {before!r} to put the contents before")
        first = m.start()
    parts = re.split(rf"(?=<h{back_level} id=)", out[first:])
    # parts[0] runs up to the first heading of back_level (for the default,
    # the anchor <h2> itself); back-link before each later one
    # for h3 the anchor h2 is parts[0] and the first h3 is parts[1]: no link on either
    skip = 0 if back_level == "2" else 1
    body = "".join((up if i > skip else "") + p for i, p in enumerate(parts))
    return out[:first] + toc + body.rstrip("\n") + "\n" + up


def _page(title, body_html):
    """Wraps body_html in the shared doctype/head/style shell every Help
    page uses. `title` and `body_html` are always this module's own
    literal/generated content, never user input -- not escaped."""
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
{body_html}
</body>
</html>"""


def build_howto_html():
    """Every keyboard shortcut, grouped by menu, plus a short step-by-step
    guide for every operation -- content verified against main_window.py/
    fit_mode.py's actual behavior, not just the UI's stated labels (see
    commits c320353/2ce5fb2 for the factual corrections that came out of
    that verification)."""
    body = """
<h1>SpectraTools -- HowTo</h1>
<p>This page covers every keyboard shortcut in SpectraTools, grouped by
menu, followed by short step-by-step guides for every operation the
program supports.</p>

<h2>Keyboard shortcuts</h2>

<h3>File menu</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>Ctrl+O</kbd></td><td>Open a spectrum file</td></tr>
<tr><td><kbd>Ctrl+Shift+O</kbd></td><td>Open Matrix...</td></tr>
<tr><td><kbd>F5</kbd></td><td>Reload Spectrum (re-read the active spectrum from disk)</td></tr>
<tr><td><kbd>Ctrl+S</kbd></td><td>Save Spectrum...</td></tr>
<tr><td><kbd>Ctrl+W</kbd></td><td>Close Spectrum (remove the active spectrum from the program)</td></tr>
<tr><td><kbd>Ctrl+Q</kbd></td><td>Exit</td></tr>
</table>

<h3>View menu</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>Ctrl+G</kbd></td><td>Go To an energy or channel</td></tr>
<tr><td><kbd>Ctrl+Y</kbd></td><td>Toggle log-scale Y axis</td></tr>
<tr><td><kbd>Ctrl+1</kbd></td><td>Toggle the Spectra panel</td></tr>
<tr><td><kbd>Ctrl+D</kbd></td><td>Toggle dark theme</td></tr>
</table>

<h3>Operations menu</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>Ctrl+L</kbd></td><td>Calibration...</td></tr>
<tr><td><kbd>Ctrl+T</kbd></td><td>Toggle Calibration Active</td></tr>
<tr><td><kbd>Ctrl+Shift+L</kbd></td><td>Automatic Calibration...</td></tr>
<tr><td><kbd>Ctrl+M</kbd></td><td>Multiply by Factor...</td></tr>
<tr><td><kbd>Ctrl+R</kbd></td><td>Rebin by Factor...</td></tr>
<tr><td><kbd>Ctrl+N</kbd></td><td>Normalize Spectra</td></tr>
<tr><td><kbd>Ctrl+J</kbd></td><td>Align Spectra to Peak</td></tr>
<tr><td><kbd>Ctrl+K</kbd></td><td>Add Alignment Region (store the marked R region for Align)</td></tr>
<tr><td><kbd>Ctrl+Shift+K</kbd></td><td>Clear Alignment Regions</td></tr>
<tr><td><kbd>Ctrl+Shift+J</kbd></td><td>Undo Alignment</td></tr>
<tr><td><kbd>Ctrl+A</kbd></td><td>Add Spectra...</td></tr>
<tr><td><kbd>Ctrl+Shift+A</kbd></td><td>Subtract Spectra...</td></tr>
<tr><td><kbd>Ctrl+Shift+G</kbd></td><td>Sort List-Mode &gamma;&gamma; Data...</td></tr>
</table>

<h3>Plot toolbar</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>Ctrl+=</kbd></td><td>Zoom in (X axis)</td></tr>
<tr><td><kbd>Ctrl+-</kbd></td><td>Zoom out (X axis)</td></tr>
<tr><td><kbd>Ctrl+0</kbd></td><td>Show full spectrum</td></tr>
</table>
<p>The mouse wheel zooms the X axis about the cursor. <b>Dragging with
either mouse button held</b> slides the spectrum left and right at the
current zoom: the X axis keeps its width, and the Y axis rescales as you
go to fit whatever is now on screen, so a small peak is not left
flattened by a tall one that has scrolled out of view. The view stops at
the ends of the data.</p>
<p>Moving the mouse over a plot shows where it is in the window's status
bar: the channel and the counts there -- for every visible spectrum in the
main window, and for the projection on screen in a matrix panel -- plus
the energy in keV when a calibration is active. Opening another spectrum,
or adding one (a gate from a matrix panel, Add/Subtract, an efficiency
correction), keeps the X range you are looking at; only the
first spectrum opens at full scale, and <kbd>Ctrl+0</kbd> returns to full
scale at any time. Rebin is the exception: it shows the full spectrum
again.</p>
<p>The counts in the readout are shown as they are held. Whole-number counts
-- every spectrum read from a file, and a matrix of whole counts -- appear
with all their digits. A count that is not a whole number -- in a cut, a
subtracted or scaled spectrum, or a random-subtracted matrix -- is shown to
six significant digits, so a cell holding minus one third reads -0.333333,
and a value that is not a number reads &mdash;.</p>
<p>Marking always takes precedence over panning. While you hold a marking
key -- <kbd>B</kbd>, <kbd>R</kbd> or <kbd>P</kbd> -- the left button
places marks and does not pan, so a slightly unsteady hand cannot nudge
the view mid-mark. The right button pans regardless, which is useful for
scrolling along while keeping a marking key held. Left-drag also stands
aside while the plot toolbar's own Pan tool is switched on, since
that tool drives the left button itself.</p>

<h3>Fitting</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>B</kbd></td><td>Hold and click twice per region (two regions needed, four clicks total) to mark the two background regions</td></tr>
<tr><td><kbd>R</kbd></td><td>Hold and click twice (once on each end) to mark the fit region</td></tr>
<tr><td><kbd>P</kbd></td><td>Hold and click once per peak to mark a peak position</td></tr>
<tr><td><kbd>Ctrl+F</kbd></td><td>Fit</td></tr>
<tr><td><kbd>Ctrl+B</kbd></td><td>Preview the background fit from the two background regions alone (no fit region or peaks needed); press again to hide</td></tr>
<tr><td><kbd>Ctrl+2</kbd></td><td>Toggle the Fit Results panel</td></tr>
<tr><td><kbd>Ctrl+3</kbd></td><td>Toggle the Fit Parameters panel</td></tr>
<tr><td><kbd>Ctrl+C</kbd></td><td>Clear in-progress marks and hide the committed fits of all spectra (not delete)</td></tr>
<tr><td><kbd>Ctrl+Shift+C</kbd></td><td>Permanently delete the active spectrum's committed fits (in-progress marks untouched)</td></tr>
<tr><td><kbd>Ctrl+E</kbd></td><td>Export the active spectrum's fits</td></tr>
<tr><td><kbd>Ctrl+I</kbd></td><td>Integrate</td></tr>
</table>

<h3>Matrix panel</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>C</kbd></td><td>Hold and click twice per region to mark a cut (signal) region -- any number of regions allowed</td></tr>
<tr><td><kbd>G</kbd></td><td>Hold and click twice per region to mark a background region for the cut -- any number of regions allowed</td></tr>
<tr><td><kbd>Ctrl+Alt+C</kbd></td><td>Activate Cut (same as clicking the button; needs a cut region marked first)</td></tr>
<tr><td><kbd>B</kbd></td><td>Hold and click twice per region (two regions needed, four clicks total) to mark the two background regions for fitting the working projection</td></tr>
<tr><td><kbd>R</kbd></td><td>Hold and click twice (once on each end) to mark the fit region for the working projection</td></tr>
<tr><td><kbd>P</kbd></td><td>Hold and click once per peak to mark a peak position on the working projection</td></tr>
<tr><td><kbd>Ctrl+F</kbd></td><td>Fit</td></tr>
<tr><td><kbd>Ctrl+I</kbd></td><td>Integrate</td></tr>
<tr><td><kbd>Ctrl+B</kbd></td><td>Preview the background fit from the two background regions alone (no fit region or peaks needed); press again to hide</td></tr>
<tr><td><kbd>Ctrl+C</kbd></td><td>Clear the cut and background marks (exactly as <b>Clear Marks</b> does), clear in-progress fit marks, and hide committed fits (not delete)</td></tr>
<tr><td><kbd>Ctrl+Shift+C</kbd></td><td>Permanently delete the working projection's committed fits (in-progress marks untouched)</td></tr>
<tr><td><kbd>Ctrl+E</kbd></td><td>Export the working projection's fits</td></tr>
<tr><td><kbd>Ctrl+2</kbd></td><td>Toggle the Fit Results panel</td></tr>
<tr><td><kbd>Ctrl+3</kbd></td><td>Toggle the Fit Parameters panel</td></tr>
<tr><td><kbd>Ctrl+L</kbd></td><td>Calibrate... (same calibration as the main window's Operations &gt; Calibration... -- see "15. Matrix analysis" below)</td></tr>
<tr><td><kbd>Ctrl+=</kbd></td><td>Zoom in (X axis)</td></tr>
<tr><td><kbd>Ctrl+-</kbd></td><td>Zoom out (X axis)</td></tr>
<tr><td><kbd>Ctrl+0</kbd></td><td>Show full projection</td></tr>
<tr><td><kbd>Ctrl+G</kbd></td><td>Go To an energy or channel</td></tr>
<tr><td><kbd>Ctrl+Y</kbd></td><td>Toggle log-scale Y axis</td></tr>
</table>

<h3>Help menu</h3>
<table>
<tr><th>Shortcut</th><th>Action</th></tr>
<tr><td><kbd>F1</kbd></td><td>HowTo (this page)</td></tr>
<tr><td>&mdash;</td><td>Knowledge Database (no shortcut) -- how fits actually work, parameter meanings, calibration math</td></tr>
<tr><td>&mdash;</td><td>About (no shortcut) -- version and build date</td></tr>
</table>

<h2>Step-by-step guides</h2>

<h3>1. Loading a spectrum</h3>
<p><b>File &gt; Open...</b> (<kbd>Ctrl+O</kbd>) opens a file picker for the
five supported formats: <b>.txt</b> (one whole count per line, in channel
order from channel 0; see below), <b>.spe</b>, <b>.spk</b>,
<b>.n42</b> (ANSI/IEEE N42.42; only the raw histogram and, if present,
the embedded energy calibration are read -- everything else in the file
is ignored, and an N42 file's calibration is applied automatically only
when no calibration is already active), and <b>.lzs</b> (labZY /
nanoMCA; the histogram plus the instrument's own two-point energy
calibration, which is read only when the file marks it enabled and is
applied on the same terms as an N42 file's -- acquisition times,
hardware registers and firmware details are ignored). Recently opened files also
appear under <b>File &gt; Recent Files</b> for one-click reopening.
Every spectrum you open stays loaded until you close it -- opening a
new one adds it alongside the others rather than replacing what's
already there.</p>
<p>In a <b>.txt</b> file, blank lines and comment lines starting with
"#" are ignored, and a count followed by a comma or semicolon ("12,") is
read as that count. Any other line of text, such as a column title, is
skipped, and the status bar says how many were. A decimal number (2.5)
or several numbers on one line (a channel-counts table, for example)
stops the loading with a message that gives the line number: save the
counts alone, as whole numbers, and open that file. The spectrum is
filled up with zeros to 4096 channels, or to 8192, 16384 and so on when
the file holds more.</p>
<p><b>ROOT files</b> (<b>.root</b>) are opened via <b>File &gt; Open
ROOT File...</b> (<b>File &gt; Open...</b> passes them on there too),
because one ROOT file is not one spectrum -- it is a directory tree that
can hold dozens of named objects. A CoMPASS list-mode file, which holds
events rather than histograms, offers to start
"16. Sorting list-mode γγ data" instead. Picking the file opens a
second dialog listing every 1D and 2D histogram in it; select one or more 1D histograms to load them as
spectra, or a single 2D histogram to open it as a matrix. The two
cannot be mixed in one go, since a matrix opens its own window while
spectra join the list. Each histogram is shown against its own axis,
as ROOT and HDTV show it: a CoMPASS matrix stored as 1023 bins over
ADC 0-16383 reads 0-16383, not 0-1022, and so does every cut you make
from it. The axis is not treated as an energy calibration -- you
calibrate as usual. See "Bins and channels" on the Knowledge Database
page for how this works, and for which histograms are refused and
why.</p>
<p><b>File &gt; Reload Spectrum</b> (<kbd>F5</kbd>) re-reads the active
spectrum's file from disk while keeping its calibration, fits and
marks -- useful for watching a measurement that is still counting. It
brings back the file's own binning too, so it undoes a Rebin. If the
length or the binning changes, the fits and marks are cleared and the
status bar says so: they are anchored to bin numbers, which may then no
longer point at the same thing. They are also cleared if the spectrum was
aligned, multiplied or normalized, because the file has the unchanged counts.
A spectrum made in
the program rather than read from a file -- a sum or difference, a matrix
cut, an efficiency-corrected copy, or singles from Sort List-Mode γγ Data
-- has no file behind it, even though its name looks like a file name; for
one of those, F5 says so in a <b>Reload Spectrum</b> message and changes
nothing.</p>

<h3>2. Working with multiple spectra</h3>
<p>Loaded spectra appear in the Spectra panel, one row each. Exactly one
spectrum is <b>active</b> at a time (selected via its radio button) --
every operation (Calibration, Multiply, Rebin, fitting, and so on) acts
on whichever spectrum is currently active. Untick the box at the start
of a row to hide that spectrum: hidden spectra are not drawn, are left
out of the readout under the mouse, and are ignored by Normalize and
Align. To remove a spectrum from the
program (the file on disk is never touched): right-click its row and
choose <b>Remove</b>, or make it active and press <kbd>Ctrl+W</kbd>
(<b>File &gt; Close Spectrum</b>), which always acts on the active
spectrum without needing to right-click a specific row.</p>

<h3>3. Saving a spectrum</h3>
<p><b>File &gt; Save Spectrum...</b> (<kbd>Ctrl+S</kbd>) saves the active
spectrum, prompting you to choose one of three formats (.txt/.spe/.spk);
<b>.n42</b> and <b>.lzs</b> are read-only and aren't offered here. A
spectrum with fractional counts (a scaled, added or subtracted spectrum,
or a matrix cut) is saved to .txt and .spk rounded to the nearest whole
count, because those formats hold whole counts only; .spe keeps the values
as they are, and they are rounded when the file is loaded again. No format
holds uncertainties: a cut, a sum or difference, or a scaled, normalized,
aligned or efficiency-corrected spectrum carries propagated ones, and reopened from a file it gets
errors from its counts instead. Fit it before you save it; the program says so
when you save such a spectrum.</p>
<p>All three formats hold one count per bin and <b>no channel scale</b>. A
spectrum whose bins are not one channel wide -- rebinned, cut from a ROOT or
rebinned matrix, or read from a coarsely binned ROOT histogram -- therefore
reopens at one channel per bin, and an energy calibration that was right for
it does not fit the reopened file. Saving such a spectrum says so, and gives
the bin width and the channel of bin 0. To keep the scale, save the
spectrum before rebinning it, and rebin after opening it.</p>

<h3>4. Calibrating the energy axis</h3>
<p><b>Operations &gt; Calibration...</b> (<kbd>Ctrl+L</kbd>) opens a
dialog to enter or load a linear (<i>E = a + b&middot;channel</i>) or
quadratic (<i>E = a + b&middot;channel + c&middot;channel<sup>2</sup></i>)
calibration. The toolbar's <b>Load Calibration...</b> button opens the
same dialog. Once set, <kbd>Ctrl+T</kbd> (or the toolbar's <b>Calibration
Active</b> button) toggles
whether it's actually applied, as does the dialog's <b>Active</b> box. That
box is unticked the first time: tick it, or the axis stays in channels after
OK. With it active, the plot's X axis and
every fit parameter that has units (position, FWHM) switch from raw
channels to keV. Calibration is shared across every loaded spectrum.</p>

<p>The dialog's <b>Save to file...</b> writes the coefficients in the
fields to a plain text file, one number per line and nothing else: two
lines (<i>a</i>, <i>b</i>) for a linear calibration, three (<i>a</i>,
<i>b</i>, <i>c</i>) for a quadratic one, each at full precision so that
loading the file gives back exactly the same numbers. The fields are
checked as <b>OK</b> checks them; if they do not make a calibration the
same warning appears and nothing is written. The file name offered is the
spectrum's (or the matrix's) own, with <b>_calibration.txt</b> added, in
its folder. Use it to keep a calibration and apply it to another spectrum
later without calibrating again.</p>

<p><b>Load from file...</b> takes either of two files. A plain
coefficients file holds one number per line, and the count says the kind:
two numbers are a linear calibration, three a quadratic one, and loading
sets <b>Linear</b> or <b>Quadratic</b> to match, whatever was selected
before. Any other count is refused with a message naming the file. An
efficiency you saved earlier (its <b>_bins</b> or <b>_peaks</b> file)
works too: it records the exact energy calibration the efficiency was made
under, kind included, so loading it also sets linear or quadratic as well
as the numbers.</p>

<p>Two nearby entries sound alike and differ in the one way that matters,
what happens to the coefficients. <b>Toggle Calibration Active</b>
(Ctrl+T) only changes how the axis is shown: the calibration is kept
and can be switched straight back on, so it is its own undo and asks
nothing. <b>Clear Calibration</b> discards the coefficients outright --
the axis returns to channels and there is nothing left to switch on, so
calibrating again means starting from scratch. That one asks first, and
both entries are greyed out until a calibration exists.</p>

<p>Clearing the calibration deliberately leaves a fitted efficiency alone.
The curve is still valid; it simply cannot be applied until some
calibration is active again, because applying it is what gives each bin an
energy.</p>

<h3>5. Multiply, Rebin, Normalize, and Align</h3>
<p><b>Multiply by Factor...</b> (<kbd>Ctrl+M</kbd>) scales the active
spectrum's counts by a factor you enter. <b>Rebin by Factor...</b>
(<kbd>Ctrl+R</kbd>) combines that many adjacent channels into one,
reducing the active spectrum's number of bins. The rebinned spectrum
keeps its place on the channel scale (each new bin sits at the centre of
the channels it sums, as in a matrix cut), so the calibration, shared by
every loaded spectrum, is left as it is and still reads right for all of
them. A saved file holds no channel scale, so a rebinned spectrum loses
its place when it is saved and opened again (see "3. Saving a spectrum").
The spectrum's fits and marks are cleared. <b>Normalize
Spectra</b> (<kbd>Ctrl+N</kbd>) needs a reference point marked first --
hold <kbd>R</kbd> and click once for a single channel, or twice for a
region -- then scales every <i>visible</i> spectrum (at least two must
be visible) so they all read the same value there, useful for visually
comparing spectra taken with different live times. The value is that of the
spectrum which reads highest there; one that reads zero or less is skipped and
named in the status bar. Multiply and Normalize clear the marks and the fits of
each spectrum they change, as Rebin does (the spectrum which reads highest is
not changed by Normalize and keeps its fits): save them first
(<b>File &gt; Save Fits...</b>) if you need them. Multiply keeps the
scaled counts exactly, fractions included.</p>

<p><b>Align Spectra to Peak</b> (<kbd>Ctrl+J</kbd>) corrects a drift
between runs of one detector: it re-bins every other <i>visible</i>
spectrum (at least two must be visible) so that the lines you mark in the
<i>active</i> spectrum fall at the same channels in all of them. The
active spectrum is the reference and never changes; hidden spectra are
not touched. Aligned on <b>one line</b>, it corrects a gain drift: each
spectrum is stretched about channel 0, and only that line is placed
exactly. Aligned on <b>two or more regions</b>, it corrects a gain and an
offset together: with two or three regions by the straight line
x' = a + b&middot;x, with four or more by the quadratic
x' = a + b&middot;x + c&middot;x&sup2;, which also takes up a gain that is
not linear. Every region's line is then brought to its channel in the
active spectrum, to within the scatter of the fit (see "Aligning on two
or more regions" below).</p>
<p>For one line, mark it first, in one of two ways:</p>
<ul>
<li><b>A single channel</b> -- hold <kbd>R</kbd> and click once. The line
is fitted in the active spectrum, and the others are searched within
&plusmn;3 FWHM of its centroid. A drift of more than a few FWHM needs a
region instead.</li>
<li><b>A region around the line</b> -- hold <kbd>R</kbd> and click twice.
The region is the search window in every spectrum, and the line is fitted
over the region itself. Use this when the automatic fit of a single
channel fails, or takes the wrong line.</li>
</ul>
<p>For a region, the background comes from the two regions marked with
<kbd>B</kbd>, when both are set. Otherwise it is read just outside each
edge, over 15% of the region's width (at least 3 bins). A region with
fewer than 2 bins left beside it, at the end of the spectrum, is refused.
All marks are carried to the same detector channels in every spectrum.
The result can depend on how wide you mark the region, so leave other
lines out of it and out of the strips beside it.</p>
<p>When several peaks are found, the active spectrum takes the one nearest
the click, or nearest the centre of a marked region; the others take the
one nearest the active spectrum's fitted line. If no peak is found in a
marked region, its highest bin is used instead, unless that is the region's
first or last bin: it is then only the flank of a neighbouring line. No
line is taken there: nothing is aligned if that happens in the active
spectrum, and another spectrum is skipped. The active spectrum is searched over the region
exactly as marked. The others are searched over at least &plusmn;2 of their
own bins around the expected position, so a coarsely binned one is not given
a window narrower than its bins.</p>
<p>With one line, each spectrum is then stretched about channel 0 by the factor g =
(line channel in the active spectrum) / (line channel in that spectrum).
The total is kept, apart from counts pushed past the last channel; the
result holds non-integer counts, and the variance is propagated. Fits
already made on an aligned spectrum are cleared, since they described the
old positions. The status bar reports the channel aligned to (with the
energy when a calibration is active) and the factor for each spectrum,
with its error from the two fitted centroids in parentheses (x1.0123(4)
means 1.0123 &plusmn; 0.0004).</p>
<p>A line whose fit does not describe the peak it was found as -- a
centroid more than 0.5 of the found FWHM away, or a width more than 2x
the found FWHM (or under 0.5x, for found peaks wider than 10 channels)
-- is refused: in the active spectrum nothing is aligned, in another
spectrum that spectrum is skipped. A spectrum is also skipped when its
fitted line is not 0.67-1.5x the width the active line implies there
(the active FWHM / g), or when g is outside 0.8-1.25: either usually
means a different line was taken. A spectrum binned much more coarsely
than the active one can be skipped for its width too, because its bins
widen the line. A spectrum with no usable line in the window
(for example no peak, no background beside it, or a failed fit) is
skipped and named in the status bar with the reason.</p>
<p>Counts the stretch pushes past the last channel (or, with two or more
regions, past either end) are reported only when they exceed 0.5% of that spectrum's counts (summed as
absolute values, so a subtracted spectrum that nets to about zero is
judged by what it holds). When more than one peak was found in a search
window the status bar says so, so you can check which was taken or mark a
region; with one line it also points out a spectrum whose line was found
more than 2 FWHM (of the active line) from where it was expected, which is
still aligned.</p>
<p>With one line, only that line is placed exactly. If the detector's
channel scale has an offset (zero energy does not fall at channel 0), lines
far from the marked one stay slightly off, so align on a line near the
energies you care about, or on two or more regions, which correct the
offset too. Within that limit the active spectrum's calibration applies
to the aligned spectra. They keep their own binning, and only those
binned like the active spectrum can be combined with <b>Add
Spectra...</b>, which refuses spectra binned differently. "Aligning
spectra" on the Knowledge Database page explains the stretch, the
straight line and the quadratic, and what they do to peak widths and to
the reduced chi-squared.</p>
<p><b>Undo Alignment</b> (<kbd>Ctrl+Shift+J</kbd>) puts back the counts,
variance and fits of the last alignment only, on one line or on several
regions (one level; a new alignment
replaces it). It does not restore a spectrum that was changed since --
multiplied, normalized or reloaded, for example -- and a spectrum you
closed drops out of Undo; the status bar names the ones not restored. <b>Reload
Spectrum</b> also gives back the file's original counts.</p>

<h4>Aligning on two or more regions</h4>
<p>One line fixes only the gain. When runs differ by an offset as well -- a
shifted zero or a different threshold, so that a stretch matching one end
of the spectrum leaves the other end off -- align on a line near each end.
Each line gets its own region, stored with <b>Operations &gt; Add
Alignment Region</b> (<kbd>Ctrl+K</kbd>). Align then re-bins every other
visible spectrum by the map that takes the lines found in it (at detector
channels x) to where they are in the active spectrum (x'): with two or
three regions the straight line x' = a + b&middot;x, with four or more
the quadratic x' = a + b&middot;x + c&middot;x&sup2;.</p>
<ol>
<li>Show the runs to be aligned and hide the others. Make the reference run
the active spectrum: the spectrum active when you press <kbd>Ctrl+J</kbd>
is the one the others are aligned to.</li>
<li>Hold <kbd>R</kbd> and click twice, once on each side of the first
line. To take its background from regions of your own, mark the two
<kbd>B</kbd> regions now as well.</li>
<li>Press <kbd>Ctrl+K</kbd>. The region is stored, with its two B regions
when both are marked, and drawn as a shaded orange band numbered 1; the R
and B marks are cleared so the next region can be marked. The status bar
reads, for example, "Alignment region 1 added (channels 260.0-340.0).
Mark another, or Ctrl+J to align."</li>
<li>Repeat steps 2 and 3 for every further line. Two regions fix a and b;
a third gives the straight line a &chi;&sup2;/&nu;; a fourth switches to
the quadratic. Spread them across the range you care about, with the
outermost regions near its two ends: the quadratic is fixed by the lines
only between the outermost regions.</li>
<li>Press <kbd>Ctrl+J</kbd>. The last region need not be stored first: an
R region still marked when you press <kbd>Ctrl+J</kbd> is used as one
more region, with its B regions when both are marked.</li>
</ol>
<p>The regions are kept in detector channels, so each one covers the same
channels in every spectrum, whatever its binning. They stay when you switch
the active spectrum, close or reload a spectrum, clear the marks, or turn
the calibration off and on. A region that overlaps one already stored is
not added. <b>Operations &gt; Clear Alignment Regions</b>
(<kbd>Ctrl+Shift+K</kbd>) forgets them all. They are also cleared after an
alignment that aligned at least one spectrum; when Align refuses, or skips
every spectrum, they are kept, and so are the R and B marks still set, so
you can change them and try again. (With one region only, the marks are
cleared after a skipped alignment, as before.) With only one region -- one stored and none marked, or one marked
and none stored -- Align stretches about channel 0 as described above. A
single-channel R mark (one click, not a region) is not used while regions
are stored.</p>
<p>In every spectrum each region is the search and fit region of its line,
as for a single marked region above: the background comes from the region's
own B regions when both were marked, otherwise from the strips just
outside it. For each other spectrum a and b (and c, with four or more
regions) are fitted by weighted least squares to the pairs of line
positions, so a well-measured line counts for more than a poorly measured
one. The status bar names the channels aligned to (and the energies when a
calibration is active) and gives each spectrum's map with its errors, for
example "Aligned 1 spectrum at 2 regions (channels 299.96, 699.98):
run3.txt x' = -31.08(19) + 1.03118(37)&middot;x". With three or more
regions it adds the reduced chi-squared of the map, "&chi;&sup2;/&nu;
0.84", and the errors are enlarged when &chi;&sup2;/&nu; is above 1; it
reads "n/a" when a line's position has no usable error and the map is
fitted unweighted. With three regions a large &chi;&sup2;/&nu; means a
wrong line was taken or the gain is not linear; with four or more, a wrong
line or a non-linearity that a quadratic does not describe. The status bar
also names any line that lies more than 2 FWHM (of the active line) from
where the fitted map puts it: "region 2 is 6.3 channels off the straight
line through all regions, check it" with two or three regions, "region 2
is 6.3 channels off the quadratic through all regions, check it" with four
or more. That spectrum is still aligned. With two regions this cannot
happen: two points always lie on a straight line.</p>
<p><b>Four or more regions: the quadratic.</b> From four regions on, the
map is x' = a + b&middot;x + c&middot;x&sup2;, in detector channels. Four
is the minimum because three points always lie on a parabola, which would
leave no &chi;&sup2;/&nu; to judge it by; with four, &nu; = 1. For lines at
channels 250, 700, 1300 and 1900 of the other spectrum the status bar
reads, for example, "run3.txt x' = -19.96(13) + 1.02991(33)&middot;x &minus;
0.00000396(16)&middot;x&sup2;, &chi;&sup2;/&nu; 0.98". Here b is the slope
at channel 0, outside the lines; the gain at channel x is the local slope
b + 2c&middot;x. The quadratic is fixed by the lines only between the
outermost regions. Below the lowest and above the highest it is an
extrapolation: the c&middot;x&sup2; term and its error grow with the
square of the channel, so the map can bend away from the true one there.
Place the outermost regions near the two ends of the range you analyse.
If the slope b + 2c&middot;x is zero or negative anywhere from the lower
edge of the spectrum's first channel to the upper edge of its last (the
slope is linear in x, so both ends are checked), the map turns back
inside the spectrum, and two channels would be sent to the same place.
That spectrum is skipped and named with the reason, for example
"Skipped: run4.txt (the map -20 + 1.03*x + -0.00015*x^2 turns back (is not
strictly increasing) within channels -0.5..4095.5)". This test is made
before the width and gain tests below. A real non-linearity is far too small to turn the map
back, so usually one region took a wrong line, or the regions cover only a
small part of the spectrum. The other spectra are aligned.</p>
<p>A spectrum is aligned only if <b>every</b> region's line is found in it
and passes the same tests as a single line (with b in place of g: width
0.67-1.5x the active FWHM / b, b within 0.8-1.25). With the quadratic, b
there is replaced by the local slope b + 2c&middot;x at x = the mean of
that spectrum's line positions. A spectrum that fails is
skipped and named with the reason (and the region, when one region's line
failed), for example "Skipped:
run4.txt (region 2: no peak in the search window)". Align refuses
outright, and aligns nothing, when two regions overlap ("Align: regions 1
and 2 overlap."), when a region's line cannot be fitted in the active
spectrum ("Align: region 2 could not be fitted in the active spectrum
(...)"), or when two regions' lines in the active spectrum lie closer than
5 times the larger FWHM ("Align: regions 1 and 2 are too close to fix a
gain and an offset."): two nearly coincident points do not determine a
gain and an offset. Counts, variance, cleared fits and the report of lost
counts are as for one line. <b>Undo Alignment</b> reverses the straight
line or the quadratic as it does a stretch, by putting back each aligned
spectrum's saved counts, variance and fits; it does not bring back the
stored regions.</p>

<h3>6. Add and Subtract Spectra</h3>
<p><b>Add Spectra...</b> (<kbd>Ctrl+A</kbd>) and <b>Subtract
Spectra...</b> (<kbd>Ctrl+Shift+A</kbd>) each open a dialog to pick two
loaded spectra, Spectrum A and Spectrum B, plus a factor (defaulting to
1). The result is a new spectrum -- Spectrum A, plus or minus Spectrum B
scaled by the factor -- added alongside the originals, which are left
untouched. Both spectra must have the same number of channels; picking a
mismatched pair shows an error naming both channel counts instead of
proceeding. They must also be on the same channel scale: a spectrum rebinned
by 4 is not combined with one read from a file, even when both have 4096
bins, because the file does not say how wide its bins are. The message gives
the scale of each. There are two ways to go on: rebin full-resolution runs
by the same factor and combine those; or, if you know that both spectra
cover the same range, save the rebinned one, open that file and combine it
instead, since it then opens at one channel per bin like the other.
Subtracting can produce negative channel counts in the
result -- this is expected, not an error. The result is not rounded:
rounding would turn most small scaled values into zero, so a background
scaled by 0.4 and subtracted at one count per channel would leave about 29%
of it in the spectrum. Each channel's
uncertainty is propagated as Var(A) + factor&sup2;&middot;Var(B).</p>

<h3>7. Performing a fit</h3>
<p>This is the core workflow, and it's entirely mouse-plus-keyboard on
the plot itself:</p>
<ol>
<li>Hold <kbd>B</kbd> and click twice on one side of the peak(s), then
twice on the other side -- four clicks total, marking the two
background regions used to compute a linear background under the
peak. A third completed pair evicts the oldest region, so only the
two most recent stick.</li>
<li>Hold <kbd>R</kbd> and click twice (once on each end) to mark the
fit region (the span that gets fit).</li>
<li>Hold <kbd>P</kbd> and click once per peak, at each peak's
approximate position -- mark more than one for a multiplet (peaks that
share one FWHM by default; see the Knowledge Database page for the
"Independent widths" option).</li>
<li>Press <kbd>Ctrl+F</kbd> to fit. Results appear in the Fit Results
panel; per-parameter values (with uncertainties) appear in the Fit
Parameters panel.</li>
</ol>
<p>Every row's Value cell in the Fit Parameters panel stays editable
after a fit -- edit one and press <kbd>Ctrl+F</kbd> again to re-fit
from the new number. Check a row's "Fix" box to hold that parameter
at its current Value for the next fit instead of letting the
optimizer adjust it. Leave a row unchecked and its Value is used only
as that parameter's starting guess -- the fit can still move it.</p>
<p>Double-click a row in Fit Results to bring that fit back for another try:
its regions, peak marks, checkboxes and parameter values (with their Fix
boxes) are restored, and <kbd>Ctrl+F</kbd> refits. For an integration only the
regions come back.</p>
<p>The panel also carries five checkboxes. <b>Independent widths</b>
fits each peak its own width instead of one shared FWHM. <b>Left tail</b>
adds a low-channel tail to the peak shape. <b>Step</b> adds the smoothed
shelf that sits under every real peak, left mainly by gamma rays that lost a
little energy by scattering before they entered the crystal; it is
fitted as background, so it is not counted in the peak&rsquo;s volume.
<b>Fit background</b> fits the background line together with the peaks
rather than subtracting it first -- peak uncertainties grow when it is
on, because they then include how well the background itself is known,
and two extra rows (Background level and Background slope) appear in the
panel. <b>Model weights</b> (off by default) changes how the
channels are weighted. By default each channel's error is the square root
of its own counts, as in TV; on a weak peak that pulls the fitted area
low by a few percent, because channels that fluctuated down get more
weight than those that fluctuated up. With Model weights ticked the fit is
repeated with each channel's error taken from the fitted curve instead,
until the result stops changing, which removes that bias. A spectrum whose
propagated variance differs from its counts (a background-subtracted cut,
a cut of a random-subtracted sort, an Add/Subtract or Multiply result)
keeps that variance either way. The text report and the saved fit records
say which weighting each fit used, and Fit Results notes it when Model
weights was on.
See the Knowledge Database page for when each is worth using.</p>
<p><b>The three go together.</b> Ticking <b>Left tail</b>, <b>Step</b>
and <b>Fit background</b> at once is the full peak shape, and on a
strong peak it is the only combination that brings the reduced
chi-squared near 1. Ticked singly they can each make matters worse: a
step cannot be told apart from a background line unless the two are
fitted together, and a tail with no step to help it will swallow the
shelf and inflate the volume. They are off by default because turning
them on changes every reported volume, which is your decision to make
rather than the program&rsquo;s.</p>
<p>Once both background regions are marked, <kbd>Ctrl+B</kbd> previews
just the background line -- no fit region or peaks needed -- useful
for sanity-checking the background before marking the rest. With a fit
region marked but no peaks, so that <kbd>Ctrl+I</kbd> is what would run,
it shows the straight line Integration fits through both regions; otherwise
the line a fit starts from. It's a
preview only: nothing is added to Fit Results, logged, or exported.
Press <kbd>Ctrl+B</kbd> again to hide it.</p>
<p>See the Knowledge Database page for exactly what's being computed
here, and what each fit parameter means.</p>
<p><kbd>Ctrl+C</kbd> clears the in-progress B/R/P marks and the Go To
mark, and hides the committed fits of every loaded spectrum (grayed out in Fit
Results, removed from the plot, but not deleted).
<kbd>Ctrl+Shift+C</kbd> permanently deletes the active spectrum's
committed fits, leaving any in-progress marks alone; it is <b>Clear All
Fits</b> in the Fit Results panel's right-click menu. To delete one fit
only, right-click its row there and choose <b>Remove Fit</b>.
<kbd>Ctrl+E</kbd> exports the active spectrum's committed fits.</p>

<h3>8. Integration</h3>
<p><kbd>Ctrl+I</kbd> computes gross/background/net counts across the
marked regions directly (background centroid, FWHM, skewness, and area,
all with uncertainties) <i>without</i> fitting a peak shape -- faster,
and useful when a peak is too irregular to fit well, or when you only
need a total count rather than individual peak parameters.
Background regions are optional: marking only a fit region and
pressing <kbd>Ctrl+I</kbd> reports the raw area and centroid (plus
FWHM and skewness) with no background subtraction; mark two
background regions first to have the background subtracted.</p>

<h3>9. Saving and exporting fit results</h3>
<p>Every fit or integration you commit (<kbd>Ctrl+F</kbd> /
<kbd>Ctrl+I</kbd>) is automatically logged to a file next to the
spectrum: the spectrum's own filename with <code>_fits.jsonl</code>
appended (e.g. <code>eu.spe</code> logs to <code>eu_fits.jsonl</code>).
A spectrum from a ROOT file, or a cut of a ROOT matrix, logs next to the
<code>.root</code> file, with the histogram's name added: a cut of
<code>run.root</code>'s <code>ENERGY_ENERGY/EvsE</code> matrix logs to
<code>run_ENERGY_ENERGY_EvsE_x_cut_2359_2429_fits.jsonl</code>.
Positions and widths in the log are in detector channels, as on screen.
Each line is one self-contained JSON record covering every parameter
and its uncertainty, plus keV equivalents when calibration is active.
This happens automatically every time -- there's nothing to trigger and
nothing to configure.</p>
<p>To save a human-readable report instead, press <kbd>Ctrl+E</kbd>
(<b>Export All Fits...</b>): a save dialog opens, defaulting to the
spectrum's filename with <code>_fits_report.txt</code> appended
(<code>_fit1_report.txt</code> when it has a single fit), and
writes every committed fit and integration on the active spectrum as
one plain-text report. To export just one instead, right-click its row
in the Fit Results panel and choose <b>Export This Fit...</b> (defaults
to the filename with <code>_fit</code> and its number appended, e.g.
<code>_fit2_report.txt</code>). Either way, the report lists every
parameter with its uncertainty in plain text -- see the Knowledge
Database page for what each one means.</p>

<p>Two other formats are available from the same dialog, chosen by the
extension you type (the filter only decides when the name has none):
<code>.csv</code> writes one row per fitted peak for a spreadsheet, and
<code>.tex</code> writes a LaTeX <code>tabular</code>, one row per peak,
ready to paste into a paper. When a calibration is active, positions and
widths are exported in keV and the column headers say so; areas are
never converted, since they are counts. An uncertainty the fit could not
determine is left as an empty cell in CSV rather than the text "n/a", so
the column stays numeric.</p>

<h3>10. Saving and reloading fits</h3>
<p><b>File &gt; Save Fits...</b> writes every fit on the active spectrum
to a <code>.json</code> file, and <b>Load Fits...</b> brings them back,
so an analysis survives closing the program. Integration results are not
saved -- they report a region's totals rather than fitted peaks, and the
status bar says how many were left out.</p>
<p>Loading asks how you want them back. <b>Yes</b> restores the saved
numbers exactly as they were reported when the file was written.
<b>No</b> re-runs each fit from its saved marks using the current
version of the program -- use this to bring an older analysis up to
date, since v4.0.0 changed how peak areas and their uncertainties are
computed. <b>Cancel</b> loads nothing. Fits saved on a spectrum binned
differently from the active one can only be re-run, because their saved
numbers are per bin of the other binning: you are asked <b>OK</b> or
<b>Cancel</b> instead, and their marks are placed on the same detector
channels. Fits saved against a different spectrum can be loaded too, and
you are told when that is what is happening.</p>

<h3>11. Calibrating from fitted peaks</h3>
<p><b>Operations &gt; Calibrate from Fitted Peaks...</b> lists every peak
you have already fitted. Type the known energy beside the ones you can
identify, leave the rest blank, and press OK: the calibration is fitted
by least squares through those points. Because the channel positions
come from fitted centroids rather than from where you clicked, this is
more accurate than entering coefficients by hand.</p>
<p>The status bar reports the <b>worst residual</b> afterwards. That is
the number to look at: a mistyped energy, or a peak matched to the wrong
line, shifts the whole calibration while leaving the coefficients
looking perfectly reasonable. A residual much larger than your peaks'
own position uncertainties means one of the assignments is wrong. Two
assignments determine a line and three a quadratic; assign more than the
minimum whenever you can.</p>
<p><b>Using a source file.</b> Instead of typing every energy from a
table, press <b>Load source...</b> and pick a <code>.sou</code> file: a
plain-text list of one nuclide's lines, one per row, as four numbers --
energy in keV, its error, relative intensity, its error -- with no
header. Twelve of these ship with SpectraTools -- Am-241, Am-243, Ba-133,
Co-56, Eu-152, Na-22, Na-24, Ra-226, Se-75, Ta-182 and Y-88, and a second
Eu-152 list, <code>152Eu_LaBr.sou</code>, for LaBr<sub>3</sub> and other
scintillators -- and the dialog opens on them until you load one of your own.
<code>eu152.sou</code> lists every line a germanium detector resolves;
<code>152Eu_LaBr.sou</code> adds the samarium K X-rays (one line at 41.0 keV,
the strongest peak a scintillator shows), merges lines closer than about
one and a half peak widths into the single peak the detector shows (the
1085.8, 1089.7 and 1112.1 keV lines become one at 1100.1 keV), and leaves out
lines weaker than 5% of the 121.8 keV line. On a scintillator spectrum the
germanium list's many weak lines fall inside the wide peaks by chance and
can make a wrong calibration look as good as the right one.
Type the energies of <b>two</b> peaks you recognise, then press
<b>Suggest remaining</b>. A straight line through those two anchors
predicts where every other peak falls, and each blank row is filled with
the source line nearest that prediction -- but only when that line is
clearly nearest, closer than half the distance to the runner-up. Rows
where two lines compete stay blank rather than guessed, as do rows whose
nearest line is already taken by an anchor. Suggested cells are tinted
and carry a tooltip; they are ordinary cells you can edit or clear, and
OK fits through exactly what the table shows. Pressing Suggest again
clears the untouched suggestions and recomputes from your own values, and
so does loading a different source file -- guesses made from one nuclide
are never carried into another.</p>
<p><b>Each peak has a tick, and unticking it leaves that point out of
the fit.</b> The energy you typed is kept -- the tick only decides
whether the calibration is fitted through that point. It is what the
residual strip is for: when one point sits far off the line, untick it
and watch the fit and the residuals redraw without it. The excluded
point is still drawn, as a hollow marker, and its residual against the
new fit is still shown, so you can see what you rejected and change your
mind. The residual strip is scaled to the points the fit was made
through, so a point excluded for sitting far off the line does not
squash the rest onto the zero line; it stays on the curve above, and
may fall outside the strip's view. <b>Suggest remaining</b> ignores
unticked points too, since suggesting is itself an energy fit and a
suspect anchor would place every other line wrongly. <b>Finish and save
for CalEnEff...</b> here writes the excluded point anyway, because a
doubt about where a line sits in energy says nothing about its area.
The refit an automatic calibration runs is different and leaves it out;
see &quot;12. Automatic calibration&quot;.</p>
<p><b>Your assignments are remembered.</b> Everything you type stays with
that spectrum for the session, so refitting and reopening the dialog
brings it back rather than making you retype it -- and so does the
tick, so a point you judged an outlier does not quietly rejoin the fit
after a refit. A peak whose centroid moved further than
its own width comes back blank, because past that distance it is a
different peak.
<b>Clear</b> forgets every assignment and the loaded source, and puts
every tick back. It deliberately leaves the active calibration
alone: discarding your identifications and un-calibrating the spectrum
are separate actions.</p>
<p><b>The fit opens in its own window</b> showing the assigned points
with their uncertainties, the calibration curve across the whole
spectrum, a residual strip, the coefficients with their errors, and the
reduced chi-squared. It appears with the first energy you assign (until there
are enough for a fit it shows the points and says what is missing) and <b>redraws after every change</b> -- a typed
energy, a loaded source, a suggestion accepted -- so a misidentified
line shows in the residuals while you can still correct it, rather than
only after the calibration has been applied. Unticking a point redraws
it too. It stays open until you close the dialog. <b>Finish and save for CalEnEff...</b> writes a
seven-column file for the efficiency-calibration program: channel and
its error, net area and its error, energy, and relative intensity with
its error. The area's error is the fit's own, widened where the fit
describes its peak poorly -- see "The CalEnEff export" in the Knowledge
Database. A peak that also holds another line of the loaded source -- one
within the peak's own fitted width, nearer to it than to any other peak,
and assigned to none -- is written with only its own line's share of the
area, split by intensity, exactly as after an automatic calibration.</p>
<p><b>Click a point to find out which one it is.</b> Clicking a point on
the curve or on the residual strip rings it on both, names it under the
plot -- channel, energy, and its residual against the current fit --
and selects its row in the table. That is what makes the residual strip
usable: the point furthest from zero is the one worth looking at, and
nothing on the strip says which line it is. Clicking away from every
point clears the ring and the selection. An excluded point can be
picked like any other, and says that it is excluded.</p>

<h3>12. Automatic calibration</h3>
<p><b>Operations &gt; Automatic Calibration...</b> (<kbd>Ctrl+Shift+L</kbd>)
calibrates a spectrum of a known source with no fits and no calibration
to start from. It finds the peaks, fits them, works out which line of
the source each one is, and opens the result in the same Calibrate from
Fitted Peaks dialog as "11. Calibrating from fitted peaks" for you to
check.</p>
<ol>
<li>Load the calibration spectrum and make it the active one.</li>
<li>Open the dialog and press <b>Load source...</b> to pick the
<code>.sou</code> file of the nuclide the spectrum was taken with. A
source already loaded for this spectrum in the Calibrate from Fitted
Peaks dialog is offered without asking.</li>
<li>Set the <b>sensitivity</b>: how many standard deviations a peak must
stand above the continuum around it. The count of peaks found updates
as you change it -- lower it if a line you can see is missing, raise it
if noise is being counted. The default of 5 finds the lines a person
would point at.</li>
<li>Press <b>Run</b>. Candidates far wider than the spectrum's own peaks
-- Compton edges, backscatter bumps -- are set aside as not being
photopeaks. Every other peak is fitted <b>on its own, with its own
markers</b>: a fit window around it alone, stopping halfway to any
neighbour, and two background windows searched for on flat stretches
where no peak was found. A fit that ends up somewhere other than the
peak it started from -- displaced by more than a peak width, far wider
than the spectrum's peaks, or with a negative area -- is dropped rather
than committed, and so is the weaker of two fits that landed on the same
peak. The rest are added to Fit Results. <b>Fits already on the spectrum
are kept</b>: the new ones are appended after them, and the status bar
says how many were there before.</li>
<li>The Calibrate from Fitted Peaks dialog then opens with the source
loaded and every identified peak's energy already filled in. A point
whose area does not sit on the efficiency curve the others trace is
<b>already unticked</b> and hollow on the plot -- assigned and visible,
but out of the fit until you say otherwise. Check the residual strip in
the live plot, untick any point that sits off the line, switch between
linear and quadratic and watch the plot follow, and press OK to apply
the calibration exactly as in "11. Calibrating from fitted peaks".</li>
<li>On OK, <b>every line of the source that is visibly present and
still ticked is refitted</b>, one at a time, and those fits replace the
ones from the identification pass -- one clean area per line, which is
the input CalEnEff needs. A point you unticked is left out of this pass
as well: unticking it in an automatic run means its area does not sit on
the efficiency curve, and an area is exactly what the refit measures.
An unticked line still claims its own peak, so a weaker line blended
into it does not inherit the peak's whole area. The calibration plot
then opens on the refitted points, and <b>Finish and save for
CalEnEff...</b> writes them. Lines the calibration places outside the
spectrum and lines with nothing above the noise where they should be
are counted in the status bar rather than fitted: an area fitted where
there is no peak would sit on the efficiency curve as if it were
one.</li>
</ol>
<p><b>Where the refit reads its background.</b> Each line is refitted
<b>together with the neighbouring peaks whose tails reach its background
windows</b>, not alone. The two background windows are 1.5 found widths
wide and lie 2.5 to 4 found widths beyond the outermost peak of that group
on each side (the found width is the one the peak search measured); the
background under the peaks is a <b>floating straight line</b> fitted with
them. An isolated line gets the same windows. A neighbour is included
when it is at least 5 % as prominent as the line, at most 3 neighbours
join, and a neighbour is fitted only so that its counts are not taken for
the line's: it is drawn and logged with the fit, an export marks it as context,
and it never becomes an efficiency point. When no group can be built (a crowded stretch with more than 3
neighbours, a window off the spectrum or on a zeroed channel, or group fits
that fail), the refit reads the background in the <b>valleys</b> beside the
line instead, and as a last resort from the windows the identification
fits use. A fit whose background looks wrong is flagged, not dropped: the
status bar then ends with, for example, <i>2 fits with a suspicious
background (121.8, 344.3 keV)</i>, and those lines are still exported.
(A fit that ran away at the last step, or with no further step that fits,
is dropped and counted in the status bar as before.)
Untick a point you do not trust. On a germanium detector a flag on a
strong line usually means the line shape, which has no tail, not
the background. The Knowledge Database ("How the automatic refit chooses
its background") gives the rules in full.</p>
<p><b>A line's point counts that line, not its neighbours.</b> Two lines
of the source close enough to make a single peak share it: the stronger
line is fitted, the weaker is counted in the status bar as blended, and
the peak's area is split between them in proportion to their
intensities, so the stronger line's point carries only its own share --
also when the weaker one is unticked. Fit Results still shows the whole
peak. The split is the same one Calibrate from Fitted Peaks makes, so
reopening that dialog afterwards shows the same points. A line with no
visible peak of its own that falls inside another
line's fit window is fitted there as one more peak of that fit, after
the line and any neighbours fitted with it, held where the calibration
puts it and as wide as the line, so that its counts are not taken for
the other line's. It is not an efficiency point of its own: the run gives
it no energy, and it shows in Fit Results and the fit exports as an
ordinary peak. Because it sits on its own line, the area sharing does not
count that line as blended into the other's peak. The status bar counts
it as fitted beside a stronger neighbour. A
neighbour the source file does not list -- a line from the room around
the detector, or one missing from the file -- cannot be recognised this
way; see "When B is too high" in the Knowledge Database.</p>
<p>The identification is either confident or refused; it never guesses.
When no confident assignment exists -- the spectrum is not this nuclide,
too few of its lines were found, or two different calibrations explain
it equally well -- the status bar and the dialog say why, and the dialog
opens with the peaks fitted but unassigned. Type the energies of two
peaks you recognise and press <b>Suggest remaining</b>, exactly as you
would with hand-fitted peaks. The status line also reports candidates
set aside as broad features, peaks that were found but could not be
fitted, peaks skipped for want of a clear background on both sides, fits
that strayed off the peak they started from, fits that repeated a peak
another fit had already caught, and fits set aside for an implausible
width or a negative area.</p>
<p><b>Peaks too wide for a full-resolution search.</b> The peak search
only reports peaks 1.2 to 60 channels wide, so a spectrum whose peaks are
too wide for it at full resolution -- a scintillator such as LaBr<sub>3</sub>
-- would show none. The search is therefore run on a compressed copy of
the spectrum, at the compression the gain match would choose (1, 2, 4 or
8: the smallest factor whose peaks hold at least 90% of the best total
area; 1 is the plain full-resolution search). The peaks it finds are
converted back to full-resolution channels and every fit is still made at
full resolution. The status line says "peaks searched at 4x compression"
(or whichever factor) when it is more than 1. The refit on OK searches
the same way.</p>
<p><b>Lines a straight line misses.</b> Once the straight-line pairing
has passed every check, further lines are paired under a quadratic
through the pairs, but only where the choice is unambiguous: the nearest
line lies within half an expected peak width, the next line is more than
twice as far, no other peak is nearer that line, the quadratic is still
rising there, and the peak is no further beyond the paired channels than a
quarter of their span. The status line counts them as "reached by a
quadratic beyond the straight line". Before that, the quadratic
re-checks the straight-line pairs. A pair is dropped when the quadratic
through the other pairs misses it by more than half an expected peak
width; it judges pairs up to one full span of the others beyond them,
where that quadratic is still rising. It drops one pair at a time: of
several contradicted pairs, the one whose removal leaves the rest most
consistent. It never leaves fewer than six pairs, and never drops more
than a quarter of them: if it contradicts more, it is not trusted and
drops none. A dropped peak is paired again only if the quadratic step
reaches it, and never with the line it was dropped from. The status line
says so ("dropped as contradicted by the quadratic"). The added pairs are not exempt from the
efficiency check, so one can still open unticked as suspect. On a
detector that is not linear, lines at the top of the range are refitted
on OK only if the <b>Quadratic</b> box is ticked: on a real LaBr<sub>3</sub>
run a straight line puts 1408 keV about 50 channels off its peak. For
that detector load <code>152Eu_LaBr.sou</code>.</p>
<p>A peak fitted twice -- once by hand before the run, once by the
automatic pass -- appears twice in the table, and the energy goes to the
automatic copy. Running again appends a second set of fits;
<kbd>Ctrl+Shift+C</kbd> deletes every committed fit on the spectrum if
you would rather start clean.</p>

<h3>13. Go To an energy or channel</h3>
<p><kbd>Ctrl+G</kbd>, or <b>View &gt; Go To...</b>, jumps the view to one
place in the spectrum. Type an <b>energy in keV</b> when a calibration is
active, or a <b>channel</b> when one is not -- the dialog asks for whichever
the x-axis is currently showing, and states the range the spectrum covers so
you know what is available before typing.</p>
<p>The view centres on what you entered, zoomed to a window of 100 bins (100
channels for an ordinary spectrum; on a rebinned one, a matrix cut or a coarse
ROOT histogram, 100 times the bin width), and
the Y axis rescales to whatever is now on screen. A dotted purple line marks
the spot. <kbd>Ctrl+=</kbd> and <kbd>Ctrl+-</kbd> widen or narrow the view
from there.</p>
<p>The window is 100 <i>bins</i> rather than a fixed keV span on purpose:
it means the same thing whether or not a calibration is active, and stays
sensible across coarse and fine binning where a fixed energy span would be
far too wide on one and far too narrow on the other. Near either end of the
spectrum the window slides inward rather than being cut in half, so a line at
channel 5 is still shown with context around it.</p>
<p>The mark is stored as a channel, so toggling or replacing the calibration
moves it to the matching energy rather than stranding it at a stale
coordinate. <kbd>Ctrl+C</kbd> (Clear) removes it along with the fit marks.
Go To works the same way in a matrix panel's projection window.</p>

<h3>14. View options</h3>
<p><kbd>Ctrl+Y</kbd> toggles a logarithmic Y axis. <kbd>Ctrl+D</kbd>
toggles dark theme. <kbd>Ctrl+1</kbd>/<kbd>Ctrl+2</kbd>/<kbd>Ctrl+3</kbd>
show or hide the Spectra, Fit Results, and Fit Parameters panels.
<kbd>Ctrl+=</kbd>/<kbd>Ctrl+-</kbd> zoom the X axis in/out around the
current view, and <kbd>Ctrl+0</kbd> resets to the full spectrum.</p>

<h3>15. Matrix analysis</h3>
<p><b>File &gt; Open Matrix...</b> (<kbd>Ctrl+Shift+O</kbd>) opens a
2D coincidence matrix in its own window: a TV matrix (<b>.mtx</b>), a
gamma-gamma matrix exported by CAEN <b>CoMPASS</b> as <b>.json</b>, or a
<b>.json</b> written by Sort List-Mode γγ Data
(see "16. Sorting list-mode γγ data"). Only the histogram is read
(plus, for a SpectraTools file, its X and Y compression factors and, when
it has one, the variance of every cell -- see "Variance: P + w²R" below),
and the matrix panel cannot save a matrix back out; matrices are written
only by Sort List-Mode γγ Data.</p>
<p>A CoMPASS <b>.json</b> matrix also stores a calibration and axis
limits, but they don't describe the matrix's own bins: for a Co-60
export they put the 1173 and 1332 keV lines near 388 and 445 keV, and
one calibration can't serve two detectors with different gains anyway.
So that calibration is ignored, and you calibrate its projections as
usual. Its axis limits are the range CoMPASS was showing on screen, not
the width of its bins, and the file records the bin width nowhere, so a
<b>.json</b> matrix is shown bin by bin: one bin is one channel.
CoMPASS writes each row of its data array as one X bin; the reader
accounts for that, so X and Y are the same axes CoMPASS labels. The
<b>.root</b> file CoMPASS saves for the same run holds the same matrix
and opens through <b>File &gt; Open ROOT File...</b> -- prefer it, since
it does record the bin width. A <b>.json</b> written by Sort List-Mode γγ
Data is different: it records how it was made, may hold negative and
fractional counts, and when compressed or rebinned it records the factor
of each axis, so it opens in ADC channels like the 16k singles.</p>
<p><b>A ROOT matrix is shown in detector channels, the way ROOT and HDTV
show it.</b> CoMPASS stores its energy-energy matrix as 1023 bins over the
same ADC range, 0-16383, as its 16k energy spectra -- about 16 ADC
channels per bin. The projection, the heatmap, the cursor readout, the
cut and background marks, Go To and the Symmetrize... positions all use
those ADC channels, and a cut you activate carries them into the main
window. So a line at ADC 2755 in the 16k spectrum is at 2755 in the cut
as well, the two overlay peak on peak, and one energy calibration serves
both. A <b>.mtx</b> matrix has one bin per channel, so nothing changes
for it. See "Bins and channels" on the Knowledge Database page.</p>
<p><b>Symmetrize...</b> in the matrix panel builds a symmetric matrix,
S = M + M<sup>T</sup>, in a new window; the matrix you started from stays
as it is. Folding lets a gate catch an event through either of its gamma
rays, which roughly doubles the counts in a cut. A matrix from two
detectors has a different gain on each axis, so Y is first put on X's
scale: enter the approximate channels of two lines that appear on both
projections (for Co-60, 1173 and 1332 keV), and each is refined to the
nearby peak centroid. Folding without this would put every line in two
places -- on a Co-60 matrix it widened the peaks by about three quarters.
For a single-array matrix whose axes already share one scale, choose that
option instead and no matching is done. When Y is rebinned onto X's scale,
each count goes whole to one of the channels it overlaps, so the matrix
keeps whole-number counts and gives the same result every time; any counts
that would land outside the matrix are left out, and you are told how
many.</p>
<p>Cells on the diagonal are counted twice -- once with each gamma ray as
the gate -- because that keeps a <b>self-coincidence</b> peak (two gamma
rays of the same energy in one cascade) at its true intensity. Counting
them once cost a simulated self-coincidence peak about 11% of its area and
flattened its top. The doubled diagonal is allowed for in the error bars of
every cut and projection, so those come out right too. In the symmetrized window the X
and Y projections are identical, so the projection choice is fixed.
A matrix holding negative or fractional counts -- background-subtracted or
scaled, such as the random-subtracted matrix from <b>Sort List-Mode γγ
Data</b> -- can be symmetrized too, but only as it stands: rebinning moves
whole counts, so the two-line matching is switched off and the matrix is
folded exactly, fractions and negative cells kept. That is right for a
Sort List-Mode result sorted with the gain match, whose CH1 axis was
already gain-matched onto CH0's. A result sorted with the gain match
skipped has CH1 on its own scale, so Symmetrize refuses it (<b>Cannot
symmetrize</b>), as it does a Rebin... of it and its JSON file reopened
with Open Matrix...; sort the run again with the gain match first.
Symmetrize refuses a matrix that is not square and one that is already
symmetric, and says which. It also refuses (<b>Cannot symmetrize</b>) a
matrix whose X and Y are binned differently -- one made by Rebin... with
different factors on X and Y, or a ROOT matrix whose two axes have
different bin widths -- because S = M + M<sup>T</sup> adds cell (i, j) to
cell (j, i), which only means something when bin i spans the same channels
on both axes; rebin the original with the same factor on X and Y, then
symmetrize that. A matrix that carries a per-cell variance (see below) is
folded only as it stands, its variance with it as V + V<sup>T</sup>: the
two-line matching is switched off for it even when its cells are whole
numbers, and the dialog says why. When such a matrix also holds negative
or fractional counts -- a Sort List-Mode result opened with its variance --
the dialog's note gives that reason and adds that the variance is folded
with it, V + V<sup>T</sup>, with 4 V<sub>ii</sub> on the diagonal in cuts
and projections.</p>
<p><b>Rebin...</b> in the matrix panel sums blocks of bins into one, X
and Y each by its own factor -- &times;1, &times;2, &times;4 and so on up
to &times;64, as long as the factor is no larger than its axis (in bins) -- and opens
the result in a new window, named after the matrix with <b>_x4</b> added
for &times;4 on both axes or <b>_x2y8</b> for &times;2 on X and &times;8
on Y; the matrix you started from stays as it is. Counts are summed
exactly, nothing is split or interpolated, and each new bin sits at the
mean channel of the bins it holds, so a peak keeps its channel and one
energy calibration still serves (see "Bins and channels" on the Knowledge
Database page). The <b>Rebin Matrix</b> dialog shows, for each axis, how
many bins it keeps and how many channels each spans; OK stays greyed out
while both factors are &times;1. When a factor does not divide its axis --
a CoMPASS ROOT matrix has 1023 bins, which no factor above &times;1
divides -- the last bins that do not fill a whole new bin are left out
rather than made into a short last bin: the dialog names their channels
first, and, if those bins held any counts, a <b>Rebinned</b> message
afterwards says how many. A symmetrized matrix is rebinned with one factor on both axes (the Y
factor follows X), so it stays symmetric and its doubled diagonal is still
allowed for. A per-cell variance, when the matrix carries one, is summed
over the same blocks. The program first checks that there is memory for
the result, and refuses with the numbers (<b>Cannot rebin</b>) when there
is not.</p>
<p><b>Variance: P + w²R</b> appears in the panel's top bar when the matrix
carries the variance of each of its cells: a random-subtracted matrix from
Sort List-Mode γγ Data opened with its Open result, or from a SpectraTools
JSON written by version 7.0.1 or later, and whatever Rebin... and
Symmetrize... make of one. Its projections, and every cut activated from
it, then take their error bars from that variance instead of from the
counts, so fits and integrations on them weigh each channel by its real
uncertainty (see "Random subtraction in a sorted γγ matrix" on the
Knowledge Database page). A <b>.mtx</b>, a CoMPASS file, a ROOT matrix and
a JSON written by 7.0.0 carry none, and their error bars come from the
counts.</p>
<p>Decoding a full-size <b>.mtx</b> matrix takes several seconds, so a
<b>Reading matrix...</b> progress window appears while it works; the
application stays responsive throughout, and the panel opens by itself
when the read finishes. That window, like those of Rebin... and
Symmetrize..., cannot be closed or escaped while the work runs. A file that
cannot be read as a matrix is reported in a <b>Could not open matrix</b>
message naming it. Loading is fastest from a local disk -- reading
a matrix across a network share, or from a Windows drive inside WSL, is
noticeably slower.
The matrix panel computes both its X and Y projections up front; pick
which one to work on from the dropdown. Hold <kbd>C</kbd> and click
twice to mark a cut (signal) region -- repeat for as many gates as
you want, and they are summed together -- and hold <kbd>G</kbd> and click
twice for each background region -- any number of background regions
are allowed, and more background generally means better statistics.
<b>Clear Marks</b> resets the cut region and every
background region mark together -- fit marks, committed fits, and any
already-activated cut are all left untouched. <b>Activate Cut</b>
(<kbd>Ctrl+Alt+C</kbd>) computes a background-subtracted
spectrum (weighted automatically by region width, same convention TV uses) and
adds it to the main window like any other loaded spectrum -- you can
fit, calibrate, or export it exactly the same way. Negative counts can
appear in the result and are expected, not an error. <b>Send
Projection</b>, beside Activate Cut, adds the projection the
dropdown shows, X or Y, to the main window as a spectrum of its own, with
its variance when the matrix has one and its channel axis, so a rebinned
matrix's projection keeps its binning. It is named after the matrix,
<b>&lt;matrix&gt;_x_projection</b> or <b>&lt;matrix&gt;_y_projection</b>
with the matrix file's extension; sending the same one again adds a
copy ending " (2)". <b>Show
Heatmap...</b> opens a separate, view-only 2D intensity map of the
matrix with its own zoom/pan controls -- purely for visual reference;
marking and cutting always happens on the projection, not the
heatmap.</p>
<p>The working projection can also be fit or integrated directly, with
no need to activate a cut first -- the same <kbd>B</kbd>/<kbd>R</kbd>/<kbd>P</kbd>
marking and <kbd>Ctrl+F</kbd>/<kbd>Ctrl+I</kbd>/<kbd>Ctrl+B</kbd>/<kbd>Ctrl+C</kbd>
shortcuts described in "7. Performing a fit" and "8. Integration"
above, run by the exact same fitting engine as the main window's, just
pointed at the projection instead of a loaded spectrum. A Fit Results
and Fit Parameters panel pair -- with the same five options
(<b>Independent widths</b>, <b>Left tail</b>, <b>Step</b>, <b>Fit
background</b>, <b>Model weights</b>) and their own
<kbd>Ctrl+Shift+C</kbd>/<kbd>Ctrl+E</kbd>/<kbd>Ctrl+2</kbd>/<kbd>Ctrl+3</kbd>
shortcuts -- appears in this window too, working exactly like the main
window's. Cut/background marks (<kbd>C</kbd>/<kbd>G</kbd>) and fit
marks (<kbd>B</kbd>/<kbd>R</kbd>/<kbd>P</kbd>) don't interfere with
each other -- both can be in progress at once.</p>
<p><kbd>Ctrl+L</kbd> opens the same Calibrate dialog as the main
window's own Calibration..., because it <i>is</i> the main window's
calibration -- there's only one calibration per session, not a
separate one per window. Calibrating from a matrix panel updates the
main window's plot (and any other open matrix panel) immediately, and
calibrating from the main window updates every open matrix panel the
same way. <kbd>Ctrl+=</kbd>/<kbd>Ctrl+-</kbd>/<kbd>Ctrl+0</kbd> (or the
scroll wheel) zoom the projection's X axis, matching the main window's
own zoom, and dragging with either mouse button held slides the
projection along at the current zoom with the Y axis rescaling to suit,
exactly as it does in the main window -- including that a held marking
key (<kbd>C</kbd> or <kbd>G</kbd> for cut marks, <kbd>B</kbd>/<kbd>R</kbd>/
<kbd>P</kbd> for fit marks) keeps the left button on marking rather than
panning.</p>
<p><kbd>Ctrl+C</kbd> here clears everything you have marked on the
projection: the cut and background marks (the same thing the
<b>Clear Marks</b> button does), any in-progress fit marks, and it hides
the committed fits. An already-activated cut spectrum is a separate
loaded spectrum and is not affected.</p>
<p>Switching the dropdown between X and Y projection clears any
in-progress cut/background marks, and discards any in-progress or
committed fit marks for the projection you're leaving -- it's
different underlying data, so nothing carries over, even switching
back to an axis you'd already marked or fit before.</p>

<h3>16. Sorting list-mode γγ data</h3>
<p><b>Operations &gt; Sort List-Mode γγ Data...</b>
(<kbd>Ctrl+Shift+G</kbd>) turns a CAEN CoMPASS list-mode file,
<b>SData_&lt;run&gt;.root</b>, into a random-subtracted γγ matrix. Such a
file holds every event -- channel, picosecond timestamp, ADC energy and a
word of flags -- rather than histograms. The operation pairs two
detectors, chosen in step 1: X (CH1 by default) and Y (CH0 by default),
the same orientation as CoMPASS's own energy-energy matrices, so the
result overlays them. Below, CH1 and CH0 stand for X and Y as chosen.</p>
<p>Opening an SData file through <b>File &gt; Open...</b> or <b>File &gt; Open
ROOT File...</b> asks whether to sort it (it holds no histograms to open);
<b>Yes</b> starts the operation with that file already read into step 1.
Several SData files picked together in File &gt; Open... are offered once,
and <b>Yes</b> starts the operation with all of them listed in step 1.</p>
<p><b>Several files, one matrix.</b> Step 1 can list more than one
list-mode file -- runs of the same set-up, say -- to be sorted into one
summed matrix. The <b>first file is the reference</b>: the flags, the
detectors, the pairing range, the gain match and the time windows are all
chosen on it, and steps 2-4 show it alone. Step 5 then sorts every file
with exactly those settings, one file at a time, and adds their prompt
and random matrices; pairs are formed only within a file, never between
the end of one file and the start of the next.</p>
<p><b>Before you start</b></p>
<ul>
<li><b>Moving between the steps.</b> The operation is five dialogs in a row,
titled from "Sort List-Mode γγ Data — Step 1 of 5: Input" to "Step 5 of 5:
Sort and Save", each with <b>&lt; Back</b>, <b>Next &gt;</b> and
<b>Cancel</b>. <b>Back</b> returns to the previous step with what you chose
there when you last left it with Next (in step 3 also the calibration run and
the re-anchor box); what you changed on the current step before pressing Back
is not kept, except the sensitivity and cutoff of step 3 and the file options
of step 5.
<b>Cancel</b> (or Escape) ends the operation at any step.</li>
<li><b>Nothing is written to disk before</b> you press <b>Sort and Save</b>
in step 5, apart from gain coefficients you choose to save in step 3.
Cancelling earlier leaves nothing behind; files Sort and Save has already
written stay.</li>
<li><b>The main window stays usable</b> while the steps are open: you can
look at, zoom and fit the spectra the sort has sent, open matrices and use
the menus. Progress bars and the gain-shift review block at most the sort's
own window. The steps do not stay on top of the main window; click one to
bring it forward. Only one sort can be open at a time: starting another says
so and brings the open step forward.</li>
<li><b>One job runs at a time.</b> While a progress bar is up -- the sort's
own, opening a matrix, a matrix panel's Rebin or Symmetrize -- starting
another job, a new sort, or the sort's <b>Next</b> says <b>Another job is
still running</b> and waits for you to try again (<b>Back</b> and
<b>Cancel</b> work as usual). A dialog open in another window, such as a
file picker, holds nothing back: when a job finishes, its result appears all
the same.</li>
<li><b>A job cannot be stopped half-way.</b> The progress windows for
reading, sorting, gain-matching the singles and writing have no Cancel
button, and <kbd>Esc</kbd> or the window's close button does not close them
either: each stays until its work is done. Quitting SpectraTools asks before
cancelling an open sort, and refuses while a sort job is running; quit again
when it has finished.</li>
</ul>
<ol>
<li><b>Input.</b> <b>Browse&hellip;</b> picks one or more files, which
replace the list; <b>Add files&hellip;</b> adds more after those listed.
The <b>Files</b> table lists each with its entries and live time (from
its run's info.txt), the first marked <b>(reference)</b>; select a file
and press <b>Make first</b> to make it the reference, or <b>Remove</b> to
take it off the list (removing the first makes the next one the
reference). Every file is read when it is added, and one that cannot be
sorted with the first is left out, named, with the reason: a different
stream (all must be RAW, all UNFILTERED or all FILTERED), a different
timestamp granularity, timestamps that are all zero, or events not in
time order. A file that cannot be read at all is left out too, named with
the reader's error (a truncated or damaged file: "could not be read: the
file is damaged or incomplete", with a short detail); if it was the first one picked, the message says so
and which file is now the first. Add files&hellip;
also leaves out a file with no events on a detector chosen under
<b>Pairing</b>; a listed file that lacks a detector chosen later is named
in red with that reason, and Next is refused until the detectors or the
list change. A file already in the list (the same file, however its path
is written) is not added again: a note in red names it, and each file is
sorted once. To sort the same data twice on purpose, copy the file under
another name. Under the Files table, the <b>Counting rate</b> plot shows
each channel's rate (events per second; CH0 red, CH1 blue) in the file
selected in the Files table, or in the first file when none is selected,
against the run's own clock: the raw timestamps, so a CoMPASS subrun file
(SData_&lt;run&gt;_1.root, _2, &hellip;), whose clock continues the
previous file's, sits where it was measured. Only the events the
<b>Flags</b> table keeps are counted, and the plot redraws when an
Exclude tick changes. <b>Bin width</b> is in whole seconds (1 to 3,600 s,
10 s by default; a typed value takes effect on Enter or when the box
loses focus, the arrows at once); <b>Time in</b> shows the time axis in seconds or
minutes. The file's span, from its first to its last timestamp, is
shaded, and a dashed line at its start is labelled with its subrun
number: _1 for SData_&lt;run&gt;_1.root, _0 for a file without one.
(Without the run's info.txt, a trailing _<i>N</i> is taken as the subrun
number only when it has at most three digits and no leading zero, so a
run named after a date, such as Co60_021226, is not mistaken for subrun
21226.) Each bin's count is divided by the part of the bin inside that
span, so the partly covered first and last bins are not biased low.
They can still read somewhat high on a slow channel, because the span
itself starts and ends on an event, so they do not set the plot's
vertical range (unless no bin is fully covered).
Beside the plot, CH<i>x</i>/CH<i>y</i> is the X detector's kept events
over the Y detector's (the detectors chosen under <b>Pairing</b>), with
the Poisson uncertainty <i>r</i>&middot;&radic;(1/<i>a</i> +
1/<i>b</i>), for this file and, with several files, for all of them
together; it reads &mdash; when the Y detector has no kept events. The
counts are taken in the same pass that reads the file, so nothing is
read again when the selection, a tick, the bin width or the unit
changes. A file whose timestamps span more than 7 days shows no plot,
only the ratios. The <b>File</b>
box then shows what the first file holds: the tree and stream (RAW, UNFILTERED or
FILTERED -- CoMPASS's tree name says which), the number of entries, events
per channel, the timestamp granularity found in the file (10 ns unless
CoMPASS's fine timestamp is on), whether the events are in time order,
and -- when the run's <b>&lt;run&gt;_info.txt</b> is found beside the
stream folders -- the run, its start and stop and each channel's live and
real time. With several files the entries, the events per channel and
the live times are followed by their totals over all files. The live-time
total reads "unknown" unless every file has its info.txt, and for a
channel when a file's info.txt lacks that channel. The <b>Flags</b> table lists every Flags value in the file
with its number of events and what its bits mean; tick <b>Exclude</b> to
drop that value's events. With several files it lists every value found
in any of them, <b>Events</b> still counting the first file's and an
<b>All files</b> column the total, and the ticks apply to every file. Ticked by default is every value with a
pile-up or saturation bit set (0x8000, 0x400 or 0x80, as CAEN's CoMPASS
manual UM5960 names them); applied to the RAW stream, this reproduced
CoMPASS's own UNFILTERED selection exactly on the reference run. Under <b>Pairing</b>, choose the
<b>X detector</b> and the <b>Y detector</b> (Y is also the gain
reference) and the <b>Maximum |Δt|</b>, the largest |t(X) &minus; t(Y)|
that still makes a pair: 2,000 ns (&plusmn;2 &micro;s) by default, at most
100,000 ns. It is rounded to a whole number of timestamp ticks, as the
note under it says, so the outermost time bin is never half filled. Every
X event is paired with every Y event inside that range, not only the
nearest one. A file whose events are not in time order, or whose
timestamps are all zero, is refused with the reason. On <b>Next &gt;</b>
the first file's singles are sorted and its pairs formed; the other files
are read, paired and sorted in step 5.
<p><b>Three or more detectors.</b> The number of detectors is read from the
data, never asked: every digitizer input with events in the first file is
one. An input of a second digitizer board is named with its board, such as
B1CH0, so it is not confused with CH0 of the first. With three or more, a
row of boxes lists them, all ticked, and <b>X detector</b> reads <b>All N
detectors, every pair</b>: each is paired with every other, never with
itself. <b>Y detector</b> is then the gain reference. Untick a detector to
leave it out; choose one detector as X to sort only that pair, as above.
<b>Align the detectors' times</b> (ticked by default) corrects for cable and
electronics delays: the prompt peak of each detector pair in the first file
gives each detector's time offset against the reference, rounded to whole
timestamp ticks, and the offsets are taken off before the maximum |Δt| is
applied, in every file. A detector with no significant prompt peak is left as
it is, and step 2 says so. How the steps differ for several detectors is said
in each; "Coincidences of several detectors" on the Knowledge Database page
explains the method.</p>
<p><b>Use the UNFILTERED stream</b> (<b>SData_&lt;run&gt;.root</b> in the
run's UNFILTERED folder). CoMPASS's FILTERED stream has been through its
software coincidence, which keeps the pairs in the prompt peak and drops
essentially every other pair -- so the random windows of step 4 have
nothing to measure and the subtraction removes nothing. A FILTERED file is
accepted, but step 1 shows a warning saying so, and step 4 warns again
when the random windows hold (almost) nothing. A RAW file works too,
with the default flag exclusions selecting what UNFILTERED holds.</p>
<p><b>Changing step 1 later.</b> If you go back and change the file (with
several, the first one), the excluded flags (of the values the first file
holds), a detector or the pairing range, the file is sorted again on Next
and the gain match has to be redone (<b>Load coefficients...</b> brings a
saved one back). The time windows are placed afresh too, at their defaults
for the new data, since they were set on the first file's time spectrum.
Adding or removing a later file (not the first) keeps steps 2-4 as they are
-- even when that file brings a Flags value ticked by default -- and only
drops a result step 5 has already sorted. Ticking or unticking a Flags value
that only later files hold does the same, except that the later files' gain
shifts, measured on singles sorted with the old ticks, are forgotten too, so
step 3 asks for them to be measured again.</p></li>
<li><b>Singles.</b> Both detectors' singles at full resolution, 16384
channels (<b>Logarithmic counts</b> is on by default), and under the plot
each channel's counts and how many fell outside 0-16383, the events
excluded by their Flags value, and the number of pairs found within the
pairing range. Nothing is chosen here; it is the place to see that the
file was read the way you meant. <b>Send to main window</b> adds both
singles to the spectrum list as ordinary spectra, named after the run
and the channel, to fit, calibrate or save as usual; the operation stays
open.
<p>With three or more detectors the plot shows them all, and the text under it
gives the pairs of each detector pair and the time offsets found.</p>
<p><b>Zooming, here and in the later steps.</b> The singles, the gain-match
plot, <b>Show spectra...</b> and <b>Show fit...</b> (step 3), the gain-shift
review and the time-difference plot (step 4) each have the plot toolbar
(Home, Back, Forward, Pan, Zoom to rectangle), and the mouse wheel zooms the
horizontal axis about the cursor -- up zooms in, down out, never past the
full range. A redraw (a refit, a ticked pair) keeps the horizontal zoom,
while the vertical range is drawn in full again; Home returns to the full
view. While Pan or Zoom is switched on, a click on a peak does not pick
it.</p></li>
<li><b>Gain matching.</b> CH1 (X) is put on CH0's (Y) ADC channel scale
by a polynomial, ch0 = P(ch1), fitted to peaks both detectors see; CH0
itself is not changed. "Gain matching two detectors" on the Knowledge
Database page explains the map, how its pairs are weighted and how far it
can be trusted.
<p><b>Three or more detectors.</b> The step shows a table instead, one row per
detector. <b>Match all detectors</b> maps every detector onto the reference
in one go, from this run or from a calibration run (<b>Calibration run
(SData)&hellip;</b>), with the source file, sensitivity and low-channel cutoff
described below. A quadratic map is used only where it stays close to the
straight line outside the pairs; otherwise the line is, and <b>Remarks</b>
says so. The plot shows all the spectra on the reference's scale, so a line
must stand at one place in all of them. <b>Review&hellip;</b> opens the step
described below for one detector; <b>Use this match</b> there takes its result
back to the table. <b>Skip</b> leaves a detector on its own scale. With
several files, <b>Track the gain shift</b> and <b>Measure</b> correct each
later file, every detector against the same detector in file 1; one that
could not be measured is shown as failed and is not corrected.</p>
<p><b>Find the peaks.</b> Under <b>Peaks from</b>, <b>This run</b> uses the
run's own singles. <b>SData file...</b> sorts another list-mode file --
a calibration run with lines across the range, such as Eu-152 -- with
the same excluded flags and channels, and <b>Two spectra...</b> takes
two 1-D spectra, asking for CH0's first and then CH1's; either one
switches to <b>Calibration run</b>. Under <b>Pairing</b>, <b>Source
file</b> is optional: with <b>None (pair by position)</b> CH1's peaks are
paired with CH0's by position; with a <b>.sou</b> file (the bundled ones
are listed, or <b>Browse...</b>) each detector's peaks are identified by
energy and peaks of the same energy are paired; a Na-22 file (511 and
1274.5 keV) is among the bundled ones. <b>Sensitivity</b>
(default 5 sigma) is the peak search's. <b>Find and pair peaks</b>
searches and fits both spectra and fills the table: CH1 and CH0
centroids, the energy (with a source), both FWHMs and the residual, with
a <b>Use</b> box per pair. Peaks too weak to mean anything (area under five
times its error, or under 1% of the strongest peak's) are set aside, and a
pairing that is ambiguous is refused with the reason, not guessed.</p>
<p><b>Choose the pairs and the order.</b> Under <b>Fit</b>, pairs whose CH0
centroid is below the <b>Low-channel cutoff</b> (default 300 channels) start
unticked, since the threshold edge and noise sit there. Changing the
cutoff re-applies the default ticks. A pair the matcher itself doubted
also starts unticked, and moving the cutoff never ticks it. <b>Order</b>
is <b>1 (linear)</b> or <b>2 (quadratic)</b>; order 2 needs at least four
ticked pairs and is greyed out with fewer. It starts at 2 with four or
more ticked pairs and at 1 otherwise, but the choice is yours. Every tick
and every change of order refits at once. A map that is not increasing
over the whole ADC range is refused.</p>
<p><b>Check the map.</b> The plots show each pair's residual (unticked pairs
hollow), the map over the whole ADC range, and CH0's singles with the
gain-matched CH1 singles laid over them. The line under the table gives the
polynomial, written ch0 = ... ch1 like the plot titles, with the channels
chosen in step 1, its rms and reduced chi-squared, and the CH1 channels the
ticked pairs cover. <b>Outside that range the map is extrapolated</b>: it is
drawn dashed over a grey band, and with order 2 the straight line through the
same pairs is drawn dotted beside it. When the quadratic leaves that
straight line by more than one FWHM (the largest FWHM among the ticked pairs)
anywhere outside the pairs, an orange warning says by how many channels
and where. Pairs that reach further, such as a calibration run's, settle it.
If order 1 fits the pairs about as well, use order 1; if its residuals are far
larger than order 2's, keep order 2 and do not rely on the map outside the
pairs.</p>
<p><b>Show spectra...</b> (under Pairing) opens a large window with the
CH1 and CH0 spectra the peaks come from, one above the other, and below
them CH0 with the gain-matched CH1 laid over it. Every peak the search
fitted is marked: a filled triangle numbered as its row in the table is a
pair in the fit, a hollow one a pair left out, and -- after <b>Find and
pair peaks</b> in this visit to the step, not for pairs loaded or kept
from before -- a grey cross a peak that was found but not paired. <b>Show fit...</b> (under Fit) opens the
residuals, with their error bars, and the map, large, with the same
numbering. In either window a click on a numbered peak or point ticks or
unticks that pair, exactly as its <b>Use</b> box does: the fit is redone
and the table, the small plots and both windows follow. A click counts
only when the window's zoom and pan buttons are off, so zooming never
changes a tick. Both windows can stay open beside the step while you
work, and close with it.</p>
<p><b>Re-anchoring a calibration run's map.</b> The detectors' gains during
a calibration run need not be the data's. With <b>Calibration
run</b> selected, the box <b>Re-anchor the map to this run's own
lines</b> appears under <b>Peaks from</b>, ticked by default. With it
ticked, the peaks both detectors show in file 1's singles (this step's
<b>Sensitivity</b> and <b>Low-channel cutoff</b>) are found and paired by the
same rules as <b>Find and pair peaks</b>, and the calibration run's map is
corrected by a straight line fitted to them. The sort, the gain-matched
singles and saved coefficients then use the corrected map.
It runs behind a progress window, and again whenever
the fit changes (<b>Find and pair peaks</b>, a tick, the order, the
low-channel cutoff), the peak source changes, the box is ticked or
coefficients are loaded; a change of <b>Sensitivity</b> alone does not
redo it (press <b>Find and pair peaks</b>). <b>Next</b> is refused while
it runs.
It needs at least two lines both detectors show in file 1; with fewer, or
if it fails, the calibration run's map is used as it is and the step says
why: "Not re-anchored (<i>reason</i>); the calibration run's map is used
as it is." When it works, a second line under the table reads
"Re-anchored to file 1 at <i>N</i> lines: ch0 = a0 + a1 * P(ch1), rms ...
ch. The sort uses ch0 = ...". The table, the residuals and the CH0/CH1
overlay stay those of the calibration run's own fit; the map plot draws
the re-anchored map beside it, dash-dotted, with the file-1 lines it was
anchored to as open squares. Untick the box to use the calibration run's
map unchanged. The sort log records "re-anchored to file 1: ... at
<i>N</i> lines" with each file-1 line, and the JSON files keep the straight
line, its rms and the lines. With <b>This run</b> nothing is re-anchored: the
map is already made on file 1.</p>
<p><b>Later files (<i>n</i>): gain shift</b> appears when step 1 has more
than one file. A detector's gain drifts, so a later run can see the same
lines a few channels away from where file 1 does. With <b>Track the gain
shift of files 2&ndash;<i>n</i> against file 1</b> ticked, <b>Measure and
review...</b> sorts each later file's singles (once; they are kept for a
second measurement), looks in each detector for the reference lines, pairs
them by the same rules as <b>Find and pair peaks</b>, and fits a straight
line per detector that puts the file onto file 1's scale. Peaks below the
low-channel cutoff are not used. The reference lines depend on the peak
source, and the step's text and the review window's introduction say which
are in use:</p>
<ul>
<li>With <b>This run</b>, those of the ticked pairs, where the gain match
has them, which are the first file's own. With loaded coefficients, whose
lines are where another run had them, the reference is file 1's own lines, as
with Calibration run below. A
re-anchored map loaded with <b>This run</b> selected is measured like one
made with Calibration run, since its pairs are a calibration run's.</li>
<li>With <b>Calibration run</b>, file 1's own lines: the peaks found in file
1's CH0 and CH1 singles with this step's sensitivity and low-channel cutoff,
since the data need not contain the calibration source's lines at all. Each
later file is put onto file 1's scales and then the calibration run's gain
match is applied. File 1 itself is tied to the data by re-anchoring, or, with
the re-anchor box unticked, assumed to share the calibration run's detector
gains, which nothing checks.</li>
</ul>
<p>The review window's table shows, per file, how far each line moved in CH0
and CH1 (positive: the line sits lower in that file than in the first), the
two straight lines and the status, and a plot shows the shift at each line
against the file number. Untick <b>Use</b> to sort a file uncorrected. A file
whose lines cannot be found or paired, or whose lines would mean a gain change
outside &times;0.8 to &times;1.25 (too large for a drift, so the peaks were
probably paired wrongly; re-anchoring has the same limits), is shown as failed
and is sorted uncorrected; <b>Remove file from the sort</b> leaves it out instead. An
unexpected error in <b>Measure and review...</b>, <b>Measure all again</b> or
<b>Remove file</b> is reported, in the review window's status line or in a
message box. Sorting and measuring run behind a progress bar, file by file,
and step 5 reuses the singles sorted here instead of reading those files for
them again. Step 5 then sorts each corrected file with both detectors put
through their straight lines, and CH1 then through the gain match.</p>
<p>Changing what the measurements were made
against makes them stale, and Next asks for them again: with <b>This
run</b>, the ticks of the gain match; with <b>Calibration run</b>, the
sensitivity, the low-channel cutoff, or a new gain match that moves where
that cutoff falls on CH1; and switching between the two peak sources.
The review window then shows "Not measured against file 1 with these
settings" (with This run: "Not measured against this gain match").</p>
<p><b>Save coefficients...</b> writes the gain match to a small JSON
file and <b>Load coefficients...</b> reads one back, so a later run on
the same set-up can reuse it without finding peaks. A re-anchored map is
saved as the sort uses it, with its anchor. Loaded with <b>Calibration
run</b> selected, the calibration run's own map is recovered from it and,
with the re-anchor box ticked, re-anchored to the present file 1 (unticked,
it is used un-anchored); with <b>This run</b> it is used as it is.</p>
<p><b>Skip gain matching
(CH1 keeps its own scale)</b> sorts CH1 as it is; the two axes then have
different gains, and such a matrix must not be symmetrized as it stands.
With a gain match, events mapped outside 0-16383 are dropped and counted in
step 5.</p>
<p><b>Leaving step 3 with Next</b> adds two spectra to the main window at
once, with no button to press: CH0's singles as they are,
<b>&lt;run&gt;_CH0_singles_gain_reference.txt</b>, and CH1's singles put on
CH0's scale with the gain match,
<b>&lt;run&gt;_CH1_singles_gain-matched_to_CH0.txt</b>. CH1 is mapped count
by count, by the rule the sort uses, so the second spectrum
holds whole counts. Counts the map sends below
channel 0 or above 16383 are dropped, as in the sort, and the main
window's status bar says how many. With gain matching skipped, CH1's
singles go as they are, as
<b>&lt;run&gt;_CH1_singles_gain_match_skipped.txt</b>. A <b>Gain-matching
the singles…</b> progress window shows while it works; if it fails, a
warning says why and the operation carries on. Going back and changing the
gain match replaces the two spectra added before instead of adding two
more, and leaving step 3 again with the gain match unchanged adds nothing.
Sorting the same run with the same detectors again, in a later Sort
List-Mode γγ Data, replaces them too, so the list never holds a "(2)"
copy of them; spectra you loaded yourself, and those added with Send to
main window, are left alone.
They are counts, so they fit and integrate like any spectrum read from a
file. With several files they are the first file's; step 5 adds the sums
over all files.</p>
<p><b>Coming back to step 3.</b> The step keeps the gain match itself (its
pairs, ticks and order), the peak source and the re-anchor box as you left
them with Next, and the sensitivity and the cutoff as last set. A calibration
run stays loaded and selected, and its map is kept as it was (re-anchored or
not) rather than re-anchored again, so gain shifts measured against file 1
stay current. Only the source file starts afresh.</p></li>
<li><b>Time windows.</b> The spectrum of Δt = t(CH1) &minus; t(CH0) over
the pairing range, one bin per timestamp tick -- or, when that would be
more than 100,000 bins (a fine timestamp of 1 ps over a wide range), bins
of a whole number of ticks, as the axis label says; the windows, their
counts and w are still worked out per tick -- with the usual zoom
toolbar and a <b>Log scale</b> box. With three or more detectors it is the
sum over all detector pairs, their time offsets taken off (step 1). Mark one prompt window and one or
more random windows. <b>A drag on the plot</b> either <b>sets the prompt
window</b> or <b>adds a random window</b>, as the radio buttons say;
holding <kbd>P</kbd> or <kbd>R</kbd> while dragging does one or the other
for that drag. A drag snaps to whole bins. You can also type the edges in
ns into the from/to boxes under <b>Prompt window</b> and <b>Random
windows</b>; <b>Add random window</b> adds one over the widest stretch no
window touches, and <b>Remove</b> takes one away. A window holds the bins
whose centres lie inside it. The defaults are a prompt window of the
highest bin &plusmn;10 ns (at least one bin each side) and two random
windows, from &plusmn;500 ns out to the edge of the range. With a pairing
range of 500 ns or less the random windows take the outer half of each
side instead, and none are placed when there is no room beside the
prompt window.
<p>Shown live: each window's bins and pairs, then
<i>w</i> = N<sub>prompt</sub> / N<sub>random</sub>, where the N are the
numbers of Δt bins in the prompt window and in all random windows
together, the random level expected under the prompt (<i>w</i> &times;
the random pairs), and the net prompt pairs with their uncertainty,
&radic;(prompt + <i>w</i>&sup2; &times; random). With 10 ns ticks and the
defaults (&plusmn;2 &micro;s), the prompt window is 3 bins and the random
windows 2 &times; 151, so <i>w</i> = 3/302. Overlapping windows, a window
holding no bin and no random window at all are shown in red and keep Next
disabled. When all random windows together hold fewer than 10 pairs,
an orange warning says the random level is not measured (and, for a
FILTERED file, why); it is a warning, not a refusal. "Random subtraction
in a sorted γγ matrix" on the Knowledge Database page explains the
weighting.</p></li>
<li><b>Sort and save.</b> Under <b>Files</b>, tick what to write; the
matrix is asymmetric, X on the x axis (CH1 by default) and Y on the y
axis (CH0 by default). With three or more detectors it is the sum of all
detector pairs, both axes on the gain reference's scale, and <b>Also a matrix
for each of the N detector pairs</b> writes every pair's own matrix as well,
in the same formats, with the pair in the file name, such as _CH2-CH1; they
add up exactly to the sum. The boxes <b>Rebin X by</b> &hellip; <b>and Y by</b>
&hellip; sum that many
ADC channels into one bin on each axis, chosen independently from the
powers of two that divide 16384, &times;1 to &times;64, for the .mtx, the
sparse JSON and Open result; the text beside them gives the size, such as
"&rarr; 4,096 &times; 16,384 bins (X &times; Y)" for &times;4 on X and
&times;1 on Y. &times;1 on both, the default, is full resolution. Counts
and their variance are summed exactly, and a bin of <i>f</i> channels sits
at their mean channel, so a peak keeps its ADC channel -- in Open result
and in both JSON files, which record the factors. A rebinned <b>.mtx</b>
records no factor (only its name, such as <b>_x4</b>, does), so opened
again with Open Matrix... it is shown one bin per channel: a peak at ADC
2755 reads at about 688 for &times;4. Open the sparse JSON instead to keep
the ADC axis.
<ul>
<li><b>.mtx</b> -- TV's format, at that binning (16384 &times; 16384 at
&times;1). It has no room for the variance. Its cells are whole
numbers, so each value is <b>stochastically rounded</b>: a cell holding
3.3 becomes 4 with probability 0.3 and 3 otherwise. Ordinary rounding
would be biased: with <i>w</i> = 3/302 a cell holding one random pair
and nothing else is &minus;0.0099, which rounds to 0, so in a sparsely
filled matrix nearly the whole subtraction would vanish. Rounded at
random, every cell keeps its expected value, and the fixed seed gives the
same file every time.</li>
<li><b>Sparse JSON</b> -- at that binning, with the exact values and the
variance of every cell; read by SpectraTools.</li>
<li><b>Dense CoMPASS-style JSON, compressed by</b> &times;4, &times;8,
&times;16, &times;32 or &times;64 (&times;16 preselected: 1024 &times;
1024, the size of CoMPASS's own energy-energy export). The box beside it
reads <b>same on Y</b>, or gives Y a factor of its own. It is always
compressed from the full-resolution result, whatever the rebin factors
above: exact values and their variance, blocks of cells summed; a dense
file is at most 4096 per axis.</li>
</ul>
<b>.mtx</b> and <b>Sparse JSON</b> are ticked by default. Both JSON files
also record how the matrix was made: the run, the windows, <i>w</i>, the
seed, the gain coefficients, the totals and the X and Y factors. Under <b>Where</b>, the
<b>Folder</b> starts two levels above the (first) SData file -- the run folder
when the file is in CoMPASS's UNFILTERED, FILTERED or RAW folder. Once you
have saved into another folder, the next sort's step 5 starts there
instead, as long as that folder still exists; saving into the run folder
again goes back to starting in each run's own folder. The <b>Base name</b> starts as
<b>&lt;run&gt;_gg_sub</b> -- with several files, the first file's run and
their number, <b>&lt;run&gt;_&lt;n&gt;files_gg_sub</b>; <b>Will write:</b> lists the files
(&lt;base&gt;.mtx, &lt;base&gt;.json, &lt;base&gt;_x16.json). A rebinned
.mtx and sparse JSON carry the binning in their names --
&lt;base&gt;_x4.mtx for &times;4 on both axes, &lt;base&gt;_x2y8.json for
&times;2 on X and &times;8 on Y -- and so does a dense JSON whose Y factor
differs (&lt;base&gt;_x16y32.json). When the sparse and the dense JSON would
have the same name, because they are at the same binning, Sort and Save
refuses and says so: untick one or change a factor. Files that
already exist are replaced only after you confirm.
<p><b>Sort and Save</b> sorts the prompt and random matrices from the
pairs in the windows, applies the gain match, forms S = P &minus;
<i>w</i>&middot;R and writes the ticked files. Each file is written under
a temporary <b>.partial</b> name and renamed only when complete, so a
failure never leaves a truncated file under the real name. The summary
then gives the pairs in each window, how many were sorted and how many
were dropped because X or Y lay outside 0-16383 (after the gain match,
when there is one), <i>w</i>, the net
total, the seed, the variance of the net -- P + <i>w</i>&sup2;R summed over
the cells, with its square root, stored in each JSON but not in the .mtx --
and each file written with its size. The button now
reads <b>Finish</b>; changing an option turns it back into Sort and Save,
to write again. If you go back from this step, its file options are kept as
long as the list of files is unchanged; a different list starts them from the
defaults again.</p>
<p><b>Settings log</b>: every sort that runs to the end (even
if writing a file fails) also appends a
plain-text record of the sort to <b><i>base</i>_sort_log.txt</b> in the
output folder -- the date, the SpectraTools version, the input files,
detectors, excluded flags and pairing range, the gain-match coefficients
and peak pairs, each later file's gain shift and whether it was used, the
time windows and <i>w</i>, the rebin and compression factors, the files
written with their sizes (or the error that stopped the writing), the pair
counts, the totals, the seeds and the gain-matched singles sent to the main
window (by this sort, or by step 3). Every number the JSON metadata also
holds is taken from it, so the two cannot disagree; the log adds the
settings the JSON does not record. A later sort of the same base
name is added below the earlier ones, so the file is a history of that
base. The summary shows where the log went; if it could not be written, the
sort and its files still stand and the summary says why.</p>
<p><b>With several files</b>, Sort and Save reads, pairs and sorts each
further file in turn with the settings of steps 1-4 (apart from the
first file's pairs, which step 1 already holds, only one further file's
pairs are in memory at a time), adds every file's prompt and random counts
into one P and one R, and forms S = P &minus; <i>w</i>&middot;R with the
same <i>w</i>, since the windows are the same for every file. Each file's
gain dither has its own seed (file <i>i</i>, counting the first as 0:
seed + 3<i>i</i> for the prompt, seed + 3<i>i</i> + 1 for the random), so
the result is reproducible and the first file is placed exactly as in a
one-file sort. With gain-shift tracking (step 3) a corrected file's Y
axis has a dither of its own, at the file's two seeds + 500000, and its
singles are corrected count by count too, so the summed singles are on
one scale; the JSON files record, for each later file, whether it was
corrected and, if it was, its two straight lines (the CH1 line before the
gain match), and whether tracking was on. The summary first lists each file's prompt and random
pairs, the counts sorted and those dropped, then the totals; both JSON
files record every input file with its counts and seeds. As soon as a
sort of several files finishes, the singles summed over all of them go to
the main window by themselves, as in step 3: CH0's as they are and CH1's
gain-matched (as they are, when gain matching was skipped), named as in
step 3 with _<i>n</i>_files_summed added, so the summed spectra are
matched like the matrix. They also follow the matrix's
rebin (<b>Rebin X by</b> &hellip; <b>and Y by</b>): when X and Y are rebinned by the same factor (&times;2,
&times;4, ...), both summed spectra are rebinned by it too, every bin the
exact sum of the channels it covers, and they carry the rebinned channel
axis, so the main window still shows detector channels, not bin numbers.
When X and Y are rebinned by different factors one bin width cannot fit
both, so they stay at full resolution, and the summary says so: "The
summed singles are at full resolution: X and Y are rebinned differently."
(when they were rebinned: "The summed singles are rebinned x<i>f</i>,
like the matrix."). The line under the buttons begins <b>Added to
the main window:</b>, names them (each ending "(<i>n</i> files summed)") and
says what the gain map dropped and whether they were rebinned;
sorting the same files again, in this Sort List-Mode γγ Data or a later
one, replaces them. <b>Send summed singles</b>, offered only with several
files, sends the same two gain-matched spectra again, by the same rebin
rule, replacing them --
use it to bring one back after closing it. The first file's own singles, raw,
come from step 2's Send to main window.</p>
<p><b>Open result</b> opens S in a Matrix panel at the binning chosen
under Files, with its variance (the panel shows <b>Variance: P +
w²R</b>). The panel is named after the JSON file that holds that matrix
(&lt;base&gt;.json, &lt;base&gt;_x2y8.json, or &lt;base&gt;_x16.json for
the compressed version). If no such file was written -- you changed the
factors, the folder or the base name after Sort and Save, say, or wrote
only the .mtx, whose cells are rounded -- the name ends in
<b>_not_saved</b>: the panel still holds the result at the factors now
chosen, and Sort and Save writes it. At full resolution it is
a 16384 &times; 16384 matrix of 8-byte values, 2 GiB, so you are asked
first, with <b>Open full resolution</b> and, when the dense JSON is
ticked at another binning, a compressed version (<b>Open &times;16
compressed</b> for the &times;16 file, 8 MiB; <b>Open &times;16 on X,
&times;32 on Y compressed</b> when its Y factor differs). Rebinned, the
first button reads <b>Open rebinned &times;4</b> (or <b>Open rebinned
&times;2 on X, &times;8 on Y</b>), and a result under 256 MiB -- &times;4
on both axes is 4096 &times; 4096, 128 MiB -- opens without asking. On the
development machine a full-resolution result without a variance, open in a
Matrix panel, took about 2.0 GiB of memory (+2,090 MiB resident, peak +2,118
MiB, all of it returned when the panel closed); the variance adds to
that. Before opening,
the program asks the operating system how much memory is free and
refuses, with the numbers, when that is too little; the variance is
counted in. <b>File &gt; Open
Matrix...</b> does the same for a full-resolution sparse JSON, whose
loading peaked at +2.15 GiB without a variance. The full-resolution matrix is one bin per
ADC channel; a rebinned or compressed one -- here, or a JSON written by
Sort List-Mode γγ Data and opened with Open Matrix... -- reads in ADC
channels, each axis by its own factor, so a peak sits at the same channel
as in the 16k singles. (A CoMPASS JSON still opens one bin per
channel.)</p>
<p><b>Then symmetrize, if you want to.</b> The result is asymmetric, and
when CH1 was gain-matched onto CH0 in step 3 its axes already share one scale.
<b>Symmetrize...</b> in the Matrix panel folds it exactly as
S + S<sup>T</sup>, negative and fractional cells kept, with the two-line
matching switched off (see "15. Matrix analysis"), and its variance
with it. A matrix sorted with gain matching skipped is refused, with the
reason; and rebin X and Y by the same factor if you mean to symmetrize:
Symmetrize refuses a matrix whose axes are binned differently. Cuts work as on any
matrix, and negative counts in them are expected. Opened with Open result
or from either JSON, the matrix carries its variance, and the error bars of
its cuts include the subtraction's own uncertainty; reopened from the .mtx
it has none, and they leave that out -- see "Random subtraction in a sorted
γγ matrix" on the Knowledge Database page.</p></li>
</ol>

<h3>17. Efficiency calibration</h3>
<p>After a calibration against a source file, made automatically or with
Calibrate from Fitted Peaks, <b>Auto MC Efficiency Calibration...</b> on the Energy Calibration window
fits the detector's <i>relative</i> efficiency from those same peaks. It
needs at least six of them matched to lines with a usable uncertainty
(points you unticked do not count); when
it does not have that, the button is disabled and its tooltip says which
condition failed.</p>
<p>The fit runs as a Monte Carlo and takes about a minute, on a worker
thread with a progress dialog you can cancel. It fits two independent
models at once -- <b>KRF</b> and <b>Radware</b> -- and the window that
opens shows both, each with its 1-sigma band, over the measured points,
with a residual strip underneath.</p>
<p>Type an energy and press <b>Examine</b> to read both models at that
energy. Each reports the Monte Carlo mean, its uncertainty (widened by the
Birge ratio when the points scatter too much, like the band), and the
best-fit value beside it; the two differ slightly, and seeing by how much
is the reason both are shown.</p>
<p>The <b>Apply:</b> radio buttons choose which curve is used. That choice
also sets the scale: the selected model's curve is normalised to peak at
exactly 1, so switching models changes every number, including the ones
written to file. The other curve is drawn on the same scale and may run
above 1 where it sits higher -- that is the disagreement between the
models, not an error.</p>
<p><b>Save efficiency...</b> writes two files, one row per calibration peak
and one row per channel. Both carry both curves.</p>
<p><b>Apply to:</b> chooses which loaded spectrum to correct -- not
necessarily the active one, since the spectrum you want corrected is often
not the one you were looking at when the calibration finished.
<b>Apply</b> divides that spectrum bin by bin by the selected curve and
adds the result as a <i>new</i> spectrum beside the original, which is left
untouched. The new spectrum is named after the original with
<i>[eff-corrected KRF]</i> or <i>[eff-corrected RW]</i> appended, so which
curve produced it stays visible.</p>

<p><b>Apply to all</b> corrects every loaded spectrum at once. It skips two
kinds of spectrum and says how many: ones that are already efficiency
corrections, because correcting a correction is meaningless, and ones whose
correction under this model already exists, so pressing the button twice
does nothing rather than filling the plot with identical copies.</p>

<p>Either way this needs an active energy calibration, since that is what
gives each bin an energy. If the active calibration is not the one the
efficiency was fitted under, you are asked first -- the same curve applied
through a different channel-to-energy map is a different correction.</p>

<p><b>Everything below 50 keV is set to zero</b> in the corrected spectrum,
whatever the curve says there. Below the lowest calibration line the fitted
efficiency falls away towards zero, and dividing by it explodes: on a
0.5 keV/channel calibration against a curve fitted from 121.8 keV, a flat
1000 counts becomes about 5.7&times;10<sup>96</sup> at the second channel --
one bin like that sets the vertical scale and hides the whole spectrum. A
spectrum whose first channel already lies above 50 keV loses nothing. Bins
dropped for any <i>other</i> reason -- an efficiency that came out zero,
negative, or undefined -- are reported in a message afterwards; the
low-energy floor is not, because it applies to every correction.</p>

<p>The fitted efficiency is kept after you close the window.
<b>Operations &gt; Show Efficiency...</b> reopens it, so a spectrum loaded
later can be corrected without refitting. The entry is greyed out until an
efficiency has been fitted.</p>

<p><b>Operations &gt; Load Efficiency...</b> brings back one saved in an
earlier session -- pick its <b>_bins</b> file, or its <b>_peaks</b> file
with the _bins file beside it. A small window shows what the file holds,
lets you choose KRF or Radware, and applies it through the same <b>Apply
to</b> list and the same rules as the fitted one. <b>Use its energy
calibration</b> makes the calibration the efficiency was made under the
active one; skip it if you have already calibrated the new spectrum
yourself.</p>

<p>What comes back is the curve that was applied when you saved it, not a
refit. It is read from the saved curve rather than rebuilt from the saved
parameters, because the two are not the same: the program applies the
Monte Carlo mean, and for Radware the single best fit can sit several percent
away from that mean inside the fitted range. Only the finished curve is
saved -- not the measured points or the Monte Carlo behind it -- so a
loaded efficiency can be applied but not shown as a fit, and bins beyond
the energies the file covers are zeroed rather than guessed at.</p>
"""
    return _page(
        "SpectraTools -- HowTo",
        _with_contents(body, before="Step-by-step guides", back_level="3"),
    )


@functools.lru_cache(maxsize=1)
def build_knowledge_database_html():
    """The fit model, parameter meanings, and calibration math, each
    cross-referenced to one of help_figures.py's annotated figures
    -- content verified against peak_fit.py/fit_mode.py's actual
    behavior through two rounds of correction after the first draft
    shipped wrong claims about area terminology and multiplet parameter
    sharing (see commits f9c73cd and ce57765)."""
    efficiency_models_src = _embed_png(efficiency_models_figure())
    efficiency_band_src = _embed_png(efficiency_band_figure())
    anatomy_src = _embed_png(anatomy_of_a_fit_figure())
    tail_src = _embed_png(tail_effect_figure())
    sigma_fwhm_src = _embed_png(sigma_fwhm_figure())
    multiplet_src = _embed_png(multiplet_figure())
    integration_bg_src = _embed_png(integration_background_figure())
    calibration_src = _embed_png(calibration_curve_figure())
    matrix_src = _embed_png(matrix_projection_cut_figure())
    align_src = _embed_png(align_figure())
    gain_match_src = _embed_png(gain_match_figure())
    time_windows_src = _embed_png(time_windows_figure())
    labr_self_activity_src = _embed_png(labr_self_activity_figure())

    body = f"""
<h1>SpectraTools -- Knowledge Database</h1>
<p>This page explains how SpectraTools actually performs a fit, what
each fit parameter means, and how calibration and integration work
underneath the HowTo page's step-by-step instructions.</p>

<h2>Why a tailed Gaussian?</h2>
<p>A germanium or scintillator detector doesn't record a perfectly sharp
line at a gamma ray's true energy: incomplete charge collection in germanium,
and similar losses in a scintillator (light that is not collected evenly, for
example), skew a fraction of events to a slightly lower
apparent energy. The result is a peak that's very close to Gaussian
near its center, but with a low-energy shoulder a pure Gaussian can't
reproduce. SpectraTools fits this shape directly rather than ignoring
the shoulder or fitting it as a separate background component.</p>

<h2>The fit shape</h2>
<figure>
<img src="{anatomy_src}" alt="Anatomy of a fit">
<figcaption>Figure 1. A single peak: the two background regions (B), the
fit region (R), the peak position (P), and the resulting fitted
curve.</figcaption>
</figure>
<p>Fitting proceeds in the same order you mark it in: the two background
regions fix a straight line (slope and intercept) under the peak; the
fit region defines the span actually fit; each peak mark seeds one
peak's starting position. The peak shape itself, following the
<b>Hypermet</b> function this app ports from the <code>gf3</code>
peak-fitting tool, is:</p>
<p style="text-align:center"><code>(1&minus;r)&middot;exp(&minus;w&sup2;) + r&middot;exp(dx/&beta;)&middot;erfc(w+y)/erfc(y)</code></p>
<p>where <code>dx = channel &minus; position</code>,
<code>w = dx / (&sigma;&radic;2)</code>, and
<code>y = &sigma; / (&beta;&radic;2)</code> -- a Gaussian core
(the <code>(1&minus;r)&middot;exp(&minus;w&sup2;)</code> term) blended
with an exponential tail on the low-energy side (the
<code>r&middot;...</code> term).</p>
<p>With <b>Step</b> ticked, one more term is added to each peak, also
from <code>gf3</code>:</p>
<p style="text-align:center"><code>step&middot;erfc(w)/2</code></p>
<p>a smoothed shelf that is <code>step</code> of the peak&rsquo;s own
height far below the peak, half that at the centroid, and nothing above
it. Physically it comes mainly from gamma rays that lost a little energy by
scattering at small angles in the material around the crystal before they
entered it, and from events in which an electron escaped from the crystal:
both leave slightly less than the full energy. (A gamma ray that scatters once
in the crystal and leaves gives the Compton continuum, which ends well below
the peak.) The step is <b>background</b> and not part of the peak, which is
<code>gf3</code>&rsquo;s own reading -- the branch of <code>gf3</code>
that evaluates the background alone includes this term and nothing else
from the peak -- so it is excluded from the reported volume exactly as
the background line is.</p>

<h2>Why the shape options belong together</h2>
<p>A <b>step</b> and a <b>background line</b> are the same thing to a
fit that sees only the region around one peak: both raise the low side
and lower the high side. They can be told apart only when they are
fitted together, which is why the Step box is worth little unless <b>Fit
background</b> is ticked as well. With the background subtracted first,
the line was fitted to data that already contained the shelf, so the
line has taken most of it and the step has almost nothing left to
find.</p>
<p>A <b>tail</b> without a step is worse than either. The shelf is still
in the data and the tail is the only component that can reach it, so the
tail stretches to cover it -- and unlike the step, the tail <i>is</i>
counted in the volume. On a peak with a 3% step, fitting the tail alone
overstated the volume by about a third; adding the step brought it back
to within a fraction of a percent.</p>
<p>The three together -- <b>Left tail</b>, <b>Step</b>, <b>Fit
background</b> -- are the full Hypermet description, and they are what
brings a strong peak&rsquo;s reduced chi-squared near 1. They are off by
default because turning them on changes every reported volume.</p>
<p>The fit stops after 50 iterations, as TV's does. A hard fit -- a
strong peak with a long tail, say -- can still be short of its best
there, so a fit that reaches the limit is started once more from where
it stopped. If that run also reaches the limit with chi-squared still
falling, Fit Results and the export say so (<b>stopped at the iteration
limit</b>): the numbers may not be the best fit, and fixing a tail
parameter or narrowing the fit region usually helps.</p>

<h2>What a large reduced chi-squared means for a fit</h2>
<p>Roughly 1 is what a good fit gives, and a weak peak fitted here does
give it. A <i>strong</i> peak routinely gives tens or hundreds, and that
is not a failed fit. It is arithmetic: the reduced chi-squared compares
how far the model misses the data against how well the data are known,
and a peak with a million counts is known to about a tenth of a percent as a
whole, and to a few tenths of a percent in each channel near its top. No peak-shape model describes a real detector that well, so
the mismatch that a weak peak hides inside its own counting noise stands
out by tens of standard deviations in a strong one.</p>
<p>That is why the number rises with peak strength and not with anything
being wrong. The practical consequences are worth knowing: a large value
on a strong peak means the reported <i>uncertainties</i> are optimistic,
because they assume the model is right; and it means the shape options
above are worth turning on, since each one that is missing is part of
what the model is failing to describe.</p>
<p>What a large value on a <i>weak</i> peak means is different, and
worth looking at: with the counting noise large, only a real problem can
push the value up -- a fit region that includes a neighbouring peak that
was not marked, background regions sitting on structure rather than on
background, or a marked peak that is not there.</p>

<h2>What the tail parameters mean</h2>
<figure>
<img src="{tail_src}" alt="The tail effect">
<figcaption>Figure 2. The same peak with tail fraction r = 0 (pure
Gaussian) vs. r = 0.25 (a clearly visible low-energy tail).</figcaption>
</figure>
<table>
<tr><th>Parameter</th><th>Meaning</th></tr>
<tr><td>position</td><td>The peak's centroid channel (or keV, with
calibration active).</td></tr>
<tr><td>FWHM (&sigma;)</td><td>The Gaussian core's width. Peaks in the
same multiplet share one FWHM by default -- see Figure 4 -- unless you
turn on the Fit Parameters panel's "Independent widths" option. See
"Sigma and FWHM" below for exactly how FWHM relates to
&sigma;.</td></tr>
<tr><td>amplitude</td><td>The peak's height above background.</td></tr>
<tr><td>tail fraction (r)</td><td>The tail's share of the peak's <i>height</i>
at the centroid. r = 0 is a pure Gaussian. Its share of the
<i>volume</i> is larger and grows with &beta;/&sigma; -- see "Position,
volume, and uncertainties" below.</td></tr>
<tr><td>tail beta (&beta;)</td><td>How far the tail extends below the
peak position -- a larger &beta; stretches the tail further to lower
energy. Bounded to at most 20&times;&sigma; -- see below.</td></tr>
<tr><td>background slope / intercept</td><td>The straight line fixed by
the two background regions (Figure 1).</td></tr>
</table>
<p><b>Why &beta; is capped.</b> If you enable the left tail on a peak that
does not really have one, <i>r</i> settles at nearly zero -- and once it
does, the tail contributes nothing to the shape, so the fit has no way to
tell one &beta; from another. Left free, &beta; then drifts to whatever
value it happens to reach, which can be astronomically large. That does no
harm to the fitted curve, but the peak's <i>volume</i> includes the whole
tail integrated out to infinity, so it would be reported as an absurd
number -- billions of times the peak's real content -- while the fit
itself still looked healthy. Capping &beta; at 20&times;&sigma; keeps that
from happening. A real detector tail has &beta; of the order of &sigma;,
so the cap is far away from anything physical and does not affect a
genuine tail fit.</p>
<p>If &beta; is reported at exactly 20&times;&sigma;, read it as "there is
no tail here to measure" rather than as a measurement. Its uncertainty
will usually read "n/a" in that case, for the same reason -- see "When an
uncertainty reads n/a" below.</p>

<h2>Sigma and FWHM</h2>
<figure>
<img src="{sigma_fwhm_src}" alt="Sigma and FWHM">
<figcaption>Figure 3. The same Gaussian core, with &sigma; and the FWHM
(the width at half the peak's own maximum height) both marked -- FWHM
is always the wider of the two.</figcaption>
</figure>
<p>Every width this program reports -- FWHM, whether it came from a
fit or from Integration (see below) -- is derived from &sigma;, the
Gaussian core's own scale parameter, through one fixed conversion:</p>
<p style="text-align:center"><code>FWHM = 2&radic;(2&middot;ln2) &middot; &sigma; &asymp; 2.3548 &middot; &sigma;</code></p>
<p>The same constant (2.3548200450309493) applies everywhere in this
program a width is converted, and uncertainties convert the same way:
<code>FWHM_err = 2.3548 &middot; &sigma;_err</code>.</p>
<p>A free &sigma; is kept between 0.3 of a bin and the width of the fit
region. A fit whose width ends up on either limit has not measured a
width -- it collapsed onto a single channel or spread over the whole
region, which usually means the peak is too weak or the regions do not
match it -- and it is refused with that reason rather than reported. A
width you fix yourself is never limited.</p>

<h2>Multiplets</h2>
<figure>
<img src="{multiplet_src}" alt="Multiplet fit">
<figcaption>Figure 4. Three peaks fit together; two of them overlap
closely enough that fitting each independently wouldn't separate them
reliably, so all three share one FWHM (the default) as well as one
tail fraction and tail beta (never optional).</figcaption>
</figure>
<p>Mark more than one peak (<kbd>P</kbd>) within the same fit region and
SpectraTools fits them together as a multiplet: every peak gets its own
position and amplitude, and by default they all share one FWHM too --
turn on the Fit Parameters panel's "Independent widths" option to fit
each peak's width separately instead. Tail fraction and tail beta are
always shared across the multiplet; there's no equivalent option for
those. Sharing width (by default) is what makes it possible to separate
overlapping peaks that a single-peak fit couldn't
resolve.</p>

<h2>Position, volume, and uncertainties (fitting)</h2>
<p>Position and &sigma; are fit directly by the optimizer, alongside
amplitude and (if enabled) the tail parameters. Their uncertainties --
<code>position_err</code>, <code>sigma_err</code> -- come from the
diagonal of the fit's covariance matrix, the standard uncertainty
estimate for a nonlinear least-squares fit, together with what the
uncertainty of the two background regions does to each of them: the
program works out how far a parameter moves when either region's level
moves by its own error, and adds that in quadrature. It matters most for
the FWHM when the background regions are narrow. With <b>Fit background</b>
on, the covariance matrix holds all of it. FWHM's own uncertainty
follows the same conversion as FWHM itself (see "Sigma and FWHM"
above): <code>fwhm_err = 2.3548 &middot; sigma_err</code>.</p>
<p>A parameter checked "Fix" in the Fit Parameters panel (see the
HowTo page's "7. Performing a fit") is excluded from this
optimization entirely -- it's held at its Value cell's number rather
than fit, so its own uncertainty is reported as exactly zero instead
of coming from the covariance matrix.</p>
<p>The Fit Results panel's Volume column shows one number per peak: its
<b>net</b> volume -- the exact integral of that peak's fitted shape,
background excluded. Without a tail that is the familiar Gaussian
integral:</p>
<p style="text-align:center"><code>area = amplitude &middot; &sigma; &middot; &radic;(2&pi;)</code></p>
<p>and with a tail enabled the tail's own counts are included too, via
the closed-form integral of the full Hypermet shape:</p>
<p style="text-align:center"><code>area = amplitude &middot; [ (1&minus;r) &middot; &sigma;&radic;(2&pi;) + 2r&beta; / erfcx(y) ]</code></p>
<p>where <code>y = &sigma;/(&beta;&radic;2)</code> as elsewhere and
<code>erfcx</code> is the scaled complementary error function. Setting
r = 0 recovers the line above exactly, so untailed fits are unaffected.
The tail can hold a substantial share of a peak: for r = 0.3 with
&beta; = &sigma; it is about 40% of the volume, and for a long tail
(&beta; = 10&sigma;/3) about 59%.</p>
<p>The volume's uncertainty is propagated through the fit's full
covariance matrix, including the <i>correlations</i> between amplitude,
&sigma; and the tail parameters. That matters because amplitude and
&sigma; are strongly anti-correlated in a peak fit -- a wider peak with
a lower amplitude fits nearly as well -- so treating them as
independent overstates the uncertainty.</p>
<p>Hover over a row for the full breakdown: that same peak's <b>full</b>
volume --</p>
<p style="text-align:center"><code>full_area = area + (background_slope &middot; position + background_intercept) &middot; FWHM</code></p>
<p>-- net volume plus the background level at the peak's own center
(the straight line fixed by the two background regions, Figure 1),
times its FWHM. The background line carries its own uncertainty, since
both ends are averages of real counts. Moving either background region
moves both the net volume (the peak is fitted against what is left after
the line is subtracted) and the background under the peak, so
<code>full_area_err</code> adds those two effects of each region before
combining them with the fit's own uncertainty. The fit's part is worked out
for the whole expression at once, the uncertainty of the FWHM included: for a
weak peak on a high background, the background level times the FWHM's
uncertainty is most of it. See "How certain is the
background?" below.</p>
<p>Region-level full/net totals for the whole fit work the same way --
the region's full total is the sum of the raw, observed counts across
the whole fit region (not the fitted model curve), and its net total
sums just the peaks' own net volumes. Net volume is almost always the
number you actually want (for example, when computing activity or a
branching ratio).</p>
<p>The net total's <i>uncertainty</i> is propagated through the fit's
whole covariance matrix in one step, exactly as a single peak's volume
is. It is deliberately not the peaks' individual uncertainties added in
quadrature, because those are not independent of one another. In an
overlapping multiplet the amplitudes are strongly <i>anti</i>-correlated:
the data pins down how many counts the group holds far better than it
pins down how they divide between the peaks. So the total is better
determined than any one component, and adding in quadrature can overstate
it by a wide margin -- for a doublet one &sigma; apart, by a factor of
ten. Well-separated peaks and single-peak fits are unaffected.</p>
<p>A practical consequence worth knowing: the net total's uncertainty
barely changes as two peaks are moved closer together, even though each
individual peak's uncertainty grows quickly. That is real, not a
rounding artefact -- the blend is still the same number of counts.</p>

<h2>How the background is determined, and what <kbd>Ctrl+B</kbd> shows</h2>
<p>The background under a fit is a straight line, and it is fixed by the
two marked background regions alone. Each region's counts are averaged to
give one level, and the line is drawn through those two points -- it is
not a least-squares fit to the background channels, which is why its
uncertainty can be written down exactly (see "How certain is the
background?" below).</p>
<p><kbd>Ctrl+B</kbd> draws that line before you commit to anything. It
needs only the two background regions marked, not a fit region or peaks, so
it is the quickest way to check that your two regions actually
sit on background before spending a fit on them. Press it again to hide
the line. It is a preview only: nothing is fitted, computed or stored, and
the line disappears the moment the marks change.</p>
<p><b><kbd>Ctrl+B</kbd> is not affected by the "Fit background"
checkbox.</b> The preview shows the same line whether
that box is ticked or not. The checkbox changes what happens when you
<i>fit</i>, not what the preview draws -- so the preview tells you where
the background regions put the line, and nothing about which fitting mode
you are in.</p>
<p>The marks do change it. With a fit region marked but no peaks,
<kbd>Ctrl+I</kbd> is what would run, so the preview shows the line Integration
fits through every channel of both regions (see "How integration computes
gross, background, and net" below) instead of the two-point line.</p>

<h2>How certain is the background?</h2>
<p>The background under a fit is the straight line through the mean
level of each of the two marked background regions. Those means are
averages of real counts, so each has a counting uncertainty of its own,
and the line inherits it. Writing <code>t</code> for how far along you
are between the two regions' centres:</p>
<p style="text-align:center"><code>background(x) = (1&minus;t) &middot; level&#8321; + t &middot; level&#8322;</code></p>
<p style="text-align:center"><code>background_err(x) = &radic;[ (1&minus;t)&sup2; &middot; var(level&#8321;) + t&sup2; &middot; var(level&#8322;) ]</code></p>
<p>where <code>var(level)</code> is the variance of that region's mean
-- the summed counts divided by the channel count squared. The two
regions are separate stretches of spectrum, so there is no cross term
between them.</p>
<p>This is drawn as a faint shaded band around the dashed background
line. It is narrowest <i>between</i> the two background regions and
widens outward from there, which is worth watching: it shows directly
that a background <i>interpolated</i> between two regions is far better
determined than one <i>extrapolated</i> beyond them. If the band is wide
where your peak sits, place the two regions so that the peak lies between
them, near the middle of the narrow part, or widen them. Moving both closer by the same amount
does not change the band, but it does reduce the error from a background that
is not straight, which the band does not show.</p>
<p>Note that the narrowest point is between the regions rather than at
either one. Averaging two independent measurements beats either on its
own, so the line is best known somewhere in the middle: for two regions
whose means are known to &plusmn;2.1 and &plusmn;2.4 counts, the band
closes to about &plusmn;1.6 counts between them.</p>
<p>Widening a background region also tightens the band, since averaging
more channels measures the level more precisely -- but only while the
region stays on genuine background. A region stretched over the
shoulder of a neighbouring peak measures something that is not
background at all, and no amount of averaging fixes that.</p>

<h2>Fitting the background with the peaks</h2>
<p>By default the background is fixed <i>before</i> the peaks are fitted:
the line through the two regions is subtracted, and the peaks are then
fitted to what remains. That is what TV does, and it is fast and
predictable.</p>
<p>Treating the fixed line as exact claims information nobody has:
each of its two levels is an average of real counts. So after the peaks are fitted, the default fit works out how
far each peak's volume would move if either background region's level
moved by its own uncertainty (through the fit itself, to first order)
and adds that to the peak's uncertainty. The data cannot really
distinguish a slightly taller peak sitting on a slightly lower background
from the reverse, and this is how the default fit accounts for it.</p>
<p>Ticking <b>Fit background</b> in the Fit Parameters panel fits the
background's level and slope <i>together with</i> the peaks, as two more
free parameters. The marked background regions then only provide the
starting guess. Two things follow:</p>
<ul>
<li>How well the background is known comes from the whole fit region,
not only from the two marked regions, so the peak uncertainties change
somewhat; on a well-defined peak the two ways agree closely.</li>
<li>The background gets its own fitted uncertainty, and the shaded band
is computed from that instead of from the two regions.</li>
</ul>
<p>Mechanically, the difference is what the optimiser is handed. The
two-point line is computed either way -- it is what seeds the peak
amplitudes and widths in both modes, since those estimates want the
background out of the way whichever way it is later treated. What changes
is the target:</p>
<ul>
<li><b>Unticked</b>, the line is subtracted once and the optimiser is
fitted against the <i>residual</i>. The model contains only peaks; the
background has no free parameters and cannot move.</li>
<li><b>Ticked</b>, the optimiser is fitted against the <i>raw counts</i>,
and the model is peaks <i>plus</i> a line whose level and slope are two
more free parameters. The two-point line is demoted to their starting
guess.</li>
</ul>
<p>That is why the reported uncertainties differ: fitting a residual
treats the subtraction as exact during the fit, and the background
regions' own uncertainty is added afterwards, to first order, while
fitting the raw counts lets the data say how much of what it sees is peak
and how much is background.</p>
<p>It is not automatically the better choice. Two extra free parameters
cost two degrees of freedom, and on a short fit region the background
slope and the peak width start to describe the same thing, which can
make the fit less stable rather than more honest. Use it when the
background matters to your answer -- a weak peak on a steeply sloping
continuum -- and leave it off for a strong, well-isolated peak on a flat
background, where it buys nothing.</p>
<p>Rows for <b>Background level</b> and <b>Background slope</b> appear in
the Fit Parameters panel while it is on, and can be fixed like any other
parameter. "Level" is the height of the line at the middle of the fit
region, not at channel zero -- and that is a deliberate choice, not a
display convention. Fitting the level at channel zero would make it an
extrapolated number: for a peak near channel 3000 it is enormous and
almost perfectly anti-correlated with the slope, so the two parameters
stop being independently determinable and the fit becomes unstable for a
reason that has nothing to do with the data. Measuring the level at the
middle of the region removes that. The value you see is converted back to
an ordinary line before anything is drawn or reported.</p>

<h2>What you see on the plot after fitting</h2>
<p>A committed fit draws the same four things in both modes:</p>
<ul>
<li>The <b>dashed background line</b>, spanning from the start of the left
background region to the end of the right one -- so it is drawn across the
ground it was actually measured from, not just under the peak.</li>
<li>A <b>faint shaded band</b> around that line, its half-width being the
background's own uncertainty at each channel.</li>
<li>The <b>total model curve</b> -- background plus every peak.</li>
<li>Each <b>peak's own contribution</b>, and its position label.</li>
</ul>
<p>The band is drawn either way; what differs is where its width comes
from. Unticked, it comes from the counting statistics of the two region
means. Ticked, it comes from the fit's own covariance for the two
background parameters -- so the band you see is what the fit concluded
about the line, not what the two regions implied on their own.</p>
<p>That makes the ticked band <b>noticeably wider away from the fit
region</b>. On one worked example the unticked band ran from about
&plusmn;1.6 counts in the middle to &plusmn;2.7 at the far edge, while the
ticked one ran from &plusmn;1.9 to &plusmn;8.1 over the same span. Both
are narrowest near the middle of the fit region and flare outward; the
ticked one flares much harder, which is the fit being honest that it
constrained the line where the data is and not beyond it.</p>

<h2>ROOT files</h2>
<p>A ROOT file (<code>.root</code>) is not one spectrum -- it is a
directory tree that can hold dozens of named objects. <b>File &rarr; Open
ROOT File...</b> therefore asks twice: first for the file, then for what
to take out of it. Select one or more 1D histograms to load them as
spectra, or a single 2D histogram to open it as a matrix. The two cannot
be mixed in one go, because a matrix opens its own window while spectra
join the list.</p>
<p>Only 1D and 2D histograms are listed. Trees, graphs and
instrument-specific objects are left out rather than offered and then
refused.</p>
<p><b>Each histogram is shown against its own axis, as ROOT and HDTV
show it</b> -- a CoMPASS 1023-bin matrix reads 0-16383 ADC channels, not
0-1022 -- and the axis is a channel scale, never switched on as an
energy calibration. "Bins and channels" below explains the rule and what
follows from it.</p>
<p>Two things are refused rather than guessed at, because guessing would
produce numbers that look fine and are wrong: a histogram whose contents
are fractional (one that has been scaled or weighted, so its bins are no
longer counts), and one with non-uniform bin widths, which no linear
channel axis can express.</p>
<p>Reading is one-way. Nothing is written back to a ROOT file.</p>

<h2>Calibrating from fitted peaks</h2>
<p><b>Operations &rarr; Calibrate from Fitted Peaks...</b> lists every
peak you have already fitted. Type the known energy beside the ones you
can identify, leave the rest blank, and the calibration is fitted by
least squares through those points.</p>
<p>This is the more accurate way to calibrate. The channel positions come
from fitted centroids, so the calibration inherits the precision of the
fits rather than of your aim with a cursor -- and because the fits are
already there, identifying two known lines is all it takes.</p>
<p>Peak positions are always listed in <b>channels</b>, even when a
calibration is already active. You are assigning energies in order to
determine the calibration, so showing positions that an earlier
calibration had already converted would be circular.</p>
<p>The status bar reports the <b>worst residual</b> -- the largest
disagreement between an energy you typed and what the fitted calibration
predicts there. This is the number that says whether to believe the
result: a single mistyped energy, or a peak assigned to the wrong line,
shifts the whole fit while leaving the coefficients looking perfectly
reasonable. A residual much larger than your peaks' own position
uncertainties means one of the assignments is wrong.</p>
<p>Two assignments determine a line and three a quadratic. Supplying
exactly the minimum works but is an interpolation rather than a fit: it
passes through the points exactly and so cannot tell you anything about
how good it is. Assign more than the minimum whenever you can.</p>
<p>The <b>&plusmn; ch</b> column shows each centroid's own uncertainty,
straight from the fit that produced it, and the calibration is
<i>weighted</i> by it -- a peak the fit pinned down to a hundredth of a
channel counts for more than one it could only place to within a
channel, which is often the difference between a strong line and a weak
one in the same spectrum. Without that weighting the weakest peak you
assign would pull on the answer exactly as hard as the strongest. When a
source file is loaded, each line's own literature uncertainty (its
<code>dE</code>) is added to the weight in quadrature too, as in
"Reduced chi-squared" below, so a line quoted only to a keV does not tilt
the calibration away from lines known far better. That combined weight
depends on the slope, so the fit is repeated a few times until it
settles.</p>
<p>A peak whose position was held fixed, or that the fit could not
determine, shows a dash instead of a number. There is no usable weight
for such a peak, and rather than invent one the calibration falls back to
weighting every point equally.</p>
<p>When you assign more than the minimum, the status bar also reports the
fitted <b>slope and its uncertainty</b>. The slope is the coefficient
that matters for anything read far from the lines you assigned, so its
uncertainty is a direct statement of how far you can trust the
calibration away from your reference points. It comes from the peak
positions' own uncertainties (and the lines' literature uncertainties,
when a source file supplies them), and is enlarged (by &radic;&chi;&sup2;/&nu;)
when the points scatter more than those uncertainties allow, never
shrunk. So it is reported even at exactly the minimum number of points.
When the calibration falls back to weighting every point equally (above)
there are no uncertainties to start from, so it is estimated from the
scatter alone, which needs more than the minimum number of points.</p>

<h3>Assigning energies from a source file</h3>
<p>A <code>.sou</code> file describes one calibration nuclide's known
lines. Twelve come with the program, covering the common calibration
nuclides, so the first calibration needs no files of your own; the
<b>Load source...</b> dialog starts there and afterwards remembers
wherever you last took a source from.
It is plain text with no header: one line per gamma, four
whitespace-separated numbers each -- <b>energy in keV</b>, the
uncertainty on that energy, the <b>relative intensity</b>, and its
uncertainty. The intensity scale is per-file and not comparable between
files: most sources here normalise the strongest line to 10000, but not
all do. Only the energies are used for calibration; the other columns
are read and checked, but nothing is inferred from them.</p>
<p>Press <b>Load source...</b>, choose the file, then type the energies
of <b>two</b> peaks you recognise and press <b>Suggest remaining</b>.
The two anchors define a provisional straight line, that line predicts an
energy for every other fitted peak, and each blank row is offered the
source line nearest its prediction.</p>
<p>Two anchors are needed because of an ordering problem that has no way
around it: deciding which line a peak <i>is</i> requires a channel-to-
energy mapping, which is the very thing being determined. Your two
identifications break that circle. The suggestion line is always a
straight one even when the Quadratic box is ticked -- two points cannot
define a curve, and this line only has to be good enough to tell
neighbouring lines apart, not to be the final answer.</p>
<p>A suggestion is only offered when the nearest source line is
<b>unambiguously</b> nearest: closer than half the distance to the
next-nearest line. Where two lines compete for one peak, the row is left
blank rather than guessed. This rule has no tunable tolerance and scales
itself to the source -- a nuclide with two lines a megaelectronvolt apart
is matched freely, while a dense spectrum such as Eu-152 is matched only
where the answer is not in doubt. Two rules follow from the same
principle: a line already claimed by one of your anchors is never
suggested for a second peak, and when two peaks are both nearest to the
same line, neither receives it.</p>
<p>Suggested cells are tinted and carry a tooltip naming the file they
came from. They are ordinary editable cells -- correct one, clear one,
or add energies of your own -- and OK fits through exactly what the table
shows, never through a hidden list. Editing a suggestion makes it yours:
the tint disappears and it counts as an anchor if you press Suggest
again, which first clears every untouched suggestion so that a new round
is computed from your values alone and never from the previous round's
guesses.</p>
<p>Loading a <b>different source file</b> clears the untouched
suggestions too. Switching nuclide is what you do on realising the first
choice was wrong, and leaving those rows filled would let OK calibrate
against the source you had just rejected. Anything you typed or corrected
yourself stays -- it is your value, not a guess -- and the status line
reports how many guesses were dropped.</p>
<p>The suggestions are a labour-saving device, not an identification.
Check the <b>worst residual</b> afterwards exactly as you would for
energies typed by hand: an unambiguously nearest line can still be the
wrong line if the provisional anchors were themselves misidentified.</p>

<h3>How automatic calibration identifies the lines</h3>
<p><b>Operations &rarr; Automatic Calibration...</b> has to break the
same circle as Suggest -- deciding which line a peak is needs a
calibration, and the calibration needs the lines -- with no anchors
typed by anyone. It does so by trying them all. Two peaks paired with two
source lines fix a straight line exactly; every pairing of the ten
strongest peaks with the fifteen strongest lines is tried, each one
predicts an energy for every other fitted peak, and a peak whose
prediction lands on a real line within half a peak width counts as
explained. The pairing that explains the most peaks wins, ties broken by
the smaller residual. Only the strongest peaks and lines propose
pairings, because the anchors need only be right and a strong peak in a
calibration spectrum is far more likely to be a strong line of the
source than a contaminant; the checking then runs against every peak
and every line.</p>
<p>The width behind "within half a peak width" is not each peak's own
fitted width but the width expected at its channel, read off a robust
straight line through all the fitted widths. A fit component that has
run away to absorb background comes back ten times too wide, and judged
against its own width it was being matched to a line ten or twenty keV
away; judged against the trend it is set aside once it exceeds twice
the expected width, as is any component whose fitted area is
negative. The status line counts these separately from peaks that were
simply not identified.</p>
<p>The winner is <b>refused</b>, and the dialog opens unassigned with
the reason on show, when fewer than four peaks are explained; when
fewer than two peaks beyond the two anchors confirm it, since the
anchors fit exactly by construction and are evidence of nothing; when
another pairing with a gain differing by more than five percent
explains as many peaks, because the evidence then does not choose
between two genuinely different calibrations; or when fewer than three
of the five strongest peaks were identified, because the strongest
peaks of a calibration spectrum <i>are</i> the source's lines, and an
assignment that leaves most of them unexplained has found a coincidence
among the weak ones. The last two guards were each added after watching
the matcher produce a confident, self-consistent and entirely wrong
calibration without them.</p>
<p><b>The areas have to agree too.</b> For a correct assignment each
peak's area divided by its line's intensity is the detector's
efficiency at that energy times one constant for the whole spectrum,
and an HPGe efficiency curve is smooth -- a quadratic in log-log
follows both the turnover at low energy and the power-law fall above
it. For a wrong assignment the intensities belong to other lines and
the ratios scatter by orders of magnitude: on a real Eu-152 spectrum
the right pairing scatters about that curve by a factor of 1.3, and
shifting every line to its neighbour gives a factor of 5.7. So the
winner must also pass this test. It is refused if its areas scatter by
more than a factor of about 2.8; a tie between two pairings explaining
equally many peaks is broken by it; and a single point more than three
scatters off the curve is flagged as suspect and opens unticked -- a
wrong line, a misfitted area or an unresolved doublet, for you to judge
with it hollow on the plot.</p>
<p><b>Each peak is fitted alone.</b> Nearby peaks were at first fitted
together as one multiplet, and on a real Eu-152 spectrum that chained
the strongest line in it, 121.78 keV, to a broad Compton feature eight
channels away whose spurious width gave the group a 68-channel reach;
the four-peak fit produced nothing usable and the strongest line went
unassigned. Now a candidate wider than twice the width expected at its
channel is set aside before anything is fitted, and every other peak is
fitted on its own: a fit window of three widths either side that stops
halfway to any neighbour, and two background windows of one and a half
widths each, searched for outward from the peak on stretches that keep
clear of every other found peak -- broad features included -- and are
flat by a straight-line chi-squared, weighted with the spectrum's own
variance when it carries one. Only in a spectrum too crowded for
any such stretch within reach does the search relax to avoiding just
the neighbours large enough to bias the reading; a peak with no honest
background on both sides is skipped and counted rather than fitted
against something that is not one.</p>
<p>The peaks themselves come from a search on a lightly smoothed copy
of the counts: a candidate is anything standing more than the chosen
number of standard deviations above the continuum around it, measured
as its prominence divided by the square root of that continuum, so the
same sensitivity means the same thing in a weak spectrum and a strong
one. A spectrum that carries its own variance (a matrix cut, an
Add/Subtract result, an efficiency-corrected copy, or one scaled by
Multiply or Normalize) is divided
by the square root of that variance at the continuum instead, smoothed
the same way and floored as the fit floors it (one count in the
spectrum's own units, see "Why a cut's uncertainty is not &radic;N":
f&sup2; for a spectrum scaled by f), so a scaled
spectrum finds the peaks its counts do.
A peak too close to the end of the spectrum for a background window on
both sides is skipped rather than fitted against nothing.</p>

<h3>How the automatic refit chooses its background</h3>
<p>On OK, Automatic Calibration refits every ticked line it can see, and
the area of each refit is what CalEnEff and the efficiency fit receive.
Until 7.4.6 each line was fitted alone, against a straight line fixed
through two windows searched outward for a stretch clear of every found
peak. On a LaBr<sub>3</sub> Eu-152 spectrum, where no stretch near a peak
is flat, that put the windows of 867, 964 and 1408 keV 150-250 keV away,
a straight line through them missed the curved continuum under the peak,
and the areas were off by +9.6 %, &minus;10.3 % and &minus;14.3 %
against areas measured by hand under a local background. Now they are
within 2.1 %.</p>
<p><b>The group.</b> A line is fitted in one fit with the found
photopeaks that count as neighbours: broad features never count, and a peak
counts only when it is at least 5 % as prominent as the line (a weaker one
disturbs a window by less than the window's own noise, and is left to the
background). The window on each side is 1.5 found widths wide, its inner
edge 2.5 found widths beyond the centre of the outermost peak of the group
on that side, so it spans 2.5 to 4 found widths. When a counting
neighbour's keep-away zone (1.5 of its own found widths either side of its
centre) overlaps that window or lies between the window and the group, the neighbour
joins the group and the window moves out beyond it; at most 3 neighbours
join, both sides together. The fit region runs from the outer edge of the
left window to the outer edge of the right one, and the background is a
<b>floating straight line</b>: its two parameters are fitted with the
peaks (the same option as Fit background in the Fit Parameters panel),
starting from the windows. An isolated line is a group of one, with the
same windows. A source line the search found no peak for, but which lies
inside the fit region, is added at the position the calibration gives it,
with the width of the line being fitted, so that its counts are not taken
for the line's.</p>
<p><b>Widths.</b> A neighbour's width is free: it is only there to
take its own counts away, and an unresolved doublet (on the LaBr<sub>3</sub>
spectrum the peak found at 1464 keV is the La-138 1436 and 1468 keV pair)
would otherwise widen the line. The width of the line itself is free when it
is the most prominent peak of its group. Otherwise, when a neighbour more prominent than the line has a found
width within 25 % of the resolution trend (the absolute difference is
tested, so wider or narrower), the line's width is tied to that
neighbour's (the most prominent such one) times the ratio of the widths the
trend expects at the two positions, so that a weak line beside a strong one
gets a width along the trend: 867 keV is tied to 779 keV this way. A
neighbour off the trend by more than 25 % is not used as the source; when
there is none the line's width stays free.</p>
<p><b>Neighbours are context.</b> A neighbour fitted this way is marked
context on its peak. It is drawn and logged with the fit, is never an
efficiency point and does not change how a blended line's area is shared.
In an export a context peak is marked: <code>"context": true</code> in the
JSON Lines record, <code>yes</code> in the trailing <code>context</code>
column of the CSV, and a dagger beside the peak number in the LaTeX table.</p>
<p><b>The fallback chain.</b> The first step that gives a fit is used.
Step 1 is the group, with the pinned source lines above if there are any.
Step 2 is the group without those lines, tried only when there were some
and step 1 failed. Step 3 uses valley windows, which is tried when no group can be built
(more than 3 neighbours would join, or a window would leave the spectrum or
hold a channel that an efficiency correction set to zero) or when its fits
fail, first with the pinned source lines (if any) and then without them: on each side the window is 1 found width of the line wide,
centred on the lowest point of the smoothed spectrum between the line and
its nearest counting neighbour, and the line is fitted alone, so that the
tail of a neighbour beyond the valley goes into the floating background (a
side with no neighbour takes the ordinary window). Step 4 is the old
searched windows with the fixed line, exactly as before 7.4.6, so that no
line fitted then is skipped or failed now. A step 1 to 3 fit counts as failed when one of its group's peaks
is more than twice as wide as the found-width trend expects, has moved more
than one expected width from the peak it started on, or has no positive
area. A line is skipped, not fitted, when even step 4 finds no clear
background. After all the lines are fitted the width trend is recomputed from
the fitted widths, and a step 1 to 3 fit that is then judged a runaway is fitted again from the
next step of its own chain, at most three times over. A runaway at step 4,
or one with no further step that fits, is dropped and counted in the status
bar ("whose fit ran onto a neighbour or the background"), as before.</p>
<p><b>The suspicious background flag.</b> A refit is flagged when its
fitted width is more than 10 % off the trend through the fitted widths of the
lines whose width was free; when its reduced chi-squared is above 20; or when
it came from step 3 or 4 and the outer edge of a window lies farther than 5 fitted widths from the
outermost peak on its side. A flagged fit is <b>still exported</b>; the
status bar names the lines, as in
<i>2 fits with a suspicious background (121.8, 344.3 keV)</i>, and you
untick a point you disagree with. The reduced chi-squared limit is 20, not a
few: on the LaBr<sub>3</sub> Eu-152 spectrum the strong lines at 122, 344 and
1408 keV (0.6 to 4.3 million counts) give 43 to 128 from the line shape
alone, with areas within 0.9 % of hand fits. On a germanium Eu-152
spectrum 14 fits were flagged: 7 with a reduced chi-squared above 20 on a
strong line (121.8, 244.7, 344.3, 778.9, 964.1, 1085.8 and 1408.0 keV), 3
with one above 20 on a weak line (295.9, 564.0 and 688.7 keV), 3 from a
step 4 window more than 5 fitted widths out (488.7, 503.5 and 810.5 keV,
reduced chi-squared 1.1 to 3.5) and 1 for its width (1457.6 keV). Nine of
the ten chi-squared flags were already above 20 with the pre-7.4.6 fits,
which have the same line shape, and that shape has no tail: a flag on a
strong line there usually means the line shape, not the background. One
case is different: 1085.8 keV (reduced chi-squared 596) lies beside
the 1089.7 keV line, so look at its fit before you trust it.</p>
<p><b>What did not change.</b> The identification fits that Run makes in Automatic
Calibration, the gain matching and the peak fits of Align (all of them
<code>fit_one</code> callers) keep the windows searched outward,
unchanged: they use centroids and widths, not areas. The refit on OK
replaces the identification fits before anything is exported. A fit you make by hand and the Fit Parameters panel are unchanged
too.</p>

<h3>What the dialog remembers</h3>
<p>Assignments are stored per spectrum for the session. They are not
written to disk and do not travel with Save Fits. When the dialog
reopens, each row takes the stored energy whose channel is nearest,
provided it lies <b>within that peak&rsquo;s own FWHM</b>. A peak that
shifted by more than its width between fits is treated as a different
peak and opens blank. A peak whose FWHM the fit could not determine
falls back to a much narrower tolerance of one channel, so only a
centroid that barely moved is still treated as the same peak. Restoring
an energy onto the wrong peak would produce a calibration whose
coefficients and residuals both look reasonable while being wrong, which
is the failure this rule exists to prevent. No two rows can claim the
same stored assignment: the nearer one takes it.</p>

<h3>Reduced chi-squared, and when there is none</h3>
<p>The plot window divides each point&rsquo;s residual by that
point&rsquo;s energy uncertainty, squares and sums them, and divides by
n&minus;p. <i>p</i> is 2 for a line and 3 for a quadratic.</p>
<p>The uncertainty has <b>two parts, added in quadrature</b>. One is the
fitted centroid&rsquo;s own, converted from channels to keV through the
calibration&rsquo;s local slope dE/dch. The other is whatever the source
file states for the line itself, the <code>dE</code> column of a
<code>.sou</code> file. Both belong there: a line the literature quotes
to a whole keV cannot be held to the precision of a centroid measured to
a hundredth of a channel. An energy you typed by hand has no dE to
quote and contributes only the first part. The same two-part uncertainty
is what the calibration fit weights each point by.</p>
<p><b>The residual strip draws this same quantity as an error bar on
every point.</b> That is what makes the strip readable: a residual twice
its own bar is a real disagreement, while one well inside its bar is
only saying the centroid was measured loosely. Without the bars a
2-sigma outlier and a 0.2-sigma one are drawn identically.</p>
<p>It is reported as <b>undefined</b> in four cases, three of them
naming their reason. When any centroid uncertainty is unusable the
calibration was fitted <b>unweighted</b>, so the weights a chi-squared
would divide by are arbitrary and the value would look like a goodness
of fit while meaning nothing. When there are exactly as many points as
parameters there are <b>no degrees of freedom</b> and the fit passes
through them exactly. When a point sits on a quadratic&rsquo;s turning
point, dE/dch is zero there, so its channel uncertainty maps to no
energy uncertainty at all &mdash; and it is undefined only if the line
has no stated uncertainty either, since that one would still weigh the
point. The fourth case gives no reason at all: if the computed value
itself is not a finite number, a bare <b>undefined</b> is reported on
its own.</p>
<p><b>A large value does not mean the calibration failed.</b> It means
the straight line, or the parabola, describes the points less well than
the points are known. Centroids fitted on strong peaks are routinely
good to a hundredth of a channel, and no real detector&rsquo;s
channel-to-energy relation is exactly a polynomial at that precision, so
residuals of a tenth of a keV against uncertainties of a hundredth give
a reduced chi-squared in the hundreds while the calibration itself is
perfectly usable.</p>
<p>Judge it by the numbers that are in keV. The status bar reports the
<b>worst residual</b> when the calibration is applied, and the residual
strip shows the spread; those say whether the calibration is accurate
enough for what you are measuring. The reduced chi-squared answers a
narrower question &mdash; can the shape you chose describe the data
<i>within their own errors</i> &mdash; and at this precision the honest
answer is usually no.</p>
<p>The residual strip tells you which it is. Residuals that sweep
smoothly from one side of zero to the other and back are detector
non-linearity, and switching to the quadratic will absorb part of it.
Residuals that scatter with no pattern mean the fit is already as good
as the chosen shape allows, and a large chi-squared then reflects how
precisely the centroids were measured rather than anything wrong.</p>

<h3>The CalEnEff export</h3>
<p><b>Finish and save for CalEnEff...</b> writes seven
whitespace-separated columns with no header, all uncertainties
<b>absolute</b>: channel, its error, net area, its error, energy in keV,
relative intensity in percent, and its error.</p>
<p>The first four come from the fit and the last three from the source
file. <b>N is the net area</b>, background subtracted, because CalEnEff
computes efficiency as N divided by I: a gross area would fold the
background into the efficiency curve.</p>
<p><b>The area's error is widened where the fit is poor.</b> A fit's own
area error is counting statistics only. That is right when the peak shape
describes the peak, and optimistic when it does not -- which, on a peak of
hundreds of thousands of counts, it seldom does. So wherever a peak's fit
has &chi;&sup2;/&nu; above 1, the error written here is the fit's error
times &radic;(&chi;&sup2;/&nu;); at or below 1 it is left as it is, never
narrowed. It is the rule the Birge ratio applies to the efficiency band,
one level down, and the efficiency window fits with exactly these errors,
so this program and CalEnEff see the same data. Fit Results, the fit logs
and the reports keep the fit's own error.</p>
<p><b>A peak that holds two lines is split between them.</b> A line of the
source that no peak has been given, lying within a peak's own fitted width
of its centroid and nearer to it than to any other peak, is inside that
peak: unresolved, its counts are in the fitted area. The line the peak is
named for is then written with only its share, in proportion to the lines'
intensities, and the other lines' intensity uncertainty joins the area's
error. A line fitted as a peak of its own -- as an automatic calibration
does for a neighbour it finds no peak for -- is not counted this way: that
peak is nearer to it. The rule is the same whether the energies were
assigned by hand or by an automatic calibration, so reopening Calibrate
from Fitted Peaks after an automatic run writes the same numbers.</p>
<p>Source files carry intensities on no common scale, so the strongest
line in the loaded source is normalised to <b>100</b> and every other
line scaled by the same factor. Because efficiency is a ratio to I, a
constant factor rescales the whole curve without changing its shape, and
the relative uncertainties are unaffected.</p>
<p>Two things get a peak <b>skipped</b>, and the count is reported
either way. A peak whose energy you typed by hand has no intensity at
all, so there is nothing to divide by. And a peak whose net-area
uncertainty and intensity uncertainty are <i>both</i> zero would give an
efficiency with no uncertainty, which is the row CalEnEff itself
rejects; writing it with a made-up zero would quietly anchor the whole
curve. Either way the peak is left out rather than exported wrong.</p>
<p>The export <b>refuses outright</b>, naming the peak and the column, if
any value is not a finite number. A fit that failed can leave an area of
<code>nan</code>, and CalEnEff reads the file with a parser that turns
that text straight back into a number and computes with it.</p>

<h3>Reading the results columns</h3>
<p>The Fit Results panel shows <b>Position</b>, <b>Volume</b>,
<b>FWHM</b> and <b>chi^2</b>. Each column is sized to what is in it, so
none is padded while another is clipped.</p>
<p>All three numeric columns use the compact notation of nuclear data
tables, where the parenthesised digits are the uncertainty in the last
digits shown: <code>1332.49(12)</code> means 1332.49 with an
uncertainty of 0.12. A value with no usable uncertainty, such as a
position held fixed, is printed alone with no parentheses.</p>
<p><b>Position and FWHM are capped at two decimals.</b> Where the
uncertainty is too small to be written in them it is dropped rather
than shown as <code>(0)</code>, so a position known to better than
0.01 reads simply as <code>352.72</code>. Where it does fit, its digits
are read at that same place: <code>661.66(3)</code>. Volume is not
capped -- it counts events, where the uncertainty is routinely larger
than one and the parenthesised digits are the whole of it.</p>
<p>Neither the fit region nor a row number is a column. The region
has moved into the tooltip, along with the gross and net areas, and
hovering anywhere on a row shows it.</p>

<h2>Relative efficiency</h2>
<p>A detector does not record every gamma ray that reaches it, and how
often it does depends on energy. Dividing a peak's net area <b>N</b> by
its line's emission intensity <b>I</b> gives a number proportional to
that probability: <b>&epsilon; = N / I</b>. Collect one per matched peak
and a curve through them is the detector's efficiency against energy.</p>
<p>What makes it only a shape is that the missing factors are the same
for every line. An absolute efficiency would divide by the source activity
and the live time as well: <i>&epsilon; = N / (A &middot; T &middot; I)</i>.
Both are common to every point, so leaving them out rescales the whole
curve by one constant and changes nothing about its shape -- and their
uncertainties shift the curve bodily rather than distorting it. That is
why a relative calibration can be done from a source whose strength you do
not know.</p>

<p><b>This is a relative efficiency, not an absolute one.</b> Only the
shape is measured; the overall scale is arbitrary, and is fixed here by
normalising the curve to peak at 1. A spectrum corrected with it can be
compared line against line, but the corrected counts are not activities
and this is <b>not an activity calibration</b>. The absolute scale of a
corrected spectrum is arbitrary.</p>

<h3>Two models</h3>
<p>Both are fitted, always, and you choose which to apply.</p>
<p><b>KRF</b>, four parameters:
<i>&epsilon;(E) = (aE + b/E) &middot; exp(cE + d/E)</i>.</p>
<p>Its terms do recognisable physical work. <i>b/E</i> and <i>d/E</i>
dominate at low energy, where the photoelectric cross-section rises
steeply as the energy falls; <i>aE</i> and <i>cE</i> dominate at high
energy, where fewer gammas deposit their full energy in the crystal. Four
parameters are enough for an ordinary HPGe or NaI curve across a
calibration source's range.</p>
<p><b>Radware</b>, five free parameters, following Radford's EFFIT (v4.0,
<i>effit.c</i>). Two quadratics in the logarithm of energy, one anchored at
100 keV and one at 1000 keV, joined by a smooth minimum:</p>

<pre>  x = ln(E/100)                  y = ln(E/1000)

  f1 = a1 + a2&middot;x + C&middot;x&sup2;         (the low-energy branch)
  f2 = a4 + a5&middot;y + a6&middot;y&sup2;        (the high-energy branch)

  f  = min(f1, f2)    F = max(f1, f2)    r = f / F

  ln &epsilon;(E) = f &middot; (1 + r<sup>G</sup>)<sup>-1/G</sup></pre>

<p>Both branches are logarithms of the efficiency, on the scale the fit is
made at. The program tries several scales and keeps the best, because the
join needs the branches to be positive where they meet. There the last line is
a soft minimum: where one branch is far below the other, r is small (or
negative, and then taken as 0), the bracket is 1, and the result is just that
branch; where the two approach each other the bracket rounds the corner
between them. <b>G</b> controls how sharp that corner is. (With both branches
negative, r would be above 1 and the formula would give the larger one.)</p>

<p>Five free parameters, not seven: <b>C = 0</b> and <b>G = 15</b> are held
at Radford's own defaults, which is what makes the fit stable on ordinary
detector data. Note the consequence for the low-energy branch -- with C
fixed at zero, f1 is a straight line in x, so a1 and a2 are the only
description the fit has of the whole low-energy side.</p>
<p>Fitting two models that were derived independently is a check you
cannot get from one. Where they agree, the curve is well determined by
the data; where they separate, it is not, and the gap between them says
how much.</p>

<img src="{efficiency_models_src}" alt="KRF and Radware fitted to the same 23 Ra-226 points,
with the percentage difference between them underneath">

<p>Both curves above are fits to the same 23 Ra-226 lines, 186 to 2448 keV
(shaded). From about 230 keV to the last line they agree within about 3.5%,
mostly within 2%; just above the lowest line, near 200 keV, they differ by up
to 7%. Outside the range they part company, at 120 keV completely, and neither
is more right than the other there -- the data simply stopped.</p>

<h3>The Monte Carlo, and what number is reported</h3>
<p>The uncertainty comes from resampling rather than from a formula.
Each of <b>10,000</b> iterations draws every peak area and every
intensity from a Gaussian of its own uncertainty, refits both models,
and keeps the parameters. Draws that come out non-physical -- a
non-positive area or intensity -- are rejected and counted, and the
accepted and rejected counts are shown in the window and written into
the file headers. A band built on two hundred surviving samples means
something different from one built on nine thousand, and nothing else
would tell you which you are looking at.</p>
<p><b>The efficiency reported, applied and saved is the Monte Carlo
mean</b> at each energy -- the average of those ten thousand curves --
not the single best-fit curve. The best fit is still shown beside it
when you examine an energy, because the two differ and the size of the
difference is worth seeing. The band is the 15.87 / 84.13 percentiles
of the same family, Birge-scaled.</p>
<p>The fit-quality numbers in the summary -- chi-squared, ndf, Birge,
RMS -- describe the <i>best fit</i>, since that is what they are
statistics of.</p>

<h3>Where the uncertainties come from</h3>
<p>Each point carries its own error before any fitting happens. Both the
net area and the emission intensity are measured numbers, and they combine
in the ordinary way for a ratio:</p>

<pre>  &epsilon; = N / I        (&sigma;&epsilon; / &epsilon;)&sup2; = (&sigma;N / N)&sup2; + (&sigma;I / I)&sup2;</pre>

<p>The area error comes from your fit; the intensity error comes from the
source file. A line whose literature intensity is poorly known is a weak
constraint on the curve however well you fitted its peak, and the second
term is what says so.</p>

<p>Those errors are the weights in the fit, and they are also what the
Monte Carlo resamples. Each of the 10,000 draws moves every area and every
intensity independently within its own error, refits both models from
scratch, and keeps the parameters. The band is the 15.87 and 84.13
percentiles of that family of curves -- the same fractions that bound one
sigma of a Gaussian -- so it answers a question no single fit can: across
all the datasets the measurement could plausibly have produced, where did
the curve go?</p>

<p>The percentiles are then <b>Birge-scaled</b> about the curve: widened
when the points scatter about the fit by more than their stated errors
allow. What the Birge ratio is, how to judge whether yours is too high, and
what to do about it are covered in their own section below.</p>

<img src="{efficiency_band_src}" alt="The 1-sigma band on the same fit,
narrow across the measured range and flaring outside it, with the band
half-width plotted underneath as a percentage">

<p>The upper panel is that band on the same Ra-226 fit; the lower one is
its half-width as a percentage of the curve. The shape is the point. Across
the measured range the band is between about 0.1% (near 600 keV) and about 3%
to 3.5% (at the two ends); at 1.3 MeV it is about 1.5%. Beyond the lowest and highest
lines (dotted) it flares: about 6% at 120 keV, only 66 keV below the first
point, and about 8% at 3200 keV. The extrapolated curve looks perfectly ordinary; the band is the
only thing that says it is guesswork.</p>

<p>Two practical consequences. An efficiency read off outside the range of
your calibration lines is worth much less than one inside it, and the band
tells you how much less. And a band that is wide <i>inside</i> the range
means the points disagree with each other or with the model -- look at the
residual strip before trusting the curve.</p>

<p>The band is left blank at an energy where fewer than ten of the stored
curves are still finite. Far outside the fitted range most of them diverge,
and a percentile taken over the handful that happened not to would draw an
envelope indistinguishable from a well-determined one. The curve itself and
the examine panel have always been blank there for the same reason; the
band now agrees with them.</p>

<h3>The Birge ratio, and how to use it</h3>

<p>Every efficiency fit reports a <b>Birge ratio</b> beside its
&chi;&sup2; -- in the summary line under the plot in the efficiency window,
and in the header of both saved files:</p>

<pre>  B = &radic;( &chi;&sup2; / &nu; )        &nu; = number of points &minus; number of fitted parameters</pre>

<p>&nu; is the number of degrees of freedom: the number of calibration
lines minus four for KRF, minus five for Radware. The ratio is named after
R. T. Birge, who introduced it in 1932 to compare two estimates of the same
uncertainty: the <i>external</i> one, read from how far the points actually
scatter about the fitted curve, and the <i>internal</i> one, propagated from
the errors each point was given. When the stated errors are right the two
agree, and B comes out close to 1. When the points scatter by much more than
their errors allow, Birge's own reading was that something the errors do
not include -- a systematic effect -- is almost certainly present.</p>

<h4>How far from 1 is too far</h4>

<p><b>That depends on how many lines you have.</b> Even with perfect
errors, &chi;&sup2;/&nu; varies from one measurement to the next by about
&radic;(2/&nu;), so a B that is alarming with twenty lines means nothing
with five. The table gives the range B falls in 95% of the time when the
errors are exactly right:</p>

<table border="1" cellpadding="4" cellspacing="0">
<tr><th>&nu;</th><th>B falls within (95%)</th></tr>
<tr><td>3</td><td>0.27 &ndash; 1.77</td></tr>
<tr><td>4</td><td>0.35 &ndash; 1.67</td></tr>
<tr><td>5</td><td>0.41 &ndash; 1.60</td></tr>
<tr><td>10</td><td>0.57 &ndash; 1.43</td></tr>
<tr><td>15</td><td>0.65 &ndash; 1.35</td></tr>
<tr><td>20</td><td>0.69 &ndash; 1.31</td></tr>
<tr><td>30</td><td>0.75 &ndash; 1.25</td></tr>
</table>

<p>Two real cases show why the table matters. A 23-line Ra-226 calibration
(&nu; = 19 for KRF) gives B = 2.49 -- far outside 0.68&ndash;1.31. A
&chi;&sup2; that large would turn up by chance about three times in
10<sup>16</sup>, so something is genuinely wrong with the errors or the
model. A 9-line calibration fitted with Radware (&nu; = 4) gives B = 0.64,
which looks suspiciously good and is not: it sits comfortably inside
0.35&ndash;1.67, the ordinary spread for so few degrees of freedom. Read the
number against its own &nu;, never against 1 alone.</p>

<h4>What the program does with it</h4>

<p>The band is widened by B when B is above 1, and left alone when it is
not. This is the convention the Particle Data Group uses for combining
measurements: when &chi;&sup2;/&nu; is above 1 they scale the quoted error
up by exactly this factor, on the reasoning that a large &chi;&sup2; most
likely means at least one input error is underestimated and, not knowing
which, all are treated alike; when it is at or below 1 the errors are
accepted as they stand. Their scale factor S and this program's B are the
same quantity -- the PDG divides by N &minus; 1 because it averages a single
number, where a curve with p parameters divides by N &minus; p.</p>

<p><b>The scaling only ever widens</b>, and it never moves the curve
itself -- only its band. A ratio <i>below</i> 1 leaves the band at the Monte
Carlo percentiles rather than shrinking it, because a low ratio is a
statement about the inputs, not a measurement of the curve: at best it says
the errors fed in were overstated, and narrowing on that would report a
precision nothing measured. The ratio itself is still reported as measured
and is not floored at 1, since a value below the table's range is worth
knowing about.</p>

<h4>When B is too high</h4>

<p>Widening the band makes the uncertainty honest about the scatter, but it
spreads a problem that may belong to one line over the whole curve. Finding
the cause is better than scaling it. The <b>residual strip</b> under the
efficiency plot shows which kind of problem you have:</p>

<ul>
<li><b>One point far off, the rest well behaved.</b> Suspect that line: a
neighbour inflating its area, a peak assigned to the wrong energy, or a
line whose tabulated intensity is poorly known. A neighbour the source file
lists is already kept out of the area by an automatic calibration (see "12.
Automatic calibration" in the HowTo); one it does not list is not. The usual
culprit is the room: potassium-40's 1460.8 keV line, in the background of
almost every laboratory, lies 3.2 keV from Eu-152's 1457.6 keV and added 19%
to that line's area in one measurement. Subtract a spectrum of the room
taken without the source (<b>Operations &gt; Subtract Spectra...</b>, with
the factor set to the source measurement's live time divided by the
background's). If it cannot be fixed, untick it in the calibration window
-- a line left out of the energy calibration is left out of the efficiency
fit as well -- and refit.</li>
<li><b>The same lines off by the same amounts in every measurement.</b>
That is true-coincidence summing, not noise. A source whose decay emits
several gamma rays at once -- Ra-226, Eu-152, Co-60, Ba-133 -- measured close
to the detector often has two of them absorbed together. Counts then leave
the lines emitted in cascade with others and turn up in the line whose
energy is their sum: in Ra-226, the 1729.6 keV line (1120.3 + 609.3 keV)
comes out high and the 665.4 keV line, emitted in cascade with 609.3 keV,
low, each by tens of percent close to the detector. The deviations change
sign from line to line, so no curve can follow them -- switching models
barely changes B -- and widening the band by B does not cover them
either: on one Ra-226 measurement the band claimed a few percent where
summing had bent the shape of the curve by more than ten. Measure the
source further from the detector, where summing falls away, or use sources
that emit one line per decay. The energy calibration is not affected --
summing moves counts, not peak positions.</li>
<li><b>A smooth trend across the energy range.</b> The model cannot follow
the shape of your curve; try the other one. KRF struggles most where the
efficiency turns over at low energy: on an Eu-152 spectrum starting at
121.8 keV, Radware's B came out about a third lower than KRF's.</li>
<li><b>Scatter everywhere with no pattern.</b> The stated errors are too
small. Each point's area error already allows for how badly its own peak
was fitted -- it is widened by &radic;(&chi;&sup2;/&nu;) of the peak fit
wherever that exceeds 1, see "The CalEnEff export" -- so what remains is
an error no fit can see, such as a tabulated intensity that is further off
than the source file says.</li>
</ul>

<h4>When B is too low</h4>

<p>Only a ratio below the table's range means anything. It says the errors
are larger than the scatter supports -- often an uncertainty that is really
common to many lines, such as one normalisation shared by a whole source,
counted as if it were independent on each. The band is not narrowed for it,
for the reason above. Inside the range, a low B is chance and needs no
action.</p>

<h4>References</h4>

<ul>
<li>R. T. Birge, &ldquo;The Calculation of Errors by the Method of Least
Squares&rdquo;, <i>Phys. Rev.</i> <b>40</b>, 207 (1932),
doi:10.1103/PhysRev.40.207 -- the origin of the ratio, as a comparison of
external and internal errors.</li>
<li>K. Nakamura <i>et al.</i> (Particle Data Group), &ldquo;Review of
Particle Physics&rdquo;, <i>J. Phys. G</i> <b>37</b>, 075021 (2010),
Introduction, Sec. 5.2.2, &ldquo;Unconstrained averaging&rdquo;. -- the
scale factor S = &radic;(&chi;&sup2;/(N&minus;1)) and the rule of applying
it only when &chi;&sup2;/&nu; exceeds 1.</li>
</ul>

<h3>Why the correction stops below 50 keV</h3>
<p>Applying an efficiency divides each bin by the curve at that bin's
energy, and the fitted curve is only meaningful between the lowest and
highest calibration lines. Extrapolated below the lowest one it falls away
towards zero, so the division grows without limit: against a curve fitted
from 121.8 keV, a 0.5 keV/channel spectrum with a flat 1000 counts comes
out at about 5.7&times;10<sup>96</sup> in the second channel. One bin like
that fixes the vertical scale and hides everything else.</p>

<p>So every bin below <b>50 keV</b> is set to zero, whatever the curve says
there. The threshold is an energy rather than a number of channels because
how far the blow-up reaches depends on the energies the curve is asked
about, not on channel numbers: the same 50 keV covers 25 channels at
2 keV/channel, 10 at 5, and 5 at 10. A spectrum whose first channel already
lies above 50 keV loses nothing.</p>

<p>Those zeroed bins are <b>not a measurement</b> of a detector with no
low-energy response. They are the range where this calibration has nothing
to say, and a corrected spectrum should be read as starting at 50 keV.</p>

<h3>The two files</h3>
<p>Saving writes two, and both carry both curves so the file is a
complete record of the calibration rather than of one choice within
it:</p>
<p>Per peak, one row per calibration peak:
<b>E &nbsp; dE &nbsp; eff_krf &nbsp; deff_krf &nbsp; eff_rw &nbsp;
deff_rw</b></p>
<p>Per bin, one row per channel:
<b>E &nbsp; eff_krf &nbsp; deff_krf &nbsp; eff_rw &nbsp; deff_rw</b></p>
<p>Neither stores a channel column. The energy calibration is available
wherever these files are read, so a channel column would be a copy of
something already derivable -- and one that goes stale the moment the
calibration changes. The per-bin file has no <b>dE</b> either: a point
sampled off a curve has no energy uncertainty, and a column of zeros
would be a meaningless number written to disk.</p>
<p>Above 2,048 rows the per-bin curves are interpolated from that many
knots rather than evaluated at every channel, and every interval between
knots is checked against the exact curve: any that misses by more than one
part in 100,000 is evaluated exactly at every channel it covers. The
header records this. Evaluating every channel exactly would take a minute
and a half; the check keeps a save to a few seconds while holding the
whole file within that bound.</p>

<p>Files saved before version 6.1.1 were interpolated without the check,
and it mattered. The Radware curve can fall off a cliff at the lowest
calibration line -- on one reference set it drops from 1.0 to 0.03 within
3 keV -- and interpolating straight across that put values up to several
times too large into the few rows beside the lowest line. The KRF curve
has no such cliff and was within a few parts in 10,000. If you keep an
older per-bin file and use Radware, save the efficiency again.</p>

<h3>Applying it to a spectrum</h3>
<p>Each bin's counts are divided by the efficiency at that bin's energy,
producing a new spectrum shown beside the original. The original is
never modified.</p>
<p>The curve is extrapolated outside the range it was fitted over,
without restriction. Both models can run away out there, so there is a
rule for what cannot be used: <b>a bin is corrected only where the
efficiency is finite and greater than zero</b>, and is set to zero
otherwise. The count of zeroed bins is reported. Writing the rule that
way rather than as "efficiency at or below zero" matters, because the
two models fail differently at, say, a negative energy from a
calibration offset -- KRF stays finite and goes negative, Radware
returns a NaN -- and a NaN left in a spectrum spreads into everything
that touches it afterwards.</p>
<p>The spectrum's own variance is divided by the efficiency squared, so
that stored uncertainties still match the corrected counts. The
efficiency's <i>own</i> uncertainty -- the <b>deff</b> columns -- is
deliberately not propagated into the correction; only the efficiency
value is used.</p>

<h2>Saving and reloading your work</h2>
<p>The steps are on the HowTo page, under "10. Saving and reloading fits" and
"1. Loading a spectrum". This is why they work as they do.</p>
<p><b>Restored or fitted again.</b> A fits file holds both the numbers as they
were reported and the marks they came from. Restoring the numbers shows
exactly what was reported. Fitting again from the marks uses the method of the
current version: v4.0.0 changed how peak areas and their uncertainties are
computed, so a fit saved before it will not agree with one made today.</p>
<p><b>A spectrum binned differently.</b> The saved numbers are per bin of the
binning they were made on, so on a spectrum binned differently they would be
wrong. There the fits can only be made again, from marks placed on the same
detector channels.</p>
<p><b>Another spectrum's fits.</b> Comparing one run's fits against
another's is a normal thing to want, so it is allowed. You are told, because
the marks land wherever those channel numbers fall in the spectrum you are
looking at.</p>
<p><b>Older files.</b> Every file records the schema version it was written
with, and the program keeps a reader for each one, so files written by older
versions keep opening.</p>
<p><b>Reloading.</b> Reload Spectrum is meant for watching a measurement that
is still running, so fits and marks stay. They are anchored to bin numbers,
though: if the length or the binning changes (the file has grown, or the
spectrum had been rebinned), those may no longer point at the same thing,
and the fits and marks are cleared. The same happens after Align, Multiply or
Normalize: the file still has the counts from before, and a position or an area
fitted on the changed ones is not theirs. A spectrum the program made, such as a
sum, a matrix cut or sorted singles, was never read from a file, so there is
nothing to re-read.</p>

<h2>Exporting results</h2>
<p>The HowTo page's "9. Saving and exporting fit results" gives the steps and
the three formats (<code>.txt</code>, <code>.csv</code> and
<code>.tex</code>). Two of the choices need a reason. In <code>.csv</code> an
uncertainty the fit could not determine is an empty cell rather than the text
"n/a", so a spreadsheet still treats the column as numbers. With a
calibration active, positions and widths are exported in keV, but areas
are not. Areas are never converted: they are counts, and counts have no
energy equivalent.</p>

<h2>Why peaks in one fit share a width</h2>
<p>Every peak in a single fit is fitted with <i>one</i> width by
default. That is TV's behaviour, and it is deliberate: peaks close
enough in energy to be fitted together came from the same detector at
essentially the same resolution, so their widths genuinely should agree.
Tying them together also stabilises the fit, because a width is what a
multiplet is worst at determining -- given a blended hump, a fit with
free widths can trade width against amplitude between neighbours almost
without penalty.</p>
<p>Tick <b>Independent widths</b> when you have reason to expect
genuinely different widths -- a doublet where one component is a sum
peak, say, or peaks far enough apart that detector resolution really has
changed between them. Expect larger uncertainties on all of them, since
each width is then determined by its own peak alone.</p>

<h2>When an uncertainty reads "n/a"</h2>
<p>Occasionally a fit succeeds but one of its numbers is shown as
<code>&plusmn; n/a</code> in the Fit Results panel, in a row's tooltip,
or in an exported report. That is not a formatting glitch and not a
failed fit: it means the data did not constrain that particular
parameter, so no honest uncertainty can be quoted for it. The
<i>value</i> beside it is still the fitted result; only its error bar is
unknown.</p>
<p>The usual cause is the <b>left tail</b> on a peak that doesn't really
have one. With nothing in the data pulling the tail fraction away from
zero, the optimizer drives it to zero -- and once the tail contributes
nothing, the tail's decay length can take any value at all without
changing the fitted curve. It is genuinely undetermined, and the fit
says so rather than inventing a number. If you see this on the tail
parameters, the fit itself is fine; unchecking <b>Left tail</b> and
re-fitting removes them from the fit entirely.</p>
<p>Earlier versions rejected the whole fit in this situation, discarding
a perfectly good position, width and volume because a tail parameter
could not be pinned down. The fit is now reported, with "n/a" marking
only what is actually unknown. In an exported text report the same
quantity reads <code>&plusmn; n/a</code>; in the automatic
<code>_fits.jsonl</code> log it is written as JSON <code>null</code>, so
the file stays valid for other tools.</p>
<p>A fit is still refused outright when the <i>peaks themselves</i>
cannot be separated -- two peaks marked at (or very near) the same
position, for instance, where any split of the counts between them fits
the data equally well. There the message names the peaks concerned, and
the fix is to re-mark them: remove the duplicate, or widen the fit
region so the peaks are genuinely resolvable.</p>

<h2>Integration vs. fitting</h2>
<p><kbd>Ctrl+I</kbd> (Integrate) computes a full/background/net split
directly from the data in the marked regions -- centroid, FWHM,
skewness, and area for each -- without fitting a peak shape at all. It
still reports into the same Volume column as a committed fit, but its
own hover tooltip labels the split "Gross"/"Background"/"Net" rather
than "full"/"net" -- the same background-included-vs-excluded idea as
above, just worded differently between the two features. Integration is
faster, doesn't depend on an optimizer converging, and works on peaks
too irregular or blended to fit cleanly. The trade-off is that it can't
separate overlapping peaks the way a multiplet fit can, and it reports
one combined result for the whole region rather than per-peak
parameters.</p>

<h2>How integration computes gross, background, and net</h2>
<figure>
<img src="{integration_bg_src}" alt="Integration with and without background">
<figcaption>Figure 5. The same peak integrated two ways: with two
background regions marked (left -- background line drawn, net shaded
separately from gross) and with only a fit region marked (right --
gross only, no subtraction).</figcaption>
</figure>
<p>Integration works directly on the raw counts in the marked fit
region -- channel positions <code>x</code> and their counts
<code>y</code> -- with no peak shape fit at all. Area, centroid, and
width all come from the same three statistical moments of that data:</p>
<p style="text-align:center"><code>area = &Sigma;y</code> &nbsp;&nbsp;
<code>centroid = &Sigma;(x&middot;y) / &Sigma;y</code> &nbsp;&nbsp;
<code>&sigma;&sup2; = &Sigma;((x&minus;centroid)&sup2;&middot;y) / &Sigma;y</code></p>
<p>Centroid is the count-weighted mean channel (the first moment).
&sigma; comes from the second moment -- the spread of counts around the
centroid -- and converts to FWHM exactly as in "Sigma and FWHM" above.
Skewness (a third moment) measures asymmetry the same way. Every one of
these carries its own uncertainty, propagated from the counting
statistics of each individual channel.</p>
<p>For a spectrum read from a file those statistics are Poisson -- a
channel holding <i>N</i> counts has variance <i>N</i>. A spectrum this
program <i>derived</i> is different: its variance need not equal its
counts. In a background-subtracted cut or a difference it is larger, and in a
sum with a factor below 1 it is smaller (see "Why a cut's
uncertainty is not &radic;N" below), and Integration uses that real
variance instead. This is also why such a spectrum can be integrated
even where its counts have gone negative, while a file-backed one
cannot -- there is no Poisson variance to read off a negative count, but
a propagated one is perfectly well defined.</p>
<p>This <b>gross</b> layer -- the raw, un-subtracted data -- is always
computed, and is all <kbd>Ctrl+I</kbd> reports when no background
regions are marked. When two background regions are marked instead, a
straight line is fitted through every channel of both of them, weighted
by each channel's statistical variance, and the line's level in each
channel of the fit region, summed, is the <b>background</b> layer's own
area; the same moment formulas, applied to those levels, give its
centroid, FWHM, and skewness too. The <b>net</b> layer is gross minus background
at every step -- net area, and a centroid/FWHM/skewness computed from
the background-subtracted counts -- with the two layers' uncertainties
combined accordingly. The background area's variance comes from the
fitted line's own uncertainty (level and slope, with their correlation),
summed over the fit region as a whole rather than channel by channel,
since every channel's level comes from the same two numbers.</p>
<p>TV, and SpectraTools before 7.4.0, pooled a <i>flat</i> density
across both regions (total background counts over total background
channels). On a sloping background that is right only when the background
channels, taken together, are centred on the fit region, as with two equally
wide regions at equal distances from it: with one region of 5 channels and the other of
20 on a slope of 1% per channel, the net area came out 25% wrong. The
fitted line has no such dependence, and on a flat background it agrees
closely with the pooled density. (Before 7.1.0 the flat density's
variance was also scaled by <i>n</i> rather than <i>n</i>&sup2;, which
made the net-area error too small; the line's summed uncertainty
includes that correlation by construction.)</p>
<p>The centroid, FWHM and skewness errors use the same rule: the line is one
measurement for all channels, not one per channel. And since
&sigma; = &radic;M<sub>2</sub>, the error of &sigma; is that of M<sub>2</sub>
divided by <i>2</i>&sigma;. TV, and SpectraTools before 7.5.0, leave the 2
out, so Integration's FWHM errors from earlier versions are about twice too
large.</p>

<h2>Calibration</h2>
<figure>
<img src="{calibration_src}" alt="Calibration curve">
<figcaption>Figure 6. Linear vs. quadratic calibration through the same
points (simulated). The detector departs from a straight line by a few tenths
of a keV: the two curves cannot be told apart above, but the residuals below
show it. The linear ones sweep from one side of zero to the other and back, far
outside their error bars, and the quadratic term removes the sweep.</figcaption>
</figure>
<p>Calibration converts channel numbers to energy: linear
(<i>E = a + b&middot;channel</i>) or quadratic
(<i>E = a + b&middot;channel + c&middot;channel<sup>2</sup></i>). Once
active, every displayed position and FWHM converts through it
automatically -- FWHM (a width, not a position) scales by the
calibration's local derivative evaluated at the peak's own position,
since a width has no location on the calibration curve of its own.
Uncertainties propagate through the same derivative. A position's
uncertainty also includes the calibration's own uncertainty at that
channel when the calibration was fitted here; one typed in or read from
a file carries no such information, and then only the position's own
uncertainty counts.</p>
<p>The calibration is a function of the detector <i>channel</i>, not of
a histogram's bin number (see "Bins and channels" below). That is why
one calibration serves a 16k spectrum and a coarsely binned matrix cut
of the same detector, and why rebinning a spectrum or a matrix cut leaves
the calibration alone.</p>

<h2>2D matrices, projections, and cuts</h2>
<figure>
<img src="{matrix_src}" alt="2D matrix, X projection with a gate, and the gated spectrum">
<figcaption>Figure 7. A simulated coincidence matrix (left), its full X
projection (top right) with a cut region (orange) and a background region
(purple) marked, and the gated spectrum on the Y axis (bottom right). E1 and E2
are one cascade. The projection shows every line; the cut on E1 shows its
partner E2. E3 is not in coincidence with E1. It appears in the cut (grey)
because its own partner's Compton continuum lies under E1, and subtracting the
background region (blue) removes it. The small grey peak at E1 itself goes the
same way: it comes from E2's Compton continuum under the gate. The continuum
left below E2 is not a failed subtraction: it is E2's own Compton continuum, in
true coincidence with E1.</figcaption>
</figure>
<p>A <b>2D coincidence matrix</b> (<b>File &gt; Open Matrix...</b>, see
the HowTo page's "15. Matrix analysis") records pairs of gamma rays
detected close together in time -- typically one in each of two
detectors watching the same source. Each coincident pair increments one
cell of the matrix; X and Y are the two detectors' own channel axes, so
a cell's (X, Y) position records which channel each detector saw for that
event.</p>
<p>Two gamma rays of one cascade, with energies E<sub>1</sub> and
E<sub>2</sub>, build up a <b>peak</b> in the matrix: a spot at
(E<sub>1</sub>, E<sub>2</sub>), and another at (E<sub>2</sub>,
E<sub>1</sub>) from the decays where each detector caught the other
gamma ray. Often one of the two is fully absorbed and the other only
scatters and leaves part of its energy, so a horizontal and a vertical
<b>ridge</b> run from each spot towards low energy. A diagonal band is not
a cascade. Along x + y = constant (in energy) it comes from one gamma ray
that scattered from one detector into the other, sharing its energy
between them. Unrelated gamma rays that arrived together by chance spread
over the whole matrix, with ridges of their own at the strong
lines.</p>
<p>A <b>projection</b> collapses the matrix into an ordinary 1D
spectrum by summing counts along one axis: the X projection sums each
column over its full Y range, and the Y projection sums each row over
its full X range. The matrix panel computes both projections up front
when a matrix is opened, and lets you pick which one to work on.</p>
<p>A <b>cut</b> -- called a <b>gate</b> in the wider gamma-gamma
coincidence literature -- restricts that sum to a narrow band on one
axis instead of its full range (hold <kbd>C</kbd> and click twice to
mark it). Summing only the rows or columns inside that band, instead of
all of them, shows the distribution on the <i>other</i> axis among
events specifically correlated with the gated band. This is how
gamma-gamma coincidence spectroscopy isolates one decay cascade out of
a whole matrix: gate on one member of the cascade, and the resulting
spectrum comes out enriched in the other member(s), with unrelated
gamma rays suppressed.</p>
<p>A cut region holds more than the line you gate on. Under that peak lies
a continuum, mostly the Compton continuum of higher-energy gamma rays, and
its events are in true coincidence with <i>other</i> lines, which then
show up in the cut. To remove them, mark one or more background regions
beside the peak on the same axis (hold <kbd>G</kbd>) and press "Activate
Cut". The background regions' counts are pooled, scaled by the ratio of
the cut region's width to the total background width, and subtracted
channel by channel from the cut (see "How the cut's background is
weighted" below). With no background region nothing is subtracted. The
result can go negative where the scaled background outweighs the gated
counts -- expected, not an error.</p>
<p>Random coincidences are a separate matter. They are removed by the
prompt and random time windows when the matrix is sorted -- see "Random
subtraction in a sorted γγ matrix" below -- and a gate's background
regions do not replace that.</p>

<h2>Bins and channels</h2>
<p>A <b>channel</b> is a value on the detector's own scale -- the ADC
number the digitizer gives a pulse, 0-16383 in the CoMPASS files this
was built against. A <b>bin</b> is one cell of a histogram: a counter that
collects every event falling in some range of channels. In most
spectra the two coincide -- the 16k CoMPASS energy spectra keep one bin
per channel, so bin 2755 holds exactly the pulses at ADC 2755. A
CoMPASS energy-energy matrix does not: it spans the same 0-16383 range
with 1023 bins, so each bin collects about 16 channels.</p>
<p>A ROOT file records where each bin lies on the channel scale, and
SpectraTools follows the convention ROOT's browser and HDTV use: a
histogram is shown against that scale, not against its bin numbers.
Every spectrum and every matrix axis carries the rule</p>
<p style="text-align:center"><i>channel = offset + width &middot; bin</i></p>
<p>read from the histogram's bin edges -- for the CoMPASS matrix about
8.0 + 16.015 &middot; bin. Everything you read or type goes through it:
the plot axis, the cursor readout, cut, background and fit marks, Go To,
fitted positions and widths, the Fit Results and Fit Parameters panels,
reports and the fit log, Calibrate from Fitted Peaks, the automatic
calibration and the efficiency correction. A cut keeps the channel scale
of the axis it lies along, so it overlays the 16k spectrum of the same
detector peak on peak.</p>
<p>What stays in bins is the counting. A fit or integration runs on the
histogram's real bins, because those are what was measured; only its
results are converted. Areas and their uncertainties are therefore
unchanged -- measured over 400 simulated lines, a coarse cut recovers
the area to 0.02%. On a Co-60 run the 1332 keV line fitted at
2754.7 &plusmn; 0.9 in a 1k cut against 2755.0 &plusmn; 0.4 in the 16k
spectrum.</p>
<p><b>Where a bin sits.</b> The digitizer writes whole numbers, and a
bin's channel is the mean of the whole numbers it collects. A bin
[<i>n</i>, <i>n</i>+1] of a spectrum binned one per channel holds only
<i>n</i>, so it is channel <i>n</i> -- as SpectraTools has always read
it. A CoMPASS matrix bin is 16.015 channels wide with edges that fall
between whole numbers, so the numbers inside it average its centre.
(Version 6.3.0 used "centre less a half" for every axis, which put every
position on a 1k cut half a channel low; 6.3.1 corrects it.) The heatmap
spans 0-16383, exactly as ROOT shows it.</p>
<p><b>Two limits of coarse bins, and how big they are.</b> Both come from
the binning itself, so ROOT and HDTV share them.</p>
<ul>
<li><b>Peak positions carry a small systematic.</b> A 16.015-wide bin
holds 16 or 17 whole numbers, so their mean wobbles up to half a channel
either side of the straight line the axis follows. Over many simulated
lines this averages out, but a single line can sit 0.27 channels off (RMS;
0.46 at most). It only matters when the statistical error is smaller
than that -- above roughly 10<sup>5</sup> counts in the peak. For the most
precise positions, and for calibrating, use the 16k spectrum.</li>
<li><b>Widths come out a little wider.</b> A peak sampled every 16
channels is smeared by the bin. Measured against the same line in the
16k spectrum, the FWHM on a 1k cut is about 3% wider when the peak's
sigma spans 1.25-2.5 bins, 6% at 0.75-1.25 bins and 14% below that --
slightly more than Sheppard's correction (bin width squared over 12)
alone predicts. Positions and areas are not biased by it.</li>
</ul>
<p>Consequences worth knowing. Spectra binned differently -- a 1k cut and a
16k spectrum -- cannot be added or subtracted, because their bins do not
line up. <b>Rebin</b> on a coarse spectrum widens its bins on the same
channel scale and leaves the calibration alone. <b>Save Spectrum</b>
writes counts only, so a saved cut or rebinned spectrum reopens at one
channel per bin, and the calibration that was right for it no longer is; the
save says so and gives the axis that is lost. A ROOT
axis is a channel scale, not an energy calibration, so it is never
switched on as one; a histogram already binned in keV shows keV numbers as
its channels. For bins narrower than one unit -- the usual keV case, where
the whole-number rule above has nothing to average -- a bin's channel is
its centre less a half, so a linear calibration a = 0.5, b = 1 labels such
an axis in keV exactly. A TV <b>.mtx</b> or CoMPASS <b>.json</b> matrix records no
bin width, so it is shown one bin per channel. A compressed or rebinned
<b>.json</b> written by Sort List-Mode γγ Data records the factor
<i>f</i> of each axis, and its bin <i>b</i> is channel
<i>f</i>&middot;<i>b</i> + (<i>f</i> &minus; 1)/2, the mean of the
<i>f</i> ADC channels it sums. The matrix panel's <b>Rebin...</b> follows
the same rule on any axis: summing <i>f</i> bins of width <i>w</i> gives
bins of width <i>w</i>&middot;<i>f</i> at the mean channel of the bins
they hold, so a peak keeps its channel.</p>

<h2>How the cut's background is weighted</h2>
<p>Written out, activating a cut computes, for every channel of the
<i>other</i> axis:</p>
<p style="text-align:center"><code>net[ch] = cut[ch] &minus; (N<sub>cut</sub> / N<sub>bg</sub>) &middot; &Sigma;bg[ch]</code></p>
<p>where <code>cut[ch]</code> is the raw sum over the gated band,
<code>&Sigma;bg[ch]</code> is the raw sum over every background band
pooled together, and the <b>N</b> terms are how many channels each of
those actually contributed. This is <b>gate-width weighting</b>: the
background bands are almost never the same width as the cut, so their
pooled counts have to be rescaled to the cut's own width before they can
be subtracted. Two background bands of 10 channels each stand in for 20
channels' worth of background; if the cut is 40 channels wide, that
pooled background is multiplied by 40/20 = 2 before subtraction.</p>
<p>Because it is a ratio of widths rather than an average, adding more
background regions does not weaken the subtraction -- it improves its
statistics, since a wider total background is measured from more counts
and the ratio compensates for the width exactly. Channels are counted
inclusively: a band marked from channel 100 to 150 is 51 channels, not
50.</p>
<p><b>Both halves of the ratio count the same channels.</b> A band
hanging over the edge of the matrix contributes only the part that is
really there -- to its counts <i>and</i> to <code>N<sub>bg</sub></code>
alike -- so the ratio still describes background per channel and the
subtraction stays correct. A band marked <i>completely</i> outside the
matrix contributes nothing at all, and if every background band is
outside then no subtraction is performed. Marking bands well inside the
data is still the clearer thing to do, but doing otherwise no longer
quietly weakens the result.</p>
<p><b>Overlapping bands are counted once.</b> If two background bands
overlap -- easily done by marking a wide one and then a narrower one
inside it -- the shared channels are summed once and counted once, rather
than being given double weight in the background estimate.</p>
<p>For background bands that sit fully inside the matrix and do not
overlap each other, this reproduces TV's own cut exactly, verified
against TV's source across a wide range of marked regions. The two
differences are the ones just described, and both are deliberate. TV
takes the ratio from where you marked rather than from what was summed,
so an overhanging band under-subtracts there; and TV counts overlapping
channels twice. The rule used here comes from HDTV, TV's ROOT-based
successor, which normalises by the channels actually summed and merges
overlapping bands before using them.</p>

<h2>Gating on more than one peak</h2>
<p>You can mark more than one cut region. Every marked gate is summed
into the one cut spectrum, and the channel count used to weight the
background (<code>N<sub>cut</sub></code> above) totals across all of
them, so the subtraction stays correct however many you use.</p>
<p>This is what you want when a cascade has several members you trust:
gating on two or three of them at once collects the coincidences from
all of them, which builds statistics faster than gating on one. It is
only worthwhile while every gate really is the same cascade -- a gate
placed on a contaminant adds that contaminant's coincidences to the
result along with everything else.</p>
<p>Overlapping gates are counted once, not twice, so a channel covered
by two of them contributes what it actually holds.</p>

<h2>Why a cut's uncertainty is not &radic;N</h2>
<p>A spectrum read from a file is a set of Poisson counts: a channel
holding <i>N</i> counts has variance <i>N</i>, and its uncertainty is
&radic;<i>N</i>. A spectrum this program <i>derived</i> is not, and
treating it as though it were would claim precision that was never
measured.</p>
<p>A background-subtracted cut is a difference of two measured sums, so
its variance is the sum of theirs:</p>
<p style="text-align:center"><code>var(net[ch]) = cut[ch] + (N<sub>cut</sub> / N<sub>bg</sub>)&sup2; &middot; &Sigma;bg[ch]</code></p>
<p>Note what this says. The variance is <i>larger</i> than the net counts
it accompanies -- subtracting a background removes counts but adds
uncertainty -- and it stays positive where the counts cancel to zero or
go negative, which is exactly where &radic;N has nothing to offer. Add and
Subtract Spectra follow the same rule, <code>var(A &plusmn; f&middot;B) =
var(A) + f&sup2;&middot;var(B)</code>: the factor is squared either way, so
two spectra that subtract to nothing still produce a result with a real
uncertainty attached.</p>
<p>This propagated variance travels with the spectrum. Fitting weights
each channel by it instead of by &radic;N, Integration uses it in place of
Poisson statistics, and the operations that change a spectrum carry it
along -- Multiply and Normalize scale it by the square of the factor,
Rebin adds together the variances of the channels it merges, just as
it adds their counts, and Apply efficiency divides the variance by the
square of the efficiency (starting from the counts themselves when the
spectrum has no variance yet). Align Spectra shares it out among the new
channels as it shares the counts (see "Aligning spectra" below).</p>
<p>A fit never lets a channel's variance fall below one count in the
spectrum's own units: 1 for raw counts, and f&sup2; after Multiply or
Normalize by f. In an efficiency-corrected spectrum the floor differs from
channel to channel: it is the original spectrum's floor divided by the
square of the efficiency there, since one count is worth 1/efficiency. Rebin
and Align Spectra give a new channel the average floor of the channels it is
made from, and a sum or difference takes the larger of the two operands'
floors, Spectrum B's multiplied by the square of its factor. Channels the
efficiency correction set to zero hold no measurement, and neither does a
new channel that Rebin or Align made partly from them: fits and Integration
leave them out, the search finds no peak in them, and automatic fits take no
background from a stretch that contains one. A background region you mark
wholly in such channels is refused, with the reason. Without such a floor an
empty channel would carry an unlimited weight.</p>
<p>Because the floor scales with the spectrum, multiplying by a factor does not change which peaks the peak search finds, or where an
automatic fit reads its background. With the default weights it does not
change the relative uncertainties of a fit either, except that a <b>Left
tail</b> or <b>Step</b> the data does not determine can settle at a slightly
different value (a change of about 1% in one test).
With <b>Model weights</b> ticked it can, because those replace the weights of raw counts only; a scaled spectrum is fitted with its own
variance.</p>
<p>The practical effect is that fitted uncertainties on a cut are
<i>larger</i> than a naive &radic;N treatment would report, and the
reduced chi-square is more honest. If you compare a fit on a cut against
one on a raw spectrum with similar counts, expect the cut's error bars to
be wider. That is the correct answer, not a defect.</p>

<h2>Aligning spectra</h2>
<figure>
<img src="{align_src}" alt="Two drifted spectra before and after Align">
<figcaption>Figure 8. Two runs of one detector (simulated), the second with its
gain 3% lower. The dotted line is the marked line's channel in run 1, the active
spectrum. Top left: both lines of run 2 sit too low, the higher one by more
channels. Top right: after Align, one factor g has put both in place. The counts are
only shared out anew, not scaled, so run 2 still shows the fewer counts it
had. Bottom: run 3 has its gain 3% lower and its zero 30 channels higher,
so both lines sit too high (bottom left). Aligned on region 1 alone, line 2
lands far too low (bottom middle); aligned on regions 1 and 2, the straight
line x' = a + b&middot;x puts both in place (bottom right). The dotted lines are the
active spectrum's lines; the grey bands are the two alignment
regions.</figcaption>
</figure>
<p><b>The stretch.</b> With one region (or one marked line), <b>Align
Spectra to Peak</b> (HowTo, "5. Multiply, Rebin, Normalize, and Align")
corrects a gain drift, which multiplies every pulse height by the same
factor, so it scales the channel axis by one factor about channel 0: g = p<sub>ref</sub> / p, the marked line's fitted channel in the active
spectrum over its channel in the other one. The new channels do not line
up with the old ones, so each old channel's counts are shared among the
new channels it overlaps, in proportion to the overlap. This keeps the
total, apart from what moves past the last channel.</p>
<p><b>The straight line, with two or three regions.</b> When the runs
differ by an offset too, the content of channel x moves to
x' = a + b&middot;x instead; the stretch is the case a = 0, b = g. The
re-binning is the same: each old channel's edges are mapped by the
straight line, and its counts and variance are shared among the new
channels it overlaps, in proportion. Content can now leave at either end.
a (in channels) and b are fitted by weighted least squares to the pairs
(p<sub>i</sub>, p<sub>ref,i</sub>), one per region: the line's fitted
channel in the other spectrum and in the active one. Both are uncertain,
so pair i is weighted by</p>
<p style="text-align:center"><code>1 / (&sigma;<sub>ref,i</sub>&sup2; + b&sup2; &middot; &sigma;<sub>i</sub>&sup2;)</code></p>
<p>from the two centroids' fit errors, and the fit is repeated with the new
b until b settles. The errors of a and b come from the fit's covariance.
With two regions the straight line passes through both points exactly,
and the errors come from the centroid errors alone. With three or more,
the reduced chi-squared &chi;&sup2;/&nu; (&nu; = regions &minus; 2) is
shown, and when it is above 1 the errors are multiplied by
&radic;(&chi;&sup2;/&nu;), as in calibration; a value below 1 never makes
them smaller. If a centroid has no usable error, the straight line is
fitted unweighted, its errors are taken from the scatter about it (none
with two regions), and &chi;&sup2;/&nu; reads n/a. With two or three
regions the map is this straight line.</p>
<p><b>The quadratic, with four or more regions.</b> From four regions on
the content of channel x moves to x' = a + b&middot;x + c&middot;x&sup2;,
in detector channels, and takes up a gain that is not linear. Four is the
minimum because three points always lie on a parabola: &nu; would be 0
and there would be no &chi;&sup2; to judge the curve by. The re-binning
is the same as for the straight line: each old channel's edges are mapped
by the quadratic, and its counts and variance are shared among the new
channels it overlaps, in proportion. The fit is the same too, with the
local slope in the weight of pair i,</p>
<p style="text-align:center"><code>1 / (&sigma;<sub>ref,i</sub>&sup2; + (b + 2c&middot;x<sub>i</sub>)&sup2; &middot; &sigma;<sub>i</sub>&sup2;)</code></p>
<p>with x<sub>i</sub> = p<sub>i</sub>. It starts unweighted and is repeated
until a, b and c settle (at most 20 passes), then fitted once more at the
final weights. The errors of a, b and c come from the covariance; with
&nu; = regions &minus; 3 they are multiplied by &radic;(&chi;&sup2;/&nu;)
when &chi;&sup2;/&nu; is above 1, never made smaller. Without a usable
centroid error the quadratic is fitted unweighted, its errors come from
the scatter about it, and &chi;&sup2;/&nu; reads n/a. The status bar gives
each coefficient's own error only. They are strongly correlated, since
b is the slope at channel 0, outside the lines, and the gain at channel x
is b + 2c&middot;x: for lines at 250, 700, 1300 and 1900 (HowTo, "5.
Multiply, Rebin, Normalize, and Align") the correlation of b and c is
&minus;0.97. Do not combine the three errors in quadrature.</p>
<p><b>The quadratic is pinned only between the outermost regions.</b> In
that example the error of x' is 0.05-0.11 channels between channels 250
and 1900, but 0.6 channels at channel 3000 and 1.4 at 4000: beyond the
outermost regions the curve is an extrapolation, and the c&middot;x&sup2;
term and its error grow with the square of the channel. A curvature fitted
to lines at one end of the spectrum can bend the map at the other end by
much more than its errors suggest if the gain there is not quadratic. Put
the outermost regions near the ends of the range you analyse. A parabola
also turns back: its slope b + 2c&middot;x passes through zero at
x = &minus;b / (2c). If the slope is zero or negative at either edge of
the spectrum's channel range (from the lower edge of its first channel to
the upper edge of its last; the slope is linear, so the edges decide),
two channels would be sent to the same place, and that spectrum is skipped
with the reason "... turns back (is not strictly increasing) within
channels ...". For b near 1 in a 4096-channel spectrum, that takes
|c| of at least about 1.2&middot;10<sup>&minus;4</sup>, a quadratic term of
about 2000 channels at the end of the spectrum, which no real ADC
non-linearity comes near: a spectrum skipped for it usually had a wrong
line taken in one region. <b>Undo Alignment</b> puts back each aligned
spectrum's saved counts, variance and fits, whichever of the stretch, the
straight line or the quadratic was used.</p>
<p><b>The variance, and a low reduced chi-squared.</b> The variance is
shared out in the same proportions: a new channel that receives a fraction
<i>f</i> of an old one receives <i>f</i> of its variance. Sums and fitted
areas over several channels then carry the right uncertainty. A single
channel does not: its counts really scatter with only <i>f</i>&sup2; of
the old variance, and the rest is correlation with the neighbour that
received the other part. Fits treat channels as independent, so
on an aligned spectrum a good fit gives a reduced chi-squared of about
<b>0.67</b> on average instead of 1. The value for one peak lies roughly
between 0.4 and 1, for two reasons: how the old and new channels happen to
overlap there, which alone gives between 0.5 and 1, and the ordinary
statistical scatter of any chi-squared. Do
not read it as an overfit, and do not compare it with the active
spectrum's, which was not stretched. The fitted positions and areas, and
their uncertainties, need no correction.</p>
<p><b>Peaks become slightly wider.</b> The stretch itself makes a peak g
times as wide in channels (b times with the straight line, and with the
quadratic the local slope b + 2c&middot;x times at the peak's channel x),
as it should. Splitting a channel's counts between
two neighbours spreads them a little more, by 1/6 of a channel squared on
average. So a peak of width &sigma; (in channels, as fitted before aligning)
grows, besides being multiplied by g, by a further factor</p>
<p style="text-align:center"><code>&radic;(1 + 1 / (6&middot;&sigma;&sup2;))</code></p>
<p>on average: 12% at &sigma; = 0.8, 6% at 1.2, 2% at 2 and 0.5% at 4. It
varies from peak to peak, from nothing where the channels line up to about
one and a half times these values. This matters only for spectra with few
channels per peak, as from a germanium detector at about 1 keV per
channel. Measure widths on the spectra before aligning them.</p>
<p><b>One region: gain only, no offset.</b> One line fixes one number, so
only the marked line is placed exactly. If zero energy falls at channel <i>o</i>
rather than 0, a line of energy E ends up off by</p>
<p style="text-align:center"><code>(g &minus; 1) &middot; <i>o</i> &middot; (1 &minus; E / E<sub>marked</sub>)</code></p>
<p>channels. With an offset of 20 channels and g = 1.01, a line at twice
the marked energy is 0.2 channels off. Align on a line near the energies
you care about, or on two or more regions: the regions' map (a straight
line, or the quadratic from four regions) corrects the
offset as well, and lines between the regions are placed to within the
errors of a and b, provided the gain is linear. When it is not, four or
more regions let the quadratic take up the curvature.</p>
<p><b>The error shown with g</b> is statistical only: it combines the fit
errors of the two centroids, and for lines narrower than about one bin
(FWHM) it can be too small. The same holds for the errors of a, b and c,
except that with three or more regions a &chi;&sup2;/&nu; above 1 enlarges
them.</p>
<p><b>What is refused.</b> A wrong line or a poor fit would stretch the
whole spectrum wrongly, so the fit must describe the peak it was started
on: its centroid within 0.5 of the found FWHM, and its width no more than 2
times the found one (nor less than half, for found peaks wider than 10
channels; the search's own smoothing widens narrower ones). In the other
spectra the line must also have 0.67-1.5 times the width expected there,
the active line's FWHM / g, and g must lie within 0.8-1.25, since a drift
between runs is normally a few percent. A spectrum that fails is skipped
with the reason. One binned much more coarsely than the active spectrum can
fail the width test although the line is the right one. With two or more
regions the same tests are made on every region's line, with b in place of
g (with the quadratic, its local slope b + 2c&middot;x at x = the mean of
that spectrum's line positions), and a spectrum is aligned only if all of
them pass; with the quadratic, a map that turns back inside the spectrum
skips the spectrum before these tests are made. Regions that
overlap, and regions whose lines in the active spectrum lie closer than 5
times the larger FWHM, are refused outright: two nearly coincident points
fix a gain but not an offset. With three or more regions, a line more than
2 FWHM (of the active line) from where the fitted map (the straight line,
or the quadratic from four regions) puts it is pointed out, since it may
be a different line; the spectrum is still aligned.</p>
<p><b>Fitting a marked region.</b> With a single channel marked, the fit
and background windows are chosen automatically, as in automatic
calibration, and in a crowded spectrum there may be no clear background
to read. Marking a region makes the fit use that region instead (in another
spectrum with coarse bins, widened to at least &plusmn;2 of its bins around
the expected position), with the
background from the two marked background regions or, without them, from a
strip on each side (15% of the region's width, at least 3 bins). A
neighbouring line inside the region or the strips pulls the fit, so the
factor can change with the width you mark.</p>

<h2>Gain matching two detectors</h2>
<figure>
<img src="{gain_match_src}" alt="Gain match: singles before and after, the map and its residuals">
<figcaption>Figure 9. Gain matching two LaBr3 detectors (simulated). Top: CH0's
and CH1's singles, first each on its own channels, then with CH1 gain-matched
to CH0. Bottom left: the order 2 map, solid over the range of the pairs and
dashed over the grey bands, where it is extrapolated, and the straight line
through the same pairs (dotted). Among the pairs the two cannot be told apart at
this scale, but the straight line misses them by up to about 80 channels; at the
top of the range the two are about 610 channels apart. Bottom right: the pairs'
residuals from the order 2 map, a few channels.</figcaption>
</figure>
<p>The two axes of a γγ matrix come from two detectors, each with its own gain
and offset, so one gamma ray falls at different channels on X and Y. Comparing
the axes, or folding the matrix onto itself, needs both on one scale. Step 3
of Sort List-Mode γγ Data (HowTo, "16. Sorting list-mode γγ data") puts CH1
(the X detector) on CH0's scale (the Y detector). CH0 is the reference and is
not changed.</p>
<p><b>The map.</b> It is a polynomial of order 1 or 2,</p>
<p style="text-align:center"><code>ch0 = P(ch1) = p0 + p1 &middot; ch1 (+ p2 &middot; ch1&sup2;)</code></p>
<p>fitted to pairs of peaks: the fitted centroids of the same line in the two
singles spectra, which are taken as raw counts. At order 1, p1 is the ratio of the two
gains; at order 2 it is the slope at channel 0, and the ratio changes along
the range. p0 comes from the offsets, and p2 allows for
responses that curve differently, as two scintillators' can. The map has to
rise over the whole ADC range. One that turned over would send two CH1
channels to one CH0 channel, so it is refused.</p>
<p><b>Which peak is which.</b> A gain fitted to a wrong pairing can pass
through its points and look entirely reasonable, so the program refuses an
ambiguous pairing rather than guess:</p>
<ul>
<li><b>By position.</b> It looks for the straight line from CH1 to CH0 that
explains the most peaks, each to within half the expected FWHM. Once four or
more pairs are found, pairs a straight line is too stiff to reach are added
under a quadratic through them, up to three quarters of the paired range
beyond it.</li>
<li><b>With a source file.</b> Each detector is identified against the
source's energies by itself, and peaks of the same energy are paired. This is
the way when the gain is too non-linear for one straight line to pair the
peaks.</li>
<li><b>With only two or three pairs,</b> as from Na-22, the pairing must
include the two strongest peaks, and no other such pairing may explain as
many. Two pairs fix a straight line exactly, so nothing then confirms
them.</li>
<li><b>With five or more pairs on the straight line,</b> their areas are
checked too. For a line both detectors see, the ratio of the two areas is the
ratio of their efficiencies, which changes smoothly with energy. A pair that
stands out starts unticked, and a pairing whose areas scatter too much is
refused. Pairs added under the quadratic are not checked this way, so look at
their residuals. With a source file, each detector's areas are compared with
the source's intensities instead.</li>
</ul>
<p>Very weak fits are set aside before any of this. In a spectrum with narrow,
germanium-like lines, one-channel noise spikes in the sparse high-energy tail
can outnumber the real peaks, and would get the real ones rejected for their
width. Pairs below the low-channel cutoff start unticked because the threshold
edge and noise sit there, and their position is not set by the gain.</p>
<p><b>The weights.</b> Both centroids of a pair have errors, but a
least-squares fit takes ch1 as exact. The error of ch1 is therefore carried
over to ch0 through the slope of the map (the effective-variance method), and
each pair gets the variance</p>
<p style="text-align:center"><code>&sigma;&sup2; = &sigma;<sub>CH0</sub>&sup2; + (P&prime;(ch1) &middot; &sigma;<sub>CH1</sub>)&sup2;</code></p>
<p>The slope comes from the fit itself, so the weighted fit is made three
times, each with the slope of the one before. The reduced chi-squared uses
the same weights. Near 1, the pairs miss the map by about their centroid
errors; far above 1, the map has the wrong shape, a pair is wrong, or the
centroid errors are too small. With no
more pairs than coefficients there is none to give. The error bars on the
residual plots are CH0's centroid errors alone.</p>
<p><b>Order 2, and where the map can be trusted.</b> Three points fix a
quadratic exactly, so order 2 needs at least four ticked pairs: the fewest that
can disagree with it. The map is measured only between the lowest and the
highest ticked pair. Nothing constrains the curvature outside them: a
quadratic that takes its curvature from a low-channel feature can be hundreds
of channels off at the top of the range while passing through every pair. That
is why step 3 compares it with the straight line through the same pairs, and
warns when the two part by more than one FWHM. The warning does not say which of
them is right, only that the pairs do not settle it. The cure is pairs that
reach further, such as those of a calibration run with lines across the range.
Without them, switch <b>Order</b> and compare the residuals:</p>
<ul>
<li>If order 1 fits the pairs about as well as order 2, use order 1.</li>
<li>If order 1 misses them by far more than their centroid errors, as in
Figure 9, it is wrong among the pairs too. First check that the curvature does
not hang on one doubtful pair, by unticking it. If it does not, keep order 2, and
do not rely on the map outside the pairs.</li>
</ul>
<p><b>Placing each event.</b> An ADC value is a whole number that stands for
anything within half a channel of it. Mapping the whole numbers themselves
would leave a regular pattern, a <b>picket fence</b>: with a slope above 1
some CH0 channels would never be filled, and below 1 some would be filled from
two CH1 channels. So each CH1 event is first placed at random inside its own
channel (a dither):</p>
<p style="text-align:center"><code>ch0 = floor(P(ch1 &minus; &frac12; + u) + &frac12;),&nbsp;&nbsp;&nbsp; u random between 0 and 1</code></p>
<p>This leaves no pattern however non-integer the gain. The random numbers
start from a fixed seed, so the same sort gives the same matrix. The
gain-matched singles sent to the main window are placed by the same rule, from
a seed of their own. The overlay plots of step 3 are only drawn: there each
channel's counts are shown at P(ch1), divided by the slope, with nothing
random.</p>
<p><b>Re-anchoring a calibration run's map.</b> A calibration run fixes the
shape of the map well, but the detectors' gains during it need not be the
data's. On a pair of LaBr3 detectors, an Eu-152 calibration run's map put
CH1's 1173 and 1332 keV lines of the Co-60 data 33 and 35 channels below CH0's
(45 and 58 at order 1). Re-anchoring keeps the shape and corrects the rest.
CH1's peaks in the data's first file are put through P and paired with CH0's,
and a straight line is fitted to the pairs:</p>
<p style="text-align:center"><code>ch0 = a0 + a1 &middot; P(ch1)</code></p>
<p>The result is an ordinary polynomial of the same order as P. A straight line
has two coefficients, so at least two lines both detectors show are needed.
The coefficient errors given for a re-anchored map in the sort log, and the
covariance saved with its coefficients, are approximate, because they leave
out the correlation between the straight line and P. The uncertainty of the map
they imply is a few percent too small near the data's lines, and up to 1.7
times too large where the map is extrapolated. The matrix does not depend on
them.</p>
<p><b>Gain shift between files.</b> Gains drift with temperature and rate.
Summed without correction, a line is broadened by the drift between the files,
and a gate set on file 1's position catches a different part of each file's
peak. Each tracked later file therefore gets a straight line per detector, D0
for CH0 and D1 for CH1, from its own lines to the same lines in file 1, and is
sorted with</p>
<p style="text-align:center"><code>CH0: D0(ch0),&nbsp;&nbsp;&nbsp; CH1: P(D1(ch1))</code></p>
<p>A drift is a change of gain and offset, which is what a straight line
describes. For CH1 the two maps are applied as one, so each value is dithered
once rather than twice. CH0 of a corrected file is dithered too, from a seed of
its own.</p>

<h2>Self-radiation of LaBr<sub>3</sub> detectors</h2>
<p>A LaBr<sub>3</sub>:Ce crystal is radioactive. Lanthanum has one
radioactive isotope, <sup>138</sup>La (natural abundance about 0.09 %, half-life
about 1.0&times;10<sup>11</sup> y; measurements give 1.01 to
1.05&times;10<sup>11</sup> y). In LaBr<sub>3</sub>:Ce it makes about
1.5 Bq per cm&sup3; of crystal (1.53(7) Bq/cm&sup3; has been measured), about
520 decays per second in a 3&Prime;&times;3&Prime; crystal. This activity is in
every spectrum the detector records, with or without a source, and the
structures below belong to it, not to the source.</p>
<p><b>The two decay branches.</b> The evaluation of the Decay Data
Evaluation Project (DDEP; Bé <i>et al.</i>) gives two:</p>
<ul>
<li><b>Electron capture</b>, 65.2(6) %, to <sup>138</sup>Ba, followed by a
1435.8 keV gamma ray.</li>
<li><b>Beta-minus decay</b>, 34.8(6) %, to <sup>138</sup>Ce, followed by a
788.7 keV gamma ray. The beta spectrum ends at about 260 keV (258 and 263 keV
are quoted).</li>
</ul>
<p>The decay happens inside the crystal, so what the crystal sees depends on
which products it also absorbs. The table lists every structure that results,
and Figure 10 shows them together on one (simulated) spectrum.</p>
<table>
<tr><th>Energy</th><th>Origin</th><th>Shape</th><th>Branch</th></tr>
<tr><td>about 35 keV (centroid measured at about 35.5 keV)</td>
<td>The 1435.8 keV gamma escapes; only the atomic relaxation is absorbed: Ba
K X-rays (32 to 38 keV) and Auger electrons</td><td>Peak</td>
<td>Electron capture</td></tr>
<tr><td>about 1441 keV</td>
<td>1435.8 keV gamma plus an L capture (L X-rays at about 5 keV and Auger
electrons), or plus a Ba K X-ray that escapes</td><td>Sum line</td>
<td>Electron capture</td></tr>
<tr><td>about 1473 keV</td>
<td>1435.8 keV gamma plus the whole K capture, 37.4 keV (the Ba K binding
energy)</td><td>Sum line</td><td>Electron capture</td></tr>
<tr><td>0 to about 260 keV</td>
<td>The beta is absorbed, the 788.7 keV gamma escapes</td>
<td>Continuum</td><td>Beta-minus</td></tr>
<tr><td>789 to about 1050 keV (789 + about 260)</td>
<td>The beta and the 788.7 keV gamma are both absorbed and add</td>
<td>Continuum, not a line</td><td>Beta-minus</td></tr>
<tr><td>0 to about 1050 keV (788.7 keV gamma ray, beta added); below about
1473 keV (1435.8 keV gamma ray, relaxation added)</td>
<td>Compton scattering of the gamma rays inside the crystal. The beta is
always absorbed, so a Compton deposit of the 788.7 keV gamma ray always
carries the whole beta: there is no bare 788.7 keV Compton continuum. It is
shifted up by 0 to about 260 keV, reaches above 788.7 keV and underlies the
789 to 1050 keV continuum, mostly its start. The 1435.8 keV Compton continuum
carries the atomic relaxation energy (a small shift)</td>
<td>Smooth continuum</td><td>Both</td></tr>
<tr><td>about 1.5 to 2.5 MeV on the gamma scale</td>
<td>Alpha decays of the <sup>227</sup>Ac chain (see below)</td>
<td>Alpha peaks</td><td>Not <sup>138</sup>La</td></tr>
<tr><td>1460.8 keV</td>
<td><sup>40</sup>K in the surroundings, for example the photomultiplier
glass</td><td>Line</td><td>Not <sup>138</sup>La</td></tr>
</table>
<figure>
<img src="{labr_self_activity_src}" alt="Simulated self-activity spectrum of a LaBr3 crystal with its structures named">
<figcaption>Figure 10. What a 3&Prime;&times;3&Prime; LaBr<sub>3</sub>:Ce
detector records with no source (simulated, logarithmic counts, 4 keV bins).
The black line is the total; the coloured lines are its parts: the electron
capture branch of <sup>138</sup>La (red: the 35 keV relaxation peak, the
Compton continuum of the 1435.8 keV gamma ray and the 1441/1473 keV sum
structure), the beta-minus branch (blue: the beta alone up to about 260 keV,
then the 789 to 1050 keV beta-plus-gamma continuum), <sup>40</sup>K from
outside the crystal (green) and the alphas of the <sup>227</sup>Ac chain
(purple, dashed). The detector numbers (resolution, how often each gamma ray
is absorbed, the activities) are round illustrative values, and the beta
emitters of the <sup>227</sup>Ac chain are left out: the shapes and positions
are what to compare with a real background run, not the heights.</figcaption>
</figure>
<p><b>The 1441 and 1473 keV structure.</b> After electron capture the atom
relaxes by emitting Ba K X-rays (K&alpha; 32.1 keV and K&beta; 36.4 keV, as
weighted averages), L X-rays at about 5 keV and Auger electrons. Usually all of
it is absorbed together with the gamma ray. K capture therefore gives a sum peak
at 1435.8 + 37.4 = about 1473 keV; L capture, or a K X-ray that escapes, gives
about 1441 keV. At the resolution of a scintillator the two overlap as one
broad structure, often quoted as &ldquo;1436/1468 keV&rdquo; rather than 1473:
the light yield of a scintillator is not proportional to energy, and the
low-energy X-rays and electrons give less light per keV, which is also why the
relaxation peak sits at about 35.5 keV and not at 37.4 keV. On the EU_ALL
test spectrum (<code>tests/fixtures/labr_eu152/</code>) the peak search finds
it as one peak near 1464 keV, wider than the resolution trend. The 1460.8 keV
line of <sup>40</sup>K falls on the same structure and adds to it.</p>
<p><b>The 35 keV peak.</b> When the 1435.8 keV gamma ray leaves the crystal after a
K capture, only the atomic relaxation is seen, a peak near 35 keV. (After an L
capture with an escaping gamma ray only about 5 keV is left, normally below the
threshold.) The peak lies next to the Sm K X-rays of Eu-152 (about 40 to 46
keV), the line that <code>152Eu_LaBr.sou</code> lists at 41.0 keV.</p>
<p><b>The beta branch gives continua, not lines.</b> The beta is always
absorbed in the crystal. If the 788.7 keV gamma ray is absorbed as well, the two
add and fill a continuum from 789 up to about 1050 keV. If the gamma ray
escapes, the beta alone gives a continuum from 0 to about 260 keV. A clean
788.7 keV peak appears only in <i>another</i> detector, for example the second
LaBr<sub>3</sub> of a pair, that catches the escaping gamma ray. In the same way an
escaping 1435.8 keV gamma ray gives a true 1436 keV line there.</p>
<p><b>The actinium contamination.</b> Actinium is chemically like lanthanum, so
<sup>227</sup>Ac (half-life 21.77 y) enters the crystal with it, and its
decay chain is inside the crystal too. <sup>227</sup>Ac itself decays mostly by
(low-energy) beta emission. The alpha emitters of the chain are <sup>227</sup>Th,
<sup>223</sup>Ra, <sup>219</sup>Rn, <sup>215</sup>Po and <sup>211</sup>Bi
(<sup>211</sup>Bi decays almost entirely by alpha; alpha energies 5.0 to 7.4
MeV); the beta emitters <sup>211</sup>Pb and <sup>207</sup>Tl add a beta
continuum under the gamma spectrum. An alpha particle gives less light per
MeV than a gamma ray (quenching), so the alphas appear as peaks between about
1.5 and 2.5 MeV on the gamma scale. The total measured was about 0.05 Bq per
cm&sup3; (a BrilLanCe 380 crystal); it differs from crystal to crystal.</p>
<p><b>What it does to a measurement.</b></p>
<ul>
<li><b>867 and 964 keV.</b> The 789 to 1050 keV continuum curves the background
under both lines, and its steep onset at 788.7 keV lies right beside the
778.9 keV Eu-152 line. That is why the automatic refit reads each line's
background beside the line, not in windows far away: see "How the automatic refit chooses
its background" in this database.</li>
<li><b>1441/1473 keV.</b> The 7.4.6 automatic refit already takes the found
peak near 1464 keV in as a context neighbour of the 1408 keV line: it is fitted,
and an export marks it as context, never as an efficiency point. In a fit by hand, include it as a neighbour. Do not add it to
a source file (<code>.sou</code>): a listed line is exported as an efficiency
point, and this structure is not a source line.</li>
<li><b>122 and 245 keV.</b> The 0 to about 260 keV beta continuum lies under
both.</li>
<li><b>The 35 keV peak.</b> It lies beside the Sm K X-rays and can pull the
fit of the 41.0 keV line.</li>
<li><b>Subtracting it.</b> The self-activity is the same in every spectrum of
that crystal, so a long background run without a source, on the same detector
and at the same gain, removes it. Subtract it with Operations &gt; Subtract
Spectra..., with the factor set to the live time of the source run divided by
that of the background run, as for a room background. The price is the
statistical noise of the background run.</li>
<li><b>Coincidence measurements.</b> With two LaBr<sub>3</sub> detectors in a
&gamma;&gamma; measurement, the self-activity of one crystal is seen in the
other. The strongest true coincidence comes from the electron-capture branch
(65.2 %, about twice the beta branch): the 1435.8 keV gamma ray caught in one
crystal while the other records the relaxation peak near 35 keV. A gate on 1436
keV shows a 35 keV peak, and a gate near 35 keV shows a 1436 keV line. The
second is the 788.7 keV gamma ray in one detector with the beta continuum in
the other. These are real coincidences, so they do not go away in the random
subtraction. Gain matching puts both detectors on one scale first (see
"Gain matching two detectors"); a drift between runs is corrected as in
"Aligning spectra".</li>
</ul>
<p><b>Sources.</b> Decay data: the DDEP evaluation of <sup>138</sup>La
(X. Mougeot and M.-M. Bé, LNHB); see also F. G. A. Quarati, P. Dorenbos and
X. Mougeot, <i>Appl. Radiat. Isot.</i> <b>108</b> (2016) 30,
doi:10.1016/j.apradiso.2015.11.080. Activity and lines: A. Camp, A. Vargas and
J. M. Fern&aacute;ndez-Varea,
&ldquo;Determination of LaBr<sub>3</sub>(Ce) internal background using a HPGe
detector and Monte Carlo simulations&rdquo;, <i>Applied Radiation and
Isotopes</i> <b>109</b> (2016) 512, doi:10.1016/j.apradiso.2015.11.093,
ScienceDirect article S0969804315303328.
The <sup>227</sup>Ac chain and the 35 keV peak: arXiv:2007.07552.</p>

<h2>Coincidences of several detectors</h2>
<p>With <i>N</i> detectors there are <i>N</i>(<i>N</i> &minus; 1)/2 detector
pairs: 3 for three detectors, 6 for four. Operations &gt; Sort List-Mode γγ
Data&hellip; adds the matrices of all of them into one, which has the
statistics of all the pairs together. Three things must hold for that sum to
mean anything.</p>
<ul>
<li><b>One energy scale.</b> Every detector is mapped onto the reference's
channels as in "Gain matching two detectors", each by its own polynomial. A
detector left on its own scale smears or doubles the peaks of the sum.</li>
<li><b>One time zero.</b> Each detector <i>d</i> has its own delay
<i>o<sub>d</sub></i>, so the prompt peak of a detector pair stands at
<i>o</i><sub>X</sub> &minus; <i>o</i><sub>Y</sub> instead of 0. The program
measures the position of every prompt peak that is significant above the
random coincidences (at least 10 counts, and a chance below about
10<sup>&minus;6</sup> of being a fluctuation anywhere in the range) and finds
the offsets that fit all of them best by weighted least squares, with the
reference's set to 0. Since dt is a whole number of timestamp ticks, the
offsets are rounded to whole ticks. The time spectrum of step 4 then has one
prompt peak for all pairs. The offsets come from the first file and are used
for all files.</li>
<li><b>One random weight.</b> After the alignment every pair covers the same
range of dt, so the same prompt and random windows serve all of them. The
random coincidences of each pair are flat in dt, each at its own rate, so
<i>w</i> = <i>N</i><sub>prompt</sub>/<i>N</i><sub>random</sub> is right for
each pair and therefore for the sum: <i>S</i> = <i>P</i> &minus;
<i>w</i>&middot;<i>R</i>, with variance <i>P</i> +
<i>w</i>&sup2;&middot;<i>R</i>, as with two detectors.</li>
</ul>
<p><b>What is counted.</b> Each coincidence of two different detectors is one
count. X is the detector later in the list (the reference first, then by
channel number), so the matrix is not symmetric; Symmetrize&hellip; in the
matrix panel does that afterwards. Two events of the same detector are never
paired. An event in which three detectors fire gives three pairs, one for each
two of them, so the number of counts is the number of coincident pairs, not of
decays. A gamma ray that scatters from one detector into another also makes a
coincidence: the two energies then add up to the full energy, a diagonal line
in the matrix, strongest for neighbouring detectors. The matrices of single
detector pairs, which step 5 can write as well, show which pairs it comes
from.</p>
<p><b>Angular correlations</b> need the pairs kept apart by angle: use the
matrices of single detector pairs, not the sum.</p>
<h2>Random subtraction in a sorted γγ matrix</h2>
<figure>
<img src="{time_windows_src}" alt="Time-difference spectrum with prompt and random windows">
<figcaption>Figure 11. A simulated Δt spectrum (logarithmic counts) with the
default windows on 10 ns ticks and a &plusmn;2 &micro;s pairing range: the
prompt window (red) of 3 bins and two random windows (blue) of 151 bins each.
The random windows measure the level of the randoms (dashed), which goes on
under the prompt peak; <i>w</i> scales their counts to the 3 bins of the prompt
window.</figcaption>
</figure>
<p>Two detectors fire together for two reasons: both gamma rays came
from one decay (a true coincidence), or two unrelated gamma rays happened
to arrive close together (a random one). True coincidences sit in a
narrow <b>prompt</b> peak of the time difference Δt = t(CH1) &minus;
t(CH0); randoms are spread evenly over every Δt. The prompt window
therefore holds the true pairs plus the randoms that fell inside it, and
<b>random</b> windows placed away from the peak hold randoms only, at the
same rate per Δt bin. Sort List-Mode γγ Data (HowTo, "16. Sorting list-mode γγ data")
sorts the pairs in each into a matrix, P and R, and subtracts:</p>
<p style="text-align:center"><code>S = P &minus; <i>w</i> &middot; R,&nbsp;&nbsp;&nbsp; <i>w</i> = N<sub>prompt</sub> / N<sub>random</sub></code></p>
<p>cell by cell, in exact floating point. N<sub>prompt</sub> and
N<sub>random</sub> are the numbers of Δt bins (one per timestamp tick)
the prompt window and all random windows together actually sum, counted
inclusively: a window from &minus;10 to +10 ns on 10 ns ticks is 3 bins.
A window reaching past the sorted range counts only the bins inside it,
for its pairs and its width alike, as for a cut's background (see "How
the cut's background is weighted"), and windows may not overlap.</p>
<p><b>This is TV's gate-width weighting.</b> TV gives a cut's background
marks the factor &minus;MrkRange(gate) / MrkRange(background)
(<code>tv-1.9.13/src/VsCut.c</code>, line 478), and MrkRange adds up
x2 &minus; x1 over the marks plus one per mark
(<code>lib/tv/vsMark.c</code>, lines 29-37) -- the inclusive number of
bins, summed over several marks just as several random windows are summed
here. The clipping rule is HDTV's, which counts the bins it actually
summed (HDTV's <code>hdtv/histogram.py</code>, lines 486-505).</p>
<p><b>Why S has negative and fractional cells.</b> Every random pair
takes <i>w</i> away from its cell, and <i>w</i> is usually a small
fraction -- 3/302 with the default windows on 10 ns ticks. A cell
with a random pair and no prompt pair holds &minus;<i>w</i>. Single cells are not counts;
sums over many cells are. A projection or a cut adds up thousands of
cells, and there the subtraction removes the random level on average.</p>
<p><b>The variance of each cell.</b> S is not a set of Poisson counts.
P and R are, and R enters S multiplied by <i>w</i>, so a cell's variance
is</p>
<p style="text-align:center"><code>Var = P + <i>w</i>&sup2; &middot; R</code></p>
<p>-- larger than the cell's own value wherever there are randoms, and
positive where S is zero or negative. Sort List-Mode γγ Data keeps this
variance beside S, cell by cell, summed over several files exactly as P
and R are. Step 5's summary gives its total, both JSON files store it (the
.mtx cannot), and Open result and <b>File &gt; Open Matrix...</b> hand it
to the Matrix panel with the matrix, which then shows <b>Variance: P +
w²R</b>. Rebin... sums it over the same blocks as the counts.</p>
<p><b>What it means for cuts.</b> A projection of such a matrix takes as
its variance the sum of Var over the cells it adds. A cut does the same for
its gate and its background bands, and combines them as in "Why a cut's
uncertainty is not &radic;N":</p>
<p style="text-align:center"><code>Var(net) = Var(cut) + <i>f</i>&sup2; &middot; Var(bg),&nbsp;&nbsp;&nbsp; <i>f</i> = N<sub>cut</sub> / N<sub>bg</sub></code></p>
<p>where Var(cut) and Var(bg) are Var summed over exactly the rows or
columns whose counts were summed. Nothing needs clamping, since Var is
never negative. Fits and integrations on the projection or the cut weigh
each channel by it.</p>
<p><b>The symmetrized diagonal.</b> Symmetrize... folds the variance with
the counts, V + V<sup>T</sup>. Off the diagonal that is exact, since the two
cells it adds, M<sub>ij</sub> and M<sub>ji</sub>, hold different events. A diagonal cell of the fold is one
cell counted twice, 2&middot;S<sub>ii</sub>, whose variance is
4&middot;V<sub>ii</sub>, not the 2&middot;V<sub>ii</sub> the fold holds; the
missing 2&middot;V<sub>ii</sub> is added to every channel whose diagonal
cell a cut or projection takes in, just as the doubled diagonal's counts are
allowed for (see "15. Matrix analysis" on the HowTo page).</p>
<p><b>When the counts still stand in for the variance.</b> A <b>.mtx</b>
file has no room for the variance, so a matrix reopened from one carries
none -- nor does a JSON written by version 7.0.0, a CoMPASS file or a ROOT
matrix. Its cuts then take the summed counts as their variances (clamped
at zero where a sum is negative), as for any matrix. On a
random-subtracted matrix that reads S = P &minus; <i>w</i>R as the
variance where the real one is P + <i>w</i>&sup2;R, so the variance is
short by <i>w</i>(1 + <i>w</i>)R -- roughly the random level that was
subtracted under the gate -- and the error bars are correspondingly too
small. It is negligible where the randoms under the gate are a small
fraction of the counts, as with a narrow prompt window on a clean run, and
not negligible where they are a large part. To avoid it, open the sparse
or dense JSON rather than the .mtx.</p>
<p><b>Why .mtx needs stochastic rounding.</b> A <b>.mtx</b> cell holds a
whole number, so S has to be rounded to be written. Ordinary rounding is
biased for small values: &minus;0.0099 (one random pair, <i>w</i> =
3/302) becomes 0, and in a sparsely filled matrix -- a full-resolution
one is -- most random pairs sit in such a cell, so rounding would throw
away nearly the whole subtraction. Each cell
is instead rounded down or up at random, up with probability equal to
its fractional part: &minus;0.0099 becomes &minus;1 with probability
0.0099 and 0 otherwise. Every cell then keeps its expected value
exactly, and so do the total and every projection. The price is a little
extra noise -- at most a quarter of a count squared per cell -- and the
seed is fixed, so writing the same result twice gives the same file. The
JSON files keep the exact values.</p>
"""
    return _page("SpectraTools -- Knowledge Database", _with_contents(body))


def build_about_html():
    """Program name, version, build date, and copyright -- version/date
    come from a build_info.py generated by build.ps1 at packaging time,
    falling back to "dev"/"development build" when running from source
    (no build_info.py) rather than raising. Also falls back on
    AttributeError/SyntaxError, not just ImportError: build_info.py is
    a generated file, and a malformed one (e.g. a stray quote in
    installer.iss's AppVersion producing invalid Python, or a stale
    file missing VERSION/BUILD_DATE) should degrade to the same
    fallback rather than raise out of a Qt slot -- especially since the
    packaged exe is built --windowed, where stdout/stderr are None and
    an uncaught exception has nowhere to report itself."""
    try:
        import build_info
        version = build_info.VERSION
        build_date = build_info.BUILD_DATE
    except (ImportError, AttributeError, SyntaxError):
        version = "dev"
        build_date = "development build"

    body = f"""
<div style="text-align:center; margin-top:4rem;">
<h1>SpectraTools</h1>
<p>Version {version}</p>
<p>Built: {build_date}</p>
<p style="margin-top:2rem;">This application is created using AI Claude Code.</p>
<p>Copyright &copy; Georgi Rainovski</p>
</div>
"""
    return _page("About SpectraTools", body)


# Tried in order on Linux -- xdg-open first since it's the "correct"
# freedesktop-standard opener (and correctly respects a real default-browser
# association when one exists), then the most common browsers directly by
# binary name as a fallback for systems with no such association configured
# at all (confirmed common, not hypothetical -- see open_help_page's
# docstring). Not used on Windows/macOS, where QDesktopServices.openUrl()
# already works correctly and natively.
_FALLBACK_BROWSERS = (
    "xdg-open",
    "firefox",
    "firefox-esr",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "epiphany",
)


def _sanitized_subprocess_env():
    """A copy of the environment with LD_LIBRARY_PATH restored to its
    pre-bundle value (or removed if there wasn't one). PyInstaller's Linux
    bootloader points LD_LIBRARY_PATH at the bundled library directory so
    this frozen app's own dependencies resolve correctly, saving whatever
    the real original value was (if any) under LD_LIBRARY_PATH_ORIG for
    exactly this situation -- a child process like a system browser
    inheriting the bundle's path unmodified can end up loading mismatched
    bundled libraries instead of its own and crashing outright. Confirmed
    concretely, not just in theory: with LD_LIBRARY_PATH left pointing at
    the bundle, a spawned Epiphany fails immediately with `libstdc++.so.6:
    version 'GLIBCXX_3.4.30' not found`, since the bundled libstdc++ is
    older than what a real system WebKitGTK build needs; with it removed,
    the exact same launch works cleanly."""
    env = os.environ.copy()
    orig = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if orig is not None:
        env["LD_LIBRARY_PATH"] = orig
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


def open_help_page(html):
    """Writes html to a fresh temp file and opens it in the system's
    default browser, returning whether that succeeded. `delete=False`
    is required -- the file must still exist after this function
    returns for the browser to open it -- and cleanup is left to the OS
    temp directory rather than this code, matching this feature's
    no-caching, no-persistence design. The write (a locked-down TEMP
    directory) can fail -- every other I/O boundary in this codebase
    surfaces that kind of failure to the user instead of silently doing
    nothing (see e.g. main_window.py's _write_spectrum,
    _normalize_spectra), so this returns a bool for the caller to do
    the same rather than raising or swallowing it.

    On Windows/macOS, opens via QDesktopServices.openUrl(), which
    already works correctly there. On Linux, that same call is
    deliberately NOT used at all -- confirmed two independent, both
    real ways for it to fail silently or worse:
    (1) many real Linux installs have no xdg-open and no
        ~/.config/mimeapps.list / /etc/xdg/mimeapps.list configured at
        all, so it just returns False with nothing to show for it; and
    (2) even when xdg-open IS present and DOES find a browser, Qt's own
        internal invocation of it inherits this frozen process's own
        (PyInstaller-set) environment unmodified, including
        LD_LIBRARY_PATH -- which crashes the spawned browser (see
        _sanitized_subprocess_env's docstring for the exact confirmed
        failure). There is no way to pass Qt's internal call a
        sanitized environment, since QDesktopServices.openUrl() takes
        no such parameter -- the only fix is to never let it make that
        call in the first place and always launch the browser
        ourselves, with an environment we control, via
        _FALLBACK_BROWSERS (which still tries xdg-open first, so a
        properly configured system's real default browser choice is
        still respected -- just invoked by us, sanitized, instead of
        by Qt)."""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", prefix="spectratools_help_",
            encoding="utf-8", delete=False,
        ) as f:
            f.write(html)
            path = f.name
    except OSError:
        return False
    if not sys.platform.startswith("linux"):
        return QDesktopServices.openUrl(QUrl.fromLocalFile(path))
    env = _sanitized_subprocess_env()
    for candidate in _FALLBACK_BROWSERS:
        binary = shutil.which(candidate)
        if binary is None:
            continue
        try:
            subprocess.Popen([binary, path], env=env)
        except OSError:
            continue
        return True
    return False
