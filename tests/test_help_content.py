import os
import re
import sys
import tempfile
import types
from html.parser import HTMLParser

from PySide6.QtGui import QDesktopServices

import help_content
from help_content import (
    build_about_html,
    build_knowledge_database_html,
    open_help_page,
)

def build_howto_html():
    """The How-to page as the older content tests read it: without the
    Contents list, its back-links and the heading ids (those have their own
    tests, which call help_content.build_howto_html directly)."""
    page = help_content.build_howto_html()
    page = re.sub(r'<div id="contents" class="toc">.*?</div>\n', "", page, flags=re.S)
    page = page.replace('<p class="toc-up"><a href="#contents">&uarr; Contents</a></p>\n', "")
    return re.sub(r'<(h[23]) id="[^"]*">', r"<\1>", page)


_VOID_ELEMENTS = {"meta", "br", "img", "hr", "link", "input"}
_BASE64_IMAGE = re.compile(r"data:image/png;base64,[A-Za-z0-9+/=]+")


class _TagBalanceChecker(HTMLParser):
    """Stack-based well-formedness check -- every non-void start tag must
    be closed by the matching end tag, in order, with nothing left open
    at EOF. Standard-library only, no new test dependency."""

    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        if tag not in _VOID_ELEMENTS:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack, f"unexpected closing </{tag}> with nothing open"
        assert self.stack[-1] == tag, f"expected </{self.stack[-1]}>, got </{tag}>"
        self.stack.pop()


def _strip_base64_images(html):
    """Removes embedded PNG data URIs before doing substring checks on
    prose content -- a base64 blob is effectively random text, so a
    short/common search term (e.g. "net") can coincidentally appear
    inside one by chance, letting a check pass even if every real prose
    occurrence of that term was deleted."""
    return _BASE64_IMAGE.sub("", html)


def test_howto_html_contains_every_shortcut():
    html = build_howto_html()
    # Wrapped in <kbd>...</kbd> rather than a bare substring check: several
    # of these shortcuts are literal prefixes of others (e.g. "Ctrl+S" is
    # a prefix of "Ctrl+Shift+C"), so a bare `shortcut in html` check can
    # pass even if the shorter shortcut's own row was deleted entirely.
    for shortcut in [
        "Ctrl+O", "Ctrl+Shift+O", "Ctrl+S", "Ctrl+W", "Ctrl+Q",
        "Ctrl+G", "Ctrl+1", "Ctrl+2", "Ctrl+3", "Ctrl+D",
        "Ctrl+L", "Ctrl+T", "Ctrl+M", "Ctrl+R", "Ctrl+N", "Ctrl+A", "Ctrl+Shift+A",
        "Ctrl+=", "Ctrl+-", "Ctrl+0",
        "Ctrl+F", "Ctrl+B", "Ctrl+C", "Ctrl+Shift+C", "Ctrl+E", "Ctrl+I",
        "Ctrl+Alt+C",
        "B", "R", "P", "F1", "F5",
    ]:
        assert f"<kbd>{shortcut}</kbd>" in html, f"missing shortcut {shortcut!r}"


def test_howto_html_covers_every_operation():
    html = build_howto_html()
    for topic in [
        "Loading a spectrum",
        "Working with multiple spectra",
        "Saving a spectrum",
        "Calibrating the energy axis",
        "Multiply",
        "Rebin",
        "Normalize",
        "Add and Subtract Spectra",
        "Performing a fit",
        "Integration",
        "Saving and exporting",
        "Saving and reloading fits",
        "Calibrating from fitted peaks",
        "View options",
        "Knowledge Database",
    ]:
        assert topic in html, f"missing topic {topic!r}"


def test_howto_html_documents_export_formats():
    html = build_howto_html()
    for term in ["_fits.jsonl", "Export All Fits", "_fits_report.txt", "Export This Fit"]:
        assert term in html, f"missing term {term!r}"


def test_howto_integration_section_mentions_optional_background():
    html = build_howto_html()
    assert "Background regions are optional" in html


def test_howto_ctrl_c_description_says_hide_not_delete():
    html = build_howto_html()
    # Shortcuts table: each shortcut's own exact row text, so a partial
    # revert of just one row can't hide behind the other's wording.
    assert "Clear in-progress marks and hide the committed fits of all spectra (not delete)" in html
    assert "Permanently delete the active spectrum's committed fits (in-progress marks untouched)" in html
    # Prose paragraph: the same two claims, worded differently there --
    # both locations must independently say the right thing.
    assert "hides the committed fits of every loaded spectrum" in html
    assert "Ctrl+Shift+C</kbd> permanently deletes the active spectrum's" in html


def test_howto_html_documents_ctrl_b_preview():
    html = build_howto_html()
    assert "Preview the background fit from the two background regions alone" in html
    assert "no fit region or peaks needed" in html


def test_howto_html_documents_fix_checkbox():
    html = build_howto_html()
    # "Fix" doesn't otherwise appear anywhere in the HowTo page, so these
    # don't risk false-passing on unrelated text -- specific multi-word
    # substrings, matching this file's established convention, so a
    # partial revert can't hide behind generic wording either.
    assert 'Check a row\'s "Fix" box to hold that parameter' in html
    assert "as that parameter's starting guess" in html


def test_howto_html_is_a_complete_html_document():
    html = build_howto_html()
    assert html.strip().startswith("<!doctype html>")
    assert "<title>SpectraTools -- HowTo</title>" in html
    for tag in ("<html>", "<head>", "<body>"):
        assert tag in html, f"missing {tag}"


def test_howto_html_has_balanced_tags():
    checker = _TagBalanceChecker()
    checker.feed(build_howto_html())
    assert checker.stack == [], f"unclosed tags at EOF: {checker.stack}"


def test_knowledge_database_html_contains_parameter_names():
    html = _strip_base64_images(build_knowledge_database_html())
    for term in [
        "position", "FWHM", "amplitude", "tail fraction",
        "tail beta", "background slope", "Volume", "full", "net",
    ]:
        assert term in html, f"missing term {term!r}"


def test_knowledge_database_html_documents_fix_checkbox_zero_uncertainty():
    html = _strip_base64_images(build_knowledge_database_html())
    assert 'checked "Fix" in the Fit Parameters panel' in html
    assert "uncertainty is reported as exactly zero" in html


def test_knowledge_database_html_embeds_every_figure():
    """Nine since 6.1.0, when the efficiency section gained one showing the
    two models over the same points and one showing the Monte Carlo band;
    twelve since 7.4.3 (Align, gain matching, the time windows);
    thirteen since 7.4.7 (the LaBr3 self-activity spectrum).

    The count is asserted against help_figures rather than written out, so
    adding a figure and forgetting to embed it fails here instead of
    shipping a section that refers to a picture nobody can see.
    """
    import help_figures

    expected = len([n for n in dir(help_figures) if n.endswith("_figure")])
    html = build_knowledge_database_html()
    assert expected == 13, "figure count changed; was 13 at 7.4.7"
    assert html.count("data:image/png;base64,") == expected, (
        "help_figures defines %d figures but the page embeds %d"
        % (expected, html.count("data:image/png;base64,")))


def test_knowledge_database_html_has_no_external_links():
    html = build_knowledge_database_html()
    assert "http://" not in html
    assert "https://" not in html


def test_knowledge_database_html_is_a_complete_html_document():
    html = build_knowledge_database_html()
    assert html.strip().startswith("<!doctype html>")
    assert "<title>SpectraTools -- Knowledge Database</title>" in html


def test_knowledge_database_html_has_balanced_tags():
    checker = _TagBalanceChecker()
    checker.feed(build_knowledge_database_html())
    assert checker.stack == [], f"unclosed tags at EOF: {checker.stack}"


def test_about_html_shows_dev_fallback_when_build_info_is_absent(monkeypatch):
    # Setting the sys.modules entry to None forces the next `import
    # build_info` to raise ImportError immediately, regardless of
    # whether a real build_info.py happens to exist on disk from a
    # prior local `packaging/windows/build.ps1` run -- this is the
    # standard way to deterministically simulate "module not
    # importable" without touching the filesystem.
    monkeypatch.setitem(sys.modules, "build_info", None)
    html = build_about_html()
    assert "dev" in html
    assert "development build" in html


def test_about_html_shows_stamped_version_and_date_when_build_info_exists(monkeypatch):
    fake_module = types.ModuleType("build_info")
    fake_module.VERSION = "1.2.3"
    fake_module.BUILD_DATE = "2026-08-01"
    monkeypatch.setitem(sys.modules, "build_info", fake_module)
    html = build_about_html()
    assert "1.2.3" in html
    assert "2026-08-01" in html


def test_about_html_shows_dev_fallback_when_build_info_is_missing_attributes(monkeypatch):
    # A module that imports fine but lacks VERSION/BUILD_DATE (e.g. a
    # stale build_info.py from an earlier schema) must fall back the
    # same as a missing module, not raise AttributeError.
    fake_module = types.ModuleType("build_info")
    monkeypatch.setitem(sys.modules, "build_info", fake_module)
    html = build_about_html()
    assert "dev" in html
    assert "development build" in html


def test_about_html_contains_program_name_and_copyright():
    html = build_about_html()
    assert "SpectraTools" in html
    assert "Georgi Rainovski" in html


def test_about_html_is_a_complete_html_document():
    html = build_about_html()
    assert html.strip().startswith("<!doctype html>")
    assert "<title>About SpectraTools</title>" in html


def test_open_help_page_writes_a_temp_file_and_opens_it(qapp, monkeypatch):
    # Windows/macOS path: QDesktopServices.openUrl() is used directly.
    # Must return True, not just record the call -- a falsy return (e.g.
    # bare list.append()'s implicit None) would be indistinguishable
    # from a real failure.
    monkeypatch.setattr(help_content.sys, "platform", "win32")
    opened = []

    def _open_url(url):
        opened.append(url)
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(_open_url))
    open_help_page("<html><body>hello</body></html>")
    assert len(opened) == 1
    path = opened[0].toLocalFile()
    assert os.path.exists(path)
    with open(path, encoding="utf-8") as f:
        assert f.read() == "<html><body>hello</body></html>"


def test_open_help_page_returns_true_on_success(qapp, monkeypatch):
    monkeypatch.setattr(help_content.sys, "platform", "win32")
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: True))
    assert open_help_page("<html></html>") is True


def test_open_help_page_returns_false_when_no_browser_handler(qapp, monkeypatch):
    # QDesktopServices.openUrl itself returns False (not an exception)
    # when there's no registered handler for the URL -- e.g. no default
    # browser configured on Windows/macOS. Must be surfaced, not
    # silently dropped.
    monkeypatch.setattr(help_content.sys, "platform", "win32")
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: False))
    assert open_help_page("<html></html>") is False


def test_open_help_page_never_uses_the_linux_fallback_off_linux(qapp, monkeypatch):
    # Mirror image of test_open_help_page_never_uses_qdesktopservices_on_linux
    # -- pins the other half of the branch just as loudly, so a future
    # edit can't accidentally make Windows/macOS fall through to the
    # Linux-only subprocess path either.
    monkeypatch.setattr(help_content.sys, "platform", "win32")
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: False))

    def _unexpected_call(*args, **kwargs):
        raise AssertionError("the Linux browser fallback must not run off Linux")

    monkeypatch.setattr(help_content.shutil, "which", _unexpected_call)
    monkeypatch.setattr(help_content.subprocess, "Popen", _unexpected_call)
    assert open_help_page("<html></html>") is False


def test_open_help_page_returns_false_on_write_failure(qapp, monkeypatch):
    def _raise_oserror(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _raise_oserror)
    assert open_help_page("<html></html>") is False


def test_open_help_page_never_uses_qdesktopservices_on_linux(qapp, monkeypatch):
    # QDesktopServices.openUrl() shells out to xdg-open internally on
    # Linux, using this frozen process's own environment (including its
    # PyInstaller-set LD_LIBRARY_PATH) with no way for us to sanitize
    # it first -- confirmed to crash a spawned browser with GLIBCXX
    # version-mismatch errors even when xdg-open successfully finds
    # one. So on Linux we never call it at all, unconditionally --
    # always launch the browser ourselves instead, where we control
    # the environment. This pins that decision down explicitly.
    monkeypatch.setattr(help_content.sys, "platform", "linux")

    def _unexpected_open_url(*args, **kwargs):
        raise AssertionError("QDesktopServices.openUrl must never be called on Linux")

    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(_unexpected_open_url))
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: "/usr/bin/firefox" if name == "firefox" else None,
    )
    monkeypatch.setattr(help_content.subprocess, "Popen", lambda args, **kwargs: None)
    assert open_help_page("<html></html>") is True


def test_open_help_page_falls_back_to_a_browser_binary_on_linux(qapp, monkeypatch):
    # Many real Linux installs have no xdg-open and no default-browser
    # association configured at all, even when a real browser binary
    # is present -- launching a binary directly bypasses that OS-level
    # lookup entirely.
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: "/usr/bin/firefox" if name == "firefox" else None,
    )
    popen_calls = []
    monkeypatch.setattr(
        help_content.subprocess, "Popen",
        lambda args, **kwargs: popen_calls.append((args, kwargs)),
    )
    assert open_help_page("<html></html>") is True
    assert len(popen_calls) == 1
    args, kwargs = popen_calls[0]
    assert args[0] == "/usr/bin/firefox"
    assert os.path.exists(args[1])


def test_open_help_page_returns_false_when_no_linux_candidate_found(qapp, monkeypatch):
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setattr(help_content.shutil, "which", lambda name: None)
    assert open_help_page("<html></html>") is False


def test_open_help_page_skips_missing_candidates_and_uses_first_found(qapp, monkeypatch):
    # "xdg-open" is checked first (see _FALLBACK_BROWSERS) but is
    # commonly absent on minimal installs -- confirm the loop moves on
    # to the next candidate instead of giving up.
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: "/usr/bin/chromium" if name == "chromium" else None,
    )
    popen_calls = []
    monkeypatch.setattr(
        help_content.subprocess, "Popen",
        lambda args, **kwargs: popen_calls.append((args, kwargs)),
    )
    assert open_help_page("<html></html>") is True
    assert popen_calls[0][0][0] == "/usr/bin/chromium"


def test_open_help_page_fallback_tries_the_next_candidate_if_popen_raises(qapp, monkeypatch):
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: {"xdg-open": "/usr/bin/xdg-open", "firefox": "/usr/bin/firefox"}.get(name),
    )
    popen_calls = []

    def _popen(args, **kwargs):
        popen_calls.append(args)
        if args[0] == "/usr/bin/xdg-open":
            raise OSError("exec format error")

    monkeypatch.setattr(help_content.subprocess, "Popen", _popen)
    assert open_help_page("<html></html>") is True
    assert [c[0] for c in popen_calls] == ["/usr/bin/xdg-open", "/usr/bin/firefox"]


def test_open_help_page_fallback_restores_saved_ld_library_path(qapp, monkeypatch):
    # PyInstaller's Linux bootloader points LD_LIBRARY_PATH at the
    # bundled library directory so the frozen app's own dependencies
    # resolve correctly, saving whatever the real original value was
    # (if any) under LD_LIBRARY_PATH_ORIG. A child process like a
    # system browser inheriting the bundle's path unmodified can end
    # up loading mismatched bundled libraries instead of its own --
    # confirmed for real: a spawned Epiphany crashes immediately with
    # `libstdc++.so.6: version 'GLIBCXX_3.4.30' not found` when this
    # isn't done.
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/_MEIxxxxxx")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/lib/original")
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: "/usr/bin/firefox" if name == "firefox" else None,
    )
    popen_calls = []
    monkeypatch.setattr(
        help_content.subprocess, "Popen",
        lambda args, **kwargs: popen_calls.append(kwargs),
    )
    open_help_page("<html></html>")
    assert popen_calls[0]["env"]["LD_LIBRARY_PATH"] == "/usr/lib/original"


def test_open_help_page_fallback_strips_ld_library_path_when_no_orig_saved(qapp, monkeypatch):
    monkeypatch.setattr(help_content.sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/tmp/_MEIxxxxxx")
    monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    monkeypatch.setattr(
        help_content.shutil, "which",
        lambda name: "/usr/bin/firefox" if name == "firefox" else None,
    )
    popen_calls = []
    monkeypatch.setattr(
        help_content.subprocess, "Popen",
        lambda args, **kwargs: popen_calls.append(kwargs),
    )
    open_help_page("<html></html>")
    assert "LD_LIBRARY_PATH" not in popen_calls[0]["env"]


def test_knowledge_database_html_explains_sigma_and_fwhm():
    html = _strip_base64_images(build_knowledge_database_html())
    assert "2.3548" in html
    assert "FWHM_err = 2.3548" in html


def test_knowledge_database_html_explains_position_volume_and_uncertainties():
    html = _strip_base64_images(build_knowledge_database_html())
    assert "area = amplitude &middot; &sigma; &middot; &radic;(2&pi;)" in html
    assert "full_area = area + (background_slope" in html
    # The tailed form too: the volume is the integral of the WHOLE fitted
    # shape now, not of its Gaussian core. The page previously published
    # the quadrature-of-relative-errors formula for area_err, which
    # assumed amplitude and sigma were uncorrelated -- it is gone because
    # the code no longer does that.
    assert "2r&beta; / erfcx(y)" in html
    assert "area_err = |area|" not in html
    text = _rendered_text(build_knowledge_database_html())
    assert "including the correlations" in text
    assert "anti-correlated" in text


def test_knowledge_database_explains_fitting_the_background_jointly():
    # F5: fit_peaks(fit_background=True), opt-in via the Fit Parameters
    # checkbox. The page must say WHY errors grow (that is the correction,
    # and a user seeing bigger numbers will otherwise think it broke) and be
    # honest that it is not always the better choice.
    text = _rendered_text(build_knowledge_database_html())
    assert "Fitting the background with the peaks" in text
    assert "Fit background" in text
    assert "claims information nobody has" in text
    assert "grow" in text
    # The honest caveat, and the actionable guidance.
    assert "cost two degrees of freedom" in text
    assert "steeply sloping" in text
    # And the non-obvious detail about what "level" means.
    assert "not at channel zero" in text


def test_knowledge_database_explains_why_widths_are_shared():
    # F4: shared width is the default. A user who does not know that will
    # not understand why one peak's width moved when a neighbour was added.
    text = _rendered_text(build_knowledge_database_html())
    assert "Why peaks in one fit share a width" in text
    assert "Independent widths" in text
    assert "same detector" in text


def test_knowledge_database_explains_the_background_uncertainty_band():
    # F6: background_error() / FitResult.background_level_error(), drawn by
    # fit_mode._draw_fit_curves as a shaded band. The page has to explain
    # both the formula and -- more useful to a reader -- why the band is
    # narrow between the regions and wide outside them.
    text = _rendered_text(build_knowledge_database_html())
    assert "How certain is the background?" in text
    assert "shaded band" in text
    assert "no cross term" in text
    # The actionable part: what a wide band means and what to do about it.
    assert "extrapolated" in text
    assert "Moving both closer by the same amount" in text


def test_knowledge_database_html_explains_integration_moments():
    html = _strip_base64_images(build_knowledge_database_html())
    assert "How integration computes gross, background, and net" in html
    assert "centroid = &Sigma;(x&middot;y) / &Sigma;y" in html


def test_knowledge_database_html_figure_numbers_and_cross_references():
    html = _strip_base64_images(build_knowledge_database_html())
    assert "see Figure 4 -- unless you" in html
    assert "Figure 4. Three peaks fit together" in html
    assert "Figure 6. Linear vs. quadratic calibration" in html
    assert "area = &Sigma;y" in html
    assert "&sigma;&sup2; = &Sigma;((x&minus;centroid)" in html


def test_howto_loading_section_lists_every_readable_format():
    """The count in the prose is part of the claim: adding a reader
    without updating it leaves the page quietly wrong about what the
    app can open."""
    html = build_howto_html()
    assert "five supported formats" in html
    for extension in (".txt", ".spe", ".spk", ".n42", ".lzs"):
        assert f"<b>{extension}</b>" in html


def test_howto_saving_section_notes_n42_is_read_only():
    html = build_howto_html()
    # Scoped to the "3. Saving a spectrum" section specifically -- a bare
    # `"read-only" in html` check could pass from unrelated prose
    # elsewhere on the page.
    saving_section = html.split("<h3>3. Saving a spectrum</h3>")[1].split("<h3>")[0]
    assert "<b>.n42</b>" in saving_section
    assert "<b>.lzs</b>" in saving_section
    assert "read-only" in saving_section
    # Guards against the specific stale claim this test was added to fix:
    # saving no longer supports "the same" formats as reading now that
    # reading also accepts the (write-unsupported) .n42 format.
    assert "the same three formats" not in html


def test_howto_html_documents_matrix_analysis():
    html = build_howto_html()
    # Matched on the TITLE, not the number: pinning the number turns every
    # inserted section into a spurious failure here, and the number is
    # covered properly by test_howto_section_numbering_is_sound below.
    assert "Matrix analysis</h3>" in html
    assert "Open Matrix" in html
    assert "Ctrl+Shift+O" in html.replace("&#43;", "+")


def test_howto_html_documents_matrix_panel_fit_integrate_calibrate():
    html = build_howto_html()
    # Ctrl+F/Ctrl+I/Ctrl+L/Ctrl+= are also used elsewhere on the page (main
    # window fit/calibrate/zoom), so a bare substring check on those alone
    # would pass even if the matrix panel's own section were never written.
    # <kbd>C</kbd>/<kbd>G</kbd> and the "Matrix panel" table heading are
    # unique to the new content, so they're what actually prove it exists.
    assert "<h3>Matrix panel</h3>" in html
    assert "<kbd>C</kbd>" in html
    assert "<kbd>G</kbd>" in html
    assert "<kbd>Ctrl+F</kbd>" in html
    assert "<kbd>Ctrl+I</kbd>" in html
    assert "<kbd>Ctrl+L</kbd>" in html
    assert "<kbd>Ctrl+=</kbd>" in html


def test_howto_html_documents_clear_marks_button():
    html = build_howto_html()
    assert "Clear Marks" in html
    # Specific behavior, not just the button's name -- pins down that it
    # clears both mark types together and leaves fit marks/committed
    # fits/an already-activated cut alone, matching what
    # matrix_panel.py's _clear_marks -> MatrixCutController.clear ->
    # MatrixCutState.reset actually does (cut_region, bg_regions, and
    # both pending clicks; nothing on fit_controller's state).
    assert "resets the cut region and every" in html
    assert "fit marks, committed fits, and any" in html


def test_knowledge_database_explains_2d_matrix_concepts():
    html = _strip_base64_images(build_knowledge_database_html())
    assert "projection" in html.lower()
    assert "cut" in html.lower() or "gate" in html.lower()
    assert "coincidence" in html.lower()


def _rendered_text(html):
    """Visible text only. Asserting against raw HTML gives false
    positives -- an audit of this page found "n/a" and "progress"
    apparently present when neither appeared in anything a reader sees
    (one matched inside markup, the other only ever meant "in-progress
    marks")."""
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", _strip_base64_images(html)))


def test_knowledge_database_explains_an_n_a_uncertainty():
    # Fits can report "± n/a" for a parameter the data does not
    # constrain (peak_fit._uncertainties_from -> fit_mode._err_text).
    # Before this the page never mentioned it, so a user meeting "n/a"
    # in the Fit Results panel had nothing to consult.
    text = _rendered_text(build_knowledge_database_html())
    assert "n/a" in text
    assert "did not constrain" in text
    # ... and the actionable part: which parameters, and what to do.
    assert "left tail" in text.lower()
    assert "unchecking" in text
    # ... and that the fit itself is still valid.
    assert "not a failed fit" in text


def test_knowledge_database_explains_the_degenerate_fit_refusal():
    # The other branch: peak parameters undetermined is still a hard
    # failure, and the message names peaks. The page should say why and
    # what to change.
    text = _rendered_text(build_knowledge_database_html())
    assert "cannot be separated" in text
    assert "same position" in text


def test_knowledge_database_documents_the_export_forms_of_an_unknown_error():
    # A text report writes "± n/a"; the .jsonl auto-log writes null so
    # the file stays valid JSON (fit_export._format_err / _json_safe).
    text = _rendered_text(build_knowledge_database_html())
    assert "_fits.jsonl" in text
    assert "null" in text


def test_howto_documents_the_matrix_loading_progress_window():
    # main_window._load_matrix_with_progress shows a QProgressDialog
    # labelled "Reading matrix..." and keeps the window responsive.
    text = _rendered_text(build_howto_html())
    assert "Reading matrix" in text
    assert "responsive" in text


def test_howto_documents_drag_panning():
    # main_window._pan_to / matrix_panel._pan_to: a drag keeps the X span
    # and rescales Y to what is visible. Since v4.0.1 either button does
    # it, so the page no longer says "right mouse button" in the passage
    # that describes the gesture -- it says so only where the right
    # button's extra behaviour (panning even with a marking key held)
    # differs from the left's.
    text = _rendered_text(build_howto_html())
    assert "keeps its width" in text
    assert "rescales" in text
    assert "The right button pans regardless" in text


def test_howto_says_ctrl_c_clears_cut_marks_in_the_matrix_panel():
    # matrix_panel._clear_everything now clears cut/background marks too.
    text = _rendered_text(build_howto_html())
    assert "Clear the cut and background marks" in text
    assert "Clear Marks" in text


def test_knowledge_database_explains_gate_width_weighting():
    # matrix_cut.compute_cut: net = cut - (N_cut / N_bg) * sum bg, where
    # the N terms are the channels actually summed, counted inclusively.
    text = _rendered_text(build_knowledge_database_html())
    assert "gate-width weighting" in text
    assert "net[ch]" in text
    # The worked example and the inclusive-counting rule, both of which a
    # reader needs to reproduce the number themselves.
    assert "40/20" in text
    assert "51 channels, not" in text


def test_knowledge_database_explains_background_regions_at_the_matrix_edge():
    # This paragraph used to WARN that an overhanging band under-subtracts,
    # because the width came from the marks while the counts came from the
    # data that exists. Both now come from the channels actually summed
    # (matrix_cut.compute_cut), so the page has to describe a rule that
    # holds rather than a trap to avoid -- otherwise it tells the reader to
    # fear something that no longer happens.
    text = _rendered_text(build_knowledge_database_html())
    assert "Both halves of the ratio count the same channels" in text
    assert "the subtraction stays correct" in text
    # The two edge behaviours the code actually implements.
    assert "contributes nothing at all" in text
    assert "no subtraction is performed" in text


def test_knowledge_database_explains_that_overlapping_bands_count_once():
    # matrix_cut.merge_regions merges overlapping regions, so a channel
    # covered twice is summed and counted once. Worth stating because the
    # accident that produces it -- a wide band with a narrower one inside
    # -- is easy and its effect on the result is not obvious.
    text = _rendered_text(build_knowledge_database_html())
    assert "Overlapping bands are counted once" in text
    assert "summed once and counted once" in text


def test_knowledge_database_records_both_intentional_tv_divergences():
    # The page must scope its TV-parity claim to where parity actually
    # holds -- fully-inside, non-overlapping bands -- and name both
    # deliberate differences, rather than claiming blanket parity or
    # mentioning only one of them.
    text = _rendered_text(build_knowledge_database_html())
    assert "do not\noverlap" in text or "do not overlap" in text
    assert "both are deliberate" in text
    assert "TV" in text
    # The rule's actual provenance, so a reader comparing against either
    # program knows which one this follows.
    assert "HDTV" in text


def test_knowledge_database_documents_root_file_support():
    # root_io / root_dialog: a ROOT file is a directory tree, so opening it
    # asks twice. The page must also state the two refusals, since a user
    # meeting them needs to know they are deliberate.
    text = _rendered_text(build_knowledge_database_html())
    assert "ROOT files" in text
    assert "directory tree" in text
    assert "asks twice" in text
    # 6.3.0: the axis is the histogram's channel scale, shown the HDTV way,
    # and never switched on as an energy calibration.
    assert "as ROOT and HDTV" in text
    assert "never switched on as an" in text
    assert "Bins and channels" in text
    assert "channel = offset + width" in text
    # The refusals, and that reading is one-way.
    assert "fractional" in text
    assert "non-uniform bin widths" in text
    assert "Nothing is written back" in text


def test_knowledge_database_documents_saving_and_reloading_work():
    # fit_persist: restore vs re-run is a real choice, and the reason it
    # matters is that v4.0.0 changed the numbers.
    text = _rendered_text(build_knowledge_database_html())
    assert "Saving and reloading your work" in text
    assert "shows exactly what was reported" in text
    assert "changed how peak areas" in text
    # Schema versioning, so old files keep opening.
    assert "schema version" in text
    # Reload, and why a length change clears the marks.
    assert "Reload Spectrum" in text
    assert "anchored to bin numbers" in text


def test_knowledge_database_documents_the_export_formats():
    text = _rendered_text(build_knowledge_database_html())
    assert "Exporting results" in text
    assert ".csv" in text and ".tex" in text
    # The two details a user would otherwise be caught by.
    assert "empty cell" in text
    assert "Areas are never converted" in text


def test_knowledge_database_documents_calibrating_from_fitted_peaks():
    # X3. The two things a user would otherwise get wrong: why the list is
    # in channels, and that the residual is what says whether to trust it.
    text = _rendered_text(build_knowledge_database_html())
    assert "Calibrating from fitted peaks" in text
    assert "circular" in text
    assert "worst residual" in text
    assert "assigned to the wrong line" in text
    # And that the bare minimum is an interpolation, not a fit.
    assert "interpolation rather than a fit" in text


def test_howto_shortcut_table_lists_every_shortcut_the_app_registers():
    """The hand-maintained list above cannot catch a NEW shortcut going
    undocumented -- it only checks what somebody remembered to add. F5
    (Reload Spectrum) shipped in v4.0.0 and was missing from the HowTo
    entirely until this test was written.

    Compares the page against what main_window/matrix_panel/fit_mode
    actually call setShortcut() with, so a future shortcut cannot be
    added to the app and silently left out of the docs.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    registered = set()
    for name in ("main_window.py", "matrix_panel.py", "fit_mode.py"):
        registered |= set(re.findall(
            r'setShortcut\("([^"]+)"\)', (root / name).read_text(encoding="utf-8")
        ))
    assert registered, "found no shortcuts at all -- the pattern must have gone stale"

    html = build_howto_html()
    documented = set(re.findall(r"<kbd>([^<]+)</kbd>", html))
    missing = sorted(registered - documented)
    assert not missing, f"shortcuts registered but not documented in the HowTo: {missing}"


def test_howto_documents_the_v400_features():
    # The HowTo was never updated for v4.0.0 -- every one of these was
    # absent while the Knowledge Database covered them all, so a user
    # looking for "how do I open a ROOT file" found nothing.
    text = _rendered_text(build_howto_html())
    for term in ("Open ROOT File", "Reload Spectrum", "Save Fits",
                 "Load Fits", "Calibrate from Fitted Peaks", "Fit background"):
        assert term in text, f"HowTo does not mention {term!r}"
    # The export formats, and the two details that catch people out.
    assert ".csv" in text and ".tex" in text
    assert "empty cell" in text
    assert "worst residual" in text


def test_help_pages_document_multi_gate_cuts():
    """This shipped half-finished: compute_cut summed several gates but the
    panel could only ever mark one, so the CHANGELOG claimed a feature the
    user could not reach. Now that it works, both pages must say so -- the
    HowTo for how to mark them, the KB for what summing gates means."""
    howto = _rendered_text(build_howto_html())
    kb = _rendered_text(build_knowledge_database_html())

    assert "any number of regions allowed" in howto
    assert "as many gates as you want" in howto
    assert "Gating on more than one peak" in kb
    assert "totals across all of them" in kb
    # The caveat that decides whether it is a good idea.
    assert "contaminant" in kb
    assert "counted once" in kb


def test_howto_documents_left_drag_panning():
    """v4.0.1. The page previously said outright that "the left button is
    unaffected -- it is what places fit marks", which is now false in the
    common case. Both the main-window and matrix-panel passages have to
    move, or one of them keeps telling the user the old story."""
    text = _rendered_text(build_howto_html())

    assert "either mouse button" in text
    assert "left button is unaffected" not in text
    # The precedence rule, which is what stops it feeling unpredictable.
    assert "Marking always takes precedence" in text
    assert "stands aside while the plot toolbar" in text
    # And the matrix panel passage, not just the main-window one.
    assert text.count("either mouse button") >= 2


# ---------------------------------------------------------------------------
# v4.1.0: the audit fixes changed what several reported numbers mean, so the
# Knowledge Database has to say so. Rendered text only -- see _rendered_text.
# ---------------------------------------------------------------------------


def test_knowledge_database_no_longer_claims_the_net_total_is_quadrature():
    """The net total's uncertainty is propagated through the covariance
    now. The page used to state the old formula outright, and a stale
    formula in the physics documentation is worse than none."""
    text = _rendered_text(build_knowledge_database_html())
    assert "with their uncertainties combined in quadrature" not in text
    assert "whole covariance matrix in one step" in text
    assert "anti" in text and "correlated" in text


def test_knowledge_database_explains_why_a_derived_spectrum_is_not_sqrt_n():
    text = _rendered_text(build_knowledge_database_html())
    assert "var(net[ch])" in text
    # The three operations that transform it, each named.
    assert "scale it by the square of the factor" in text
    assert "adds together the variances" in text
    # And the counter-intuitive consequence, stated plainly.
    assert "larger" in text


def test_knowledge_database_cross_reference_resolves_to_a_real_section():
    """The integration section points the reader at a named section. A
    dangling pointer in help text is invisible until a user follows it."""
    import re

    html = build_knowledge_database_html()
    headings = {
        re.sub(r"<[^>]+>", "", h).strip()
        for h in re.findall(r"<h2[^>]*>(.*?)</h2>", html, re.S)
    }
    assert "Why a cut&#39;s uncertainty is not &radic;N" in headings or \
           "Why a cut's uncertainty is not &radic;N" in headings, headings
    text = _rendered_text(html)
    assert "uncertainty is not" in text


def test_knowledge_database_says_integration_can_use_a_propagated_variance():
    text = _rendered_text(build_knowledge_database_html())
    assert "uses that real variance instead" in text
    assert "negative" in text


def test_knowledge_database_documents_the_weighted_calibration():
    text = _rendered_text(build_knowledge_database_html())
    assert "&plusmn; ch" in text or "± ch" in text
    assert "shows a dash instead of a number" in text
    assert "slope and its uncertainty" in text


def test_knowledge_database_explains_the_capped_tail_beta():
    """v4.1.0 S7: beta is bounded above now, and a user who sees it sitting
    exactly on the bound needs to know that means 'no tail here to measure'
    rather than a measurement."""
    text = _rendered_text(build_knowledge_database_html())
    assert "Why &beta; is capped" in text or "Why \u03b2 is capped" in text
    assert "no tail here to measure" in text
    # And the cross-reference it makes must resolve.
    import re
    headings = {
        re.sub(r"<[^>]+>", "", h).strip()
        for h in re.findall(r"<h2[^>]*>(.*?)</h2>", build_knowledge_database_html(), re.S)
    }
    assert any("uncertainty reads" in h for h in headings), headings


def test_howto_section_numbering_is_sound():
    """Numbered sections run 1..N with no gaps or duplicates, and every
    cross-reference of the form "12. Some Title" names the section that
    actually carries that number.

    Both halves earned their place. Inserting Go To as section 12 left two
    sections numbered 13 until it was caught; and two references had long
    read "11. Matrix analysis" while that section had drifted to 13, which
    nothing checked.
    """
    import re

    html = build_howto_html()
    numbered = re.findall(r"<h3>(\d+)\.\s*([^<]+)</h3>", html)
    numbers = [int(n) for n, _ in numbered]
    assert numbers, "no numbered sections found"
    assert numbers == sorted(numbers), f"sections out of order: {numbers}"
    assert len(numbers) == len(set(numbers)), f"duplicate section numbers: {numbers}"
    assert numbers == list(range(1, len(numbers) + 1)), f"gap in numbering: {numbers}"

    by_number = {n: title.strip().lower() for n, title in numbered}
    for number, title in re.findall(r'"(\d+)\.\s*([^"]+)"', html):
        actual = by_number.get(number)
        assert actual is not None, f'reference to "{number}. {title}" but no such section'
        assert actual == title.strip().lower(), (
            f'reference says "{number}. {title.strip()}" but section {number} '
            f'is "{actual}"'
        )


# ---------------------------------------------------------------------------
# v4.1.1: how the background is determined, what Ctrl+B previews, and what a
# committed fit draws. Rendered text only -- see _rendered_text.
# ---------------------------------------------------------------------------


def test_kb_explains_how_the_background_line_is_determined():
    text = _rendered_text(build_knowledge_database_html())
    assert "drawn through those two points" in text
    # The distinction that makes its uncertainty exact rather than
    # approximate, and which a reader could easily assume the other way.
    assert "not a least-squares fit" in text


def test_kb_says_ctrl_b_is_a_preview_and_needs_only_the_bg_regions():
    text = _rendered_text(build_knowledge_database_html())
    assert "needs only the two background regions marked" in text
    assert "nothing else -- no fit region" not in text
    assert "nothing is fitted, computed or stored" in text


def test_kb_says_ctrl_b_ignores_the_fit_background_checkbox():
    """The user asked how Ctrl+B differs with "Fit background" on. It does
    not: toggle_background_preview never reads the checkbox. Documenting the
    non-interaction is the point. What does change the line is a fit region
    with no peaks: then it is Integration's."""
    from fit_mode import FitModeState

    text = _rendered_text(build_knowledge_database_html())
    assert "is not affected by the" in text
    assert "shows the same line whether that box is ticked or not" in text
    assert "always shows this same two-point line" not in text
    assert "a fit region marked but no peaks" in text
    assert "the line Integration fits" in text
    state = FitModeState()
    assert not state.preview_is_for_integration()
    state.fit_region = (10, 20)
    assert state.preview_is_for_integration()
    state.peak_positions = [15]
    assert not state.preview_is_for_integration()


def test_kb_describes_what_a_committed_fit_draws():
    text = _rendered_text(build_knowledge_database_html())
    for element in ("dashed background line", "faint shaded band",
                    "total model curve"):
        assert element in text, element
    # The band appears in BOTH modes -- only its source differs. Saying it
    # only appears with the checkbox on would be wrong.
    assert "band is drawn either way" in text


def test_kb_band_is_narrowest_between_the_regions_not_at_them():
    """Measured: for regions whose means are known to +-2.1 and +-2.4
    counts, the band closes to +-1.6 BETWEEN them. The page (and a code
    comment) previously claimed it was narrowest AT the two regions."""
    text = _rendered_text(build_knowledge_database_html())
    assert "narrowest at the two background regions" not in text
    assert "narrowest point is between the regions" in text


def test_kb_does_not_explain_the_fit_background_checkbox_twice():
    """One control, one explanation. A second section covering the same
    checkbox was written and dropped before commit -- two explanations of
    one control drift apart."""
    html = build_knowledge_database_html()
    import re

    headings = re.findall(r"<h2[^>]*>(.*?)</h2>", html, re.S)
    about_checkbox = [h for h in headings if "Fit background" in h or "fit background" in h]
    assert len(about_checkbox) <= 1, f"more than one section on the checkbox: {about_checkbox}"



def test_kb_says_what_the_optimiser_is_fitted_against_in_each_mode():
    """The mechanical heart of the difference: unticked fits the residual
    left after subtracting the two-point line, ticked fits the raw counts
    with the line as two more free parameters."""
    text = _rendered_text(build_knowledge_database_html())
    assert "fitted against the residual" in text
    assert "fitted against the raw counts" in text
    assert "the background has no free parameters and cannot move" in text


def test_kb_says_the_two_point_line_seeds_both_modes():
    """Easy to assume the line is only computed when the box is unticked.
    It is computed either way -- it seeds the peak amplitudes and widths
    in both."""
    text = _rendered_text(build_knowledge_database_html())
    assert "it is what seeds the peak" in text


def test_kb_explains_why_the_background_level_is_quoted_at_the_region_middle():
    """The page already stated the fact. Without the reason it reads as an
    arbitrary display choice, when it is what keeps the two background
    parameters independently determinable."""
    text = _rendered_text(build_knowledge_database_html())
    assert "almost perfectly anti-correlated with the slope" in text
    assert "converted back to an ordinary line" in text


def test_howto_documents_source_file_assignment():
    """Specific multi-word substrings, matching this file's convention, so
    a partial revert cannot hide behind generic wording."""
    html = build_howto_html()
    assert "Load source..." in html
    assert "Suggest remaining" in html
    # The two-anchor requirement and the ambiguity rule are the two facts
    # a user cannot guess from the UI.
    assert "closer than half the distance to the runner-up" in html
    assert "stay blank rather than guessed" in html


def test_knowledge_database_documents_the_sou_format_and_matching_rule():
    html = build_knowledge_database_html()
    # The four columns, in order, as the file actually carries them.
    assert "energy in keV" in html
    assert "relative intensity" in html
    # The intensity scale is per-file: co56.sou peaks at 100000 and
    # na24.sou at 1000, so the page must not promise 10000 universally.
    assert "not comparable between" in html
    # Why two anchors are needed at all.
    assert "requires a channel-to-" in html
    # The rule, and the two consequences that follow from it.
    assert "closer than half the distance to the" in html
    assert "is never" in html and "suggested for a second peak" in html
    assert "neither receives it" in html


def test_knowledge_database_warns_that_suggestions_are_not_identifications():
    """The honest caveat: an unambiguous match can still be the wrong
    line if the anchors were misidentified."""
    html = build_knowledge_database_html()
    assert "not an identification" in html
    assert "wrong line if the provisional anchors" in html


def test_help_documents_that_switching_source_drops_old_guesses():
    """Behaviour a user cannot see coming, in both pages."""
    assert "loading a different source file" in build_howto_html()
    kb = build_knowledge_database_html()
    assert "Loading a <b>different source file</b> clears" in kb
    assert "calibrate\nagainst the source you had just rejected" in kb


def test_help_documents_the_calibration_workflow():
    """Fragments unique to the new sections.

    An earlier version asserted "strongest line" and "100", both of which
    a pre-existing sentence elsewhere already satisfied ("normalise the
    strongest line to 10000" contains "100"), so the whole CalEnEff
    section could be deleted with the test still green.
    """
    howto = build_howto_html()
    assert "Finish and save for CalEnEff" in howto
    assert "its own width comes back blank" in howto

    kb = build_knowledge_database_html()
    # The restore rule, the export, and the chi-squared caveat, each by a
    # phrase that appears nowhere else on the page.
    assert "within that peak" in kb and "FWHM" in kb
    assert "normalised to <b>100</b>" in kb
    assert "efficiency curve" in kb
    assert "unweighted" in kb
    assert "no degrees of freedom" in kb


def test_help_documents_the_new_results_columns():
    kb = build_knowledge_database_html()
    # Short single-line fragments: the HTML is wrapped, so an assertion
    # on a whole sentence silently matches nothing.
    assert "1332.49(12)" in kb          # the notation, explained
    assert "352.72" in kb               # the capped form, uncertainty dropped
    assert "661.66(3)" in kb            # the capped form, uncertainty kept
    assert "capped at two decimals" in kb
    # Not the bare word "tooltip" -- three unrelated pre-existing mentions
    # already satisfy that.
    assert "gross and net areas" in kb


def test_help_does_not_still_describe_the_dropped_column():
    """The '#' column and the old uncooked example are gone from the
    app; documentation that still describes them is worse than none."""
    kb = build_knowledge_database_html()
    assert "<b>#</b>" not in kb
    assert "352.7217(14)" not in kb


def test_help_says_the_calibration_plot_is_live():
    howto = build_howto_html()
    assert "redraws after every change" in howto


def test_help_documents_the_include_exclude_tick():
    """Short single-line fragments: the HTML is wrapped, so asserting on a
    whole sentence silently matches nothing."""
    howto = build_howto_html()
    assert "unticking it leaves that point out" in howto
    assert "hollow marker" in howto
    # Two different answers for two different things, and the page has to
    # give both: the export offered from this dialog writes an excluded
    # point, and the refit an automatic run makes does not.
    assert "excluded point anyway" in howto
    assert "leaves it out" in howto


def test_help_says_the_residual_strip_is_scaled_to_the_fit():
    howto = build_howto_html()
    assert "scaled to the points the fit was made" in howto
    assert "outside the strip" in howto


def test_help_says_an_unticked_line_is_not_refitted():
    howto = build_howto_html()
    assert "visibly present and" in howto
    assert "still ticked is refitted" in howto
    assert "left out of this pass" in howto
    assert "still claims its own peak" in howto

# ---------------------------------------------------------------------------
# v5.1.0: automatic calibration. Rendered text or short single-line
# fragments only -- the help HTML is line-wrapped, so a whole sentence
# asserted against the raw HTML silently matches nothing.
# ---------------------------------------------------------------------------


def test_howto_documents_automatic_calibration():
    html = build_howto_html()
    assert "Automatic calibration</h3>" in html
    # The Operations-menu table row, in the table and not just the prose.
    assert "<td><kbd>Ctrl+Shift+L</kbd></td><td>Automatic Calibration...</td>" in html
    text = _rendered_text(html)
    assert "Load source..." in text
    assert "The count of peaks found updates" in text
    # Both halves of the append decision, and the honest fallback.
    assert "Fits already on the spectrum are kept" in text
    assert "how many were there before" in text
    assert "fitted but unassigned" in text
    assert "it never guesses" in text
    assert "set aside for an" in text


def test_knowledge_database_explains_how_lines_are_identified():
    text = _rendered_text(build_knowledge_database_html())
    assert "How automatic calibration identifies the lines" in text
    assert "ten strongest peaks" in text
    assert "fifteen strongest lines" in text
    assert "explains the most peaks wins" in text
    # The width rule the Ra-226 failure taught, and every refusal.
    assert "width expected at its channel" in text
    from auto_calibrate import WIDTH_OUTLIER_RATIO
    assert WIDTH_OUTLIER_RATIO == 2.0 and "twice the expected width" in text
    assert "three times the expected width" not in text
    assert "fitted area is negative" in text
    assert "fewer than four peaks" in text
    assert "more than five percent" in text
    assert "three of the five strongest" in text


def test_howto_cross_references_survived_the_renumbering():
    """Inserting section 12 pushed Go To, View options and Matrix analysis
    down by one; the two references to Matrix analysis by number, one on
    each page, had to follow. The numbering test above covers the HowTo
    page; the Knowledge Database reference is checked here because
    nothing else looks at it."""
    howto = build_howto_html()
    assert "<h3>12. Automatic calibration</h3>" in howto
    assert "<h3>15. Matrix analysis</h3>" in howto
    assert '"14. Matrix analysis"' not in howto
    kb = build_knowledge_database_html()
    assert '"15. Matrix analysis"' in kb
    assert '"14. Matrix analysis"' not in kb



def test_help_documents_individual_fits_and_the_efficiency_test():
    """Short single-line fragments -- the HTML is wrapped."""
    howto = build_howto_html()
    assert "on its own, with its own" in howto
    assert "already unticked" in howto
    assert "refitted" in howto
    kb = build_knowledge_database_html()
    assert "The areas have to agree too" in kb
    assert "Each peak is fitted alone" in kb
    assert "a factor of 5.7" in kb


def test_help_no_longer_describes_grouped_fits():
    howto = build_howto_html()
    assert "fitted together as one multiplet" not in howto
    assert "groups skipped" not in howto


def test_help_explains_the_two_terms_in_the_calibration_chi_squared():
    kb = _strip_base64_images(build_knowledge_database_html())
    assert "two parts, added in quadrature" in kb
    assert "column of a" in kb          # the .sou dE column
    assert "typed by hand has no dE" in kb


def test_help_says_what_a_large_calibration_chi_squared_means():
    """The question this text exists to answer: the number is large, is
    the calibration broken? It is not, and the page has to say so and
    say what to judge instead."""
    kb = _strip_base64_images(build_knowledge_database_html())
    assert "does not mean the calibration failed" in kb
    assert "worst residual" in kb
    assert "within their own errors" in kb
    assert "detector" in kb and "non-linearity" in kb


def test_help_documents_the_step_checkbox():
    howto = build_howto_html()
    assert "<b>Step</b> adds the smoothed" in howto
    assert "not counted in the peak" in howto
    assert "The three go together" in howto


def test_help_explains_why_the_shape_options_belong_together():
    kb = _strip_base64_images(build_knowledge_database_html())
    assert "Why the shape options belong together" in kb
    assert "fitted together" in kb
    assert "the tail is the only component that can reach it" in kb


def test_help_gives_the_step_formula_and_says_it_is_background():
    kb = _strip_base64_images(build_knowledge_database_html())
    assert "erfc(w)/2" in kb
    assert "excluded from the reported volume" in kb


def test_help_says_what_a_large_reduced_chi_squared_means_for_a_fit():
    """The question that opened 5.2.0. The page has to distinguish a
    strong peak, where a large value is expected, from a weak one, where
    it is a symptom worth chasing."""
    kb = _strip_base64_images(build_knowledge_database_html())
    assert "What a large reduced chi-squared means for a fit" in kb
    assert "is not a failed fit" in kb
    assert "rises with peak strength" in kb
    assert "uncertainties</i> are optimistic" in kb
    # and the weak-peak case, which is the opposite advice
    assert "neighbouring peak that" in kb


def test_help_says_the_source_files_ship_with_the_program():
    """5.2.3 packages ten .sou files and opens the dialog on them. The help
    told users to go and find a file, which was the only accurate reading
    before and is wrong now. 7.0.1 adds na22.sou, so the number is read
    from what actually ships rather than written down here.

    The fragments are deliberately short and single-line: this file is
    hand-wrapped HTML, so a sentence-length anchor spans a newline and
    matches nothing, passing whatever the page actually says.
    """
    from bundled_sources import bundled_source_files

    words = {10: "Ten", 11: "Eleven", 12: "Twelve"}
    shipped = len(bundled_source_files())
    assert shipped in words, shipped
    howto = build_howto_html()
    kb = build_knowledge_database_html()
    assert f"{words[shipped]} of these ship with SpectraTools" in howto
    assert f"{words[shipped]} come with the program" in kb
    # Every shipped nuclide is named in the HowTo's list ("na22.sou" is
    # "Na-22").
    for path in bundled_source_files():
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        m = re.match(r"([a-z]+)(\d+)$", stem)
        if m is None:
            # A detector-specific list such as 152Eu_LaBr.sou is named
            # by its file name, which is what tells it apart.
            assert f"<code>{name}</code>" in howto, name
            continue
        nuclide = f"{m.group(1).capitalize()}-{m.group(2)}"
        assert nuclide in howto, nuclide
    # Control: a count that is not shipped is not claimed.
    others = [w for n, w in words.items() if n != shipped]
    assert not any(f"{w} of these ship" in howto for w in others)


def test_help_documents_both_reasons_a_peak_is_skipped_on_export():
    """v5.2.4 made CalEnEff's zero-uncertainty rule an enforced second
    skip reason and added an outright refusal on non-finite values. The
    page described only the first reason, so a reader would conclude that
    every peak with a matched source line gets exported."""
    kb = build_knowledge_database_html()
    assert "Two things get a peak" in kb
    assert "refuses outright" in kb


def test_help_says_the_residual_strip_draws_error_bars():
    """The page explained the two-part uncertainty for the reduced
    chi-squared without saying the strip now draws it, which is the thing
    that makes the strip readable at a glance."""
    kb = build_knowledge_database_html()
    assert "draws this same quantity as an error bar" in kb


def _flat(html):
    """HTML with its line wrapping removed.

    Assertions on phrases must not depend on where the source happened to
    wrap a line -- "Monte Carlo mean" is one string to a reader and two to
    a substring search if a newline falls between the words.
    """
    import re

    return re.sub(r"\s+", " ", html)


# --- the efficiency calibration (6.0.0) ---------------------------------
#
# These assert on content that can ONLY come from the new sections. The
# obvious versions -- "efficiency" appears, "KRF" appears, "relative"
# appears -- all passed BEFORE a word was written, because the CalEnEff
# export documentation already used those words. A help test that passes
# against the help you have not written yet is worse than no test.


def test_the_knowledge_database_explains_the_efficiency_calibration():
    """Every claim in the help is verified against the source, because this
    project has repeatedly found plausible help prose to be subtly wrong."""
    from help_content import build_knowledge_database_html

    html = build_knowledge_database_html()
    lowered = _flat(html).lower()

    assert "Radware" in _flat(html), "the second model is not described"
    assert "monte carlo mean" in lowered, (
        "the help must say the reported value is the MC mean, not the best "
        "fit -- that is the difference between this and CalEnEff")
    assert "10,000" in _flat(html) or "10000" in _flat(html), "the iteration count"
    assert "zero" in lowered and "finite" in lowered, (
        "the rule for bins the curve cannot be evaluated at")


def test_the_knowledge_database_says_the_efficiency_is_not_absolute():
    """The one thing a reader can act wrongly on. Stating it is the point of
    the section, so it gets an assertion of its own rather than riding along
    inside a broader one."""
    from help_content import build_knowledge_database_html

    lowered = _flat(build_knowledge_database_html()).lower()
    assert "not an activity calibration" in lowered or (
        "absolute scale" in lowered and "arbitrary" in lowered), (
        "the help does not warn that the corrected spectrum's absolute "
        "scale is arbitrary")


def test_the_howto_covers_the_efficiency_workflow():
    """Asserts on the controls' exact labels, which nothing else in the
    help contains. Merely checking for the word "efficiency" passed before
    this feature existed.

    The labels are read from the dialog rather than written out here, so
    renaming a button in the UI fails this test instead of quietly leaving
    the help describing a control that no longer exists -- which is exactly
    what happened to "Apply to active spectrum", a button removed in 6.0.11
    after the 6.0.2 target list made it a mislabelled duplicate.
    """

    html = _flat(build_howto_html())
    assert "Auto MC Efficiency Calibration" in html, (
        "the HowTo does not name the button that starts the calibration")
    for label in ("Apply to:", "Apply to all", "Show Efficiency"):
        assert label in html, (
            "the HowTo does not mention %r, a control the user has to find"
            % label)


def test_the_howto_states_the_low_energy_floor():
    """The correction silently zeroes part of every corrected spectrum. A
    user who does not know that has no way to tell it from a detector with
    no low-energy response."""
    from efficiency_apply import ZEROED_BELOW_KEV

    html = _flat(build_howto_html())
    assert "%g keV" % ZEROED_BELOW_KEV in html, (
        "the HowTo does not say where the correction stops")


def test_the_howto_names_no_control_the_dialog_does_not_have():
    """The other direction, and the one that actually rots: help outliving
    the button it describes. Checked against the dialog's own source rather
    than a list repeated here."""
    import io as _io


    source = _io.open("efficiency_dialog.py", encoding="utf-8").read()
    html = _flat(build_howto_html())
    for label in ("Apply to active spectrum",):
        if label in html:
            assert '"%s"' % label in source, (
                "the HowTo describes %r but the dialog no longer has it"
                % label)


def test_these_checks_would_have_failed_before_the_feature():
    """Control. The prose already in the help for the CalEnEff export uses
    the words "efficiency", "KRF" and "relative", so assertions built on
    those alone cannot distinguish the new sections from the old ones. This
    pins that the markers above are genuinely new.
    """
    from help_content import build_knowledge_database_html

    # Present before 6.0.0 -- useless as evidence.
    assert "efficiency" in _flat(build_knowledge_database_html()).lower()
    assert "efficiency" in _flat(build_howto_html()).lower()

    # Introduced by 6.0.0 -- the markers the tests above actually use.
    for marker in ("Radware", "Monte Carlo mean"):
        assert marker.lower() in _flat(build_knowledge_database_html()).lower()
    assert "Auto MC Efficiency Calibration" in _flat(build_howto_html())


def test_the_knowledge_database_explains_the_low_energy_floor():
    """The HowTo says the correction stops at 50 keV; this says why, and
    warns against reading the zeroed range as a measurement. A user who
    takes it for real detector behaviour has been actively misled."""
    from efficiency_apply import ZEROED_BELOW_KEV
    from help_content import build_knowledge_database_html

    html = _flat(build_knowledge_database_html())
    assert "%g keV" % ZEROED_BELOW_KEV in html, (
        "the Knowledge Database does not state the threshold")
    assert "not a measurement" in html, (
        "nothing warns that the zeroed range is not detector response")


def test_the_knowledge_database_explains_the_relative_scale():
    """Why a relative calibration works from a source of unknown strength:
    activity and live time are common to every point, so they rescale the
    curve without changing its shape."""
    from help_content import build_knowledge_database_html

    html = _flat(build_knowledge_database_html())
    assert "live time" in html, "the common-mode factors are not named"
    assert "photoelectric" in html, (
        "the KRF terms are stated without saying what they represent")


def test_the_howto_distinguishes_clearing_from_toggling_the_calibration():
    """Two Operations entries that sound alike and are not. Toggle keeps
    the coefficients and is its own undo; Clear discards them and cannot
    be reversed. Naming only one of them, or describing them in the same
    words, is worse than describing neither -- the user picks the
    irreversible one expecting the reversible one.
    """

    html = _flat(build_howto_html())
    assert "Clear Calibration" in html, (
        "the HowTo never names Clear Calibration")
    assert "Toggle Calibration Active" in html, (
        "the HowTo never names the entry Clear Calibration is confused with")
    assert "starting from scratch" in html, (
        "nothing says clearing cannot be undone")


def test_the_knowledge_database_gives_the_radware_function_explicitly():
    """The model is named in the summary and drawn on the plot, so a reader
    who wants to check a number, or reproduce the fit elsewhere, needs the
    formula rather than a description of it. Both reference energies, both
    fixed constants and the soft-minimum join are asserted because dropping
    any one of them leaves a formula that cannot be evaluated."""
    from help_content import build_knowledge_database_html

    html = _flat(build_knowledge_database_html())
    for piece in ("ln(E/100)", "ln(E/1000)", "min(f1, f2)", "max(f1, f2)"):
        assert piece in html, "the Radware function is missing %r" % piece
    assert "C = 0" in html and "G = 15" in html, (
        "the fixed constants are not stated, so the formula has free "
        "parameters the fit does not")


def test_the_knowledge_database_explains_the_uncertainty_band():
    """A band is only useful if the reader knows what it is a band OF. The
    three things that make it interpretable: where a point's own error comes
    from, that the band is a percentile of refits rather than a formula, and
    that Birge scaling widens it when the points disagree."""
    from help_content import build_knowledge_database_html

    html = _flat(build_knowledge_database_html())
    assert "15.87" in html and "84.13" in html, (
        "the band's percentiles are not stated")
    assert "Birge" in html, "Birge scaling is not explained"
    # The clamp is a documented deviation from the reference and changes
    # every band on a well-fitting calibration, so the reader has to be
    # told the scaling only ever widens -- see
    # test_the_birge_scaling_never_narrows_the_band.
    assert "only ever widens" in html, (
        "the Knowledge Database does not say that Birge scaling never "
        "narrows the band")
    assert "below" in html and "floored at 1" in html, (
        "the Knowledge Database does not explain that a Birge ratio below "
        "1 is still reported as measured")
    for piece in ("&sigma;N / N", "&sigma;I / I"):
        assert piece in build_knowledge_database_html(), (
            "the per-point error formula is missing %r" % piece)


def _baked_curves(grid):
    """The two curves the efficiency figures draw, on `grid`.

    The Radware divisor is part of reading the parameters: they describe
    eff*_EFF_RW_SCALE, exactly as EfficiencyFit.rw_params does. Dropping it
    puts the curve out by a factor of 600.
    """
    import numpy as np

    from efficiency import f_krf, f_radware_5p
    from help_figures import (_EFF_KRF, _EFF_RW, _EFF_RW_SCALE, _EFF_NORM)

    krf = f_krf(grid, *_EFF_KRF) * _EFF_NORM
    rw = f_radware_5p(grid, *_EFF_RW) / _EFF_RW_SCALE * _EFF_NORM
    return np.asarray(krf), np.asarray(rw)


def test_the_efficiency_figures_come_from_the_apps_own_models():
    """The stored parameters must still be what the app's own fit produces.

    This used to compare the two baked parameter sets against EACH OTHER
    and nothing else, which could not detect either going stale: a change
    to f_krf or f_radware_5p moves both curves together and the comparison
    still passes. It imported the very constants it was pinning. The stored
    inputs are baked too, so the honest check is to put them back through
    fit_efficiency and see whether the same curves come out.
    """
    import numpy as np

    from efficiency import f_krf, f_radware_5p, fit_efficiency
    from help_figures import _EFF_E, _EFF_Y, _EFF_DY

    E = np.array(_EFF_E)
    y = np.array(_EFF_Y)
    dy = np.array(_EFF_DY)
    grid = np.geomspace(120.0, 3200.0, 400)
    inside = (grid >= E.min()) & (grid <= E.max())

    krf_baked, rw_baked = _baked_curves(grid)
    assert np.all(np.isfinite(krf_baked))

    # I = 1, dI = 0 makes efficiency_points return exactly (y, dy), so this
    # is the real fitting path on the real stored inputs.
    fit = fit_efficiency(E, y, dy, np.ones_like(y), np.zeros_like(y))
    krf_live = f_krf(grid, *fit.krf_params)
    rw_live = f_radware_5p(grid, *fit.rw_params) / fit.rw_scale

    def worst(a, b, mask=None):
        if mask is not None:
            a, b = a[mask], b[mask]
        return float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)))

    # Measured 2026-09-22: 5.9e-05. The inputs are stored to five
    # significant figures, which is the floor here, so 1e-3 leaves ~17x.
    assert worst(krf_baked, krf_live) < 1e-3, (
        "the baked KRF figure parameters no longer reproduce from "
        "fit_efficiency (worst %.3e) -- the figure is stale"
        % worst(krf_baked, krf_live))

    # Radware only INSIDE the measured range, deliberately. Outside it the
    # flat direction described in tests/test_efficiency_fit.py leaves the
    # curve under-determined, and refitting lands somewhere else along it --
    # 8.8 relative on this data. Pinning that would be pinning where one
    # machine's optimizer stopped. Measured inside: 4.7e-03, so 2e-2.
    assert worst(rw_baked, rw_live, inside) < 2e-2, (
        "the baked Radware figure parameters no longer reproduce inside the "
        "measured range (worst %.3e) -- the figure is stale"
        % worst(rw_baked, rw_live, inside))

    # Kept from the original test: two fits to the same 23 points have to
    # agree where those points are. This is what catches a dropped
    # _EFF_RW_SCALE divisor, which leaves them a factor of 600 apart.
    assert worst(rw_baked, krf_baked, inside) < 0.10, (
        "the stored KRF and Radware curves disagree by %.1f%% inside the "
        "measured range; they are two fits to the same 23 points"
        % (100.0 * worst(rw_baked, krf_baked, inside)))


def test_that_figure_check_can_fail():
    """Control. Both assertions above compare a stored curve with a freshly
    fitted one, so they are only worth having if that comparison reacts to a
    curve that is wrong. Bending one side must be caught."""
    import numpy as np

    from efficiency import f_krf, fit_efficiency
    from help_figures import _EFF_E, _EFF_Y, _EFF_DY, _EFF_NORM, _EFF_KRF

    E = np.array(_EFF_E)
    y = np.array(_EFF_Y)
    dy = np.array(_EFF_DY)
    grid = np.geomspace(120.0, 3200.0, 400)

    fit = fit_efficiency(E, y, dy, np.ones_like(y), np.zeros_like(y))
    live = f_krf(grid, *fit.krf_params)
    bent = f_krf(grid, *_EFF_KRF) * _EFF_NORM * 1.02

    worst = float(np.nanmax(np.abs(bent - live) / np.abs(live)))
    assert worst > 1e-3, (
        "a 2%% error in the stored KRF curve scored only %.3e against the "
        "live fit, so the staleness check above is measuring nothing"
        % worst)


# --- The Birge ratio section ------------------------------------------------


def _birge_section():
    """The Knowledge Database's Birge section, flattened, up to the next h3."""
    import re

    from help_content import build_knowledge_database_html

    html = build_knowledge_database_html()
    start = html.find('<h3 id="the-birge-ratio-and-how-to-use-it">')
    assert start >= 0, "the Knowledge Database has no Birge ratio section"
    end = html.find("<h3", start + 1)
    return html[start:end if end > 0 else len(html)], re


def test_the_birge_section_cites_its_sources():
    """The user asked for a proper external reference. Both are pinned by
    their identifiers, since a citation that drifts to the wrong volume or
    page is worse than none -- it sends the reader somewhere else.

    A reference, NOT a link: the Knowledge Database has no external links by
    the user's own choice (docs/superpowers/specs/2026-07-30-help-menu-
    design.md), and test_knowledge_database_html_has_no_external_links
    holds it to that. The DOI is written as text, the way print cites."""
    section, _ = _birge_section()
    assert "10.1103/PhysRev.40.207" in section, "Birge 1932 DOI missing"
    assert "Phys. Rev.</i> <b>40</b>, 207 (1932)" in section
    assert "075021" in section and "5.2.2" in section, (
        "the PDG scale-factor reference (J. Phys. G 37, 075021, Sec. 5.2.2) "
        "is missing")


def test_the_birge_significance_table_matches_the_statistics():
    """The table says what range B falls in 95% of the time when the errors
    are exactly right. Those are chi-squared quantiles, so they are checked
    against the distribution itself: a hand-typed table that drifted would
    tell users a significant result was ordinary, or the reverse."""
    import numpy as np
    from scipy.stats import chi2

    section, re = _birge_section()
    rows = re.findall(
        r"<tr><td>(\d+)</td><td>([\d.]+) &ndash; ([\d.]+)</td></tr>", section)
    assert len(rows) >= 5, "the significance table is missing or malformed"
    for nu, lo, hi in rows:
        nu = int(nu)
        want_lo = np.sqrt(chi2.ppf(0.025, nu) / nu)
        want_hi = np.sqrt(chi2.ppf(0.975, nu) / nu)
        assert abs(float(lo) - want_lo) <= 0.006, (
            "nu=%d: table says B >= %s, the distribution gives %.3f"
            % (nu, lo, want_lo))
        assert abs(float(hi) - want_hi) <= 0.006, (
            "nu=%d: table says B <= %s, the distribution gives %.3f"
            % (nu, hi, want_hi))


def test_the_birge_table_check_can_fail():
    """Control for the test above: a deliberately wrong row must not pass
    the same comparison."""
    import numpy as np
    from scipy.stats import chi2

    nu, wrong_hi = 10, 1.60     # the real upper bound at nu=10 is 1.43
    assert abs(wrong_hi - np.sqrt(chi2.ppf(0.975, nu) / nu)) > 0.006


def test_the_birge_worked_examples_are_true():
    """The section reads two real reference fits against the table. Those
    sentences are claims about this program's output, so they are checked
    against it rather than trusted."""
    import numpy as np
    from scipy.stats import chi2

    from efficiency import fit_efficiency

    here = os.path.join(os.path.dirname(__file__), "fixtures", "caleneff")
    section, _ = _birge_section()

    d = np.loadtxt(os.path.join(here, "226Ra_En_Area.txt"), ndmin=2)
    ra = fit_efficiency(d[:, 4], d[:, 2], d[:, 3], d[:, 5], d[:, 6])
    assert ra.krf_ndf == 19 and "B = 2.49" in section
    assert round(ra.krf_birge, 2) == 2.49
    assert 1e-16 < chi2.sf(ra.krf_chi2, ra.krf_ndf) < 1e-15, (
        "the 'about three times in 10^16' claim no longer holds")

    d = np.loadtxt(os.path.join(here, "demo1.txt"), ndmin=2)
    dm = fit_efficiency(d[:, 4], d[:, 2], d[:, 3], d[:, 5], d[:, 6])
    assert dm.rw_ndf == 4 and "B = 0.64" in section
    assert round(dm.rw_birge, 2) == 0.64
    lo = np.sqrt(chi2.ppf(0.025, 4) / 4)
    hi = np.sqrt(chi2.ppf(0.975, 4) / 4)
    assert lo < dm.rw_birge < hi, (
        "demo1's Radware Birge ratio is no longer inside the chance range "
        "the Help says it is inside")


def test_the_birge_section_explains_how_to_act_on_it():
    """'How to use it' was the request. The three residual patterns and
    what each one points at are the practical content; pin that they are
    there, and that the exclusion advice names the control that exists."""
    section, _ = _birge_section()
    flat = _flat(section)
    for piece in ("One point far off", "A smooth trend", "Scatter everywhere",
                  "untick it in the calibration window",
                  "only ever widens", "not floored at 1"):
        assert piece in flat, "the Birge section no longer says %r" % piece


def test_loading_a_saved_calibration_is_documented():
    """A menu entry nobody can find is a feature that did not ship. The
    HowTo must name both routes -- the new Load Efficiency window and the
    calibration dialog reading a saved efficiency -- by their real labels."""

    howto = _flat(build_howto_html())
    for piece in ("Operations &gt; Load Efficiency...",
                  "Use its energy calibration", "Load from file...",
                  "_bins", "_peaks"):
        assert piece in howto, "the HowTo no longer mentions %r" % piece


def test_the_files_section_no_longer_claims_two_parts_per_million():
    """That claim was never measured and was wrong by up to 527% for
    Radware. The replacement states the bound the writer now enforces."""
    from efficiency_io import REFINE_TOL
    from help_content import build_knowledge_database_html

    kb = _flat(build_knowledge_database_html())
    assert "2 parts in a million" not in kb
    assert "one part in 100,000" in kb
    assert REFINE_TOL == 1e-5, "the Help states 1 in 100,000; keep them equal"


# --- 6.1.1: why B runs high on real spectra, and what now handles it --------


def test_the_birge_section_gives_coincidence_summing_its_own_pattern():
    """Summing makes some lines high and others low, line by line. The
    section used to file it under "a smooth trend", which is the one
    thing it is not: measured on two Ra-226 spectra, no smooth curve of
    any flexibility did better than the models."""
    section, _ = _birge_section()
    flat = _flat(section)
    for piece in ("The same lines off by the same amounts in every measurement",
                  "true-coincidence summing", "further from the detector",
                  "does not cover them", "summing moves counts, not peak positions"):
        assert piece in flat, "the Birge section no longer says %r" % piece
    trend = flat[flat.find("A smooth trend"):]
    trend = trend[:trend.find("</li>")]
    assert trend and "summing" not in trend, "summing is filed as a smooth trend again"


def test_the_summing_example_is_a_real_cascade_of_the_shipped_source():
    """1729.6 = 1120.3 + 609.3 keV, and 665.4 keV is emitted in cascade
    with 609.3 keV (it feeds the 609.3 keV level, ENSDF). The example must
    name lines ra226.sou lists, whose energies add up."""
    from sou_io import load_sou
    from synthetic_calibration import source_file

    section, _ = _birge_section()
    assert "1729.6 keV line (1120.3 + 609.3 keV)" in _flat(section)
    energies = [line.energy for line in load_sou(source_file("ra226.sou"))]

    def listed(value):
        near = [e for e in energies if abs(e - value) < 0.06]
        assert len(near) == 1, "%s keV is not a line of ra226.sou" % value
        return near[0]

    total = listed(1120.3) + listed(609.3)
    assert abs(total - listed(1729.6)) < 0.05
    listed(665.4)


def test_the_room_line_example_and_its_remedy_are_real(qapp):
    """K-40 at 1460.8 keV beside Eu-152's 1457.6 keV, and the remedy by
    its real menu label."""
    from main_window import MainWindow
    from sou_io import load_sou
    from synthetic_calibration import source_file

    flat = _flat(_birge_section()[0])
    assert "1460.8 keV" in flat and "3.2 keV from Eu-152's 1457.6 keV" in flat
    eu = [line.energy for line in load_sou(source_file("eu152.sou"))
          if abs(line.energy - 1457.6) < 0.06]
    assert len(eu) == 1 and round(1460.82 - eu[0], 1) == 3.2
    assert "Operations &gt; Subtract Spectra..." in flat
    window = MainWindow()
    labels = [action.text() for action in window.operations_menu.actions()]
    assert "Subtract Spectra..." in labels


def test_the_model_comparison_claim_holds_on_the_real_eu152_spectrum():
    """"Radware's B came out about a third lower than KRF's" -- measured
    here on the same spectrum, through the path an automatic calibration
    takes, so the sentence goes stale loudly rather than quietly."""
    import numpy as np

    import auto_calibrate
    from caleneff_export import build_rows, committed_peaks, share_blended_areas
    from calibration import Calibration
    from efficiency import fit_efficiency
    from peak_fit import channel_indices
    from sou_io import load_sou
    from spe_io import load_spe
    from synthetic_calibration import source_file

    assert "about a third lower than KRF's" in _flat(_birge_section()[0])
    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "fixtures", "eu152_real.spe")
    counts = np.asarray(load_spe(fixture), dtype=float)
    lines = load_sou(source_file("eu152.sou"))
    x = channel_indices(len(counts))
    outcome = auto_calibrate.calibrate(x, counts, lines)
    assert min(line.energy for line in lines) == 121.7817
    cal = Calibration(kind="linear", a=outcome.match.offset, b=outcome.match.gain)
    refit = auto_calibrate.refit_source_lines(x, counts, lines, cal,
                                              excluded=outcome.suspect_energies)
    peaks, energies = committed_peaks(
        refit.results,
        {id(r.peaks[0]): e for r, (_c, e) in zip(refit.results, refit.pairs)})
    rows, _skipped = build_rows(share_blended_areas(peaks, energies, lines, cal), lines)
    fit = fit_efficiency(*(np.array([getattr(r, name) for r in rows]) for name in
                           ("energy", "area", "area_err", "intensity_pct",
                            "intensity_pct_err")))
    assert 0.55 < fit.rw_birge / fit.krf_birge < 0.80, (fit.krf_birge, fit.rw_birge)


def test_the_widened_area_error_is_documented_as_the_code_does_it():
    from caleneff_export import efficiency_area_error
    from help_content import build_knowledge_database_html

    kb = _flat(build_knowledge_database_html())
    for piece in ("The area's error is widened where the fit is poor",
                  "times &radic;(&chi;&sup2;/&nu;)", "never narrowed",
                  "Fit Results, the fit logs and the reports keep the fit's own error"):
        assert piece in kb, "the Knowledge Database no longer says %r" % piece
    # ... and the code does what those words say.
    assert efficiency_area_error(1.0, 4.0) == 2.0
    assert efficiency_area_error(1.0, 0.25) == 1.0


def test_the_neighbour_handling_is_documented_in_the_words_the_status_bar_uses():
    """The HowTo tells the user what the status bar will say; the two must
    not drift apart."""
    from auto_calibrate import RefitOutcome

    howto = _flat(build_howto_html())
    assert "A line's point counts that line, not its neighbours" in howto
    assert "in proportion to their intensities" in howto
    outcome = RefitOutcome()
    outcome.alongside = outcome.blended = 1
    status = outcome.summary("x.sou")
    for words in ("fitted beside a stronger neighbour", "blended"):
        assert words in status and words in howto, words


def test_the_split_of_a_shared_peak_is_documented_for_both_routes():
    """The rule now covers peaks assigned by hand as well; the HowTo must
    say so in the section a hand user reads, and the Knowledge Database
    must state the rule as the code applies it -- one fitted width, the
    nearest peak, a line no peak has been given."""
    from caleneff_export import SHARED_PEAK_FWHM
    from help_content import build_knowledge_database_html

    howto = _flat(build_howto_html())
    manual = howto[howto.find("<h3>11. Calibrating from fitted peaks</h3>"):
                   howto.find("<h3>12. Automatic calibration</h3>")]
    assert "exactly as after an automatic calibration" in manual
    assert "reopening that dialog afterwards shows the same points" in howto
    kb = _flat(build_knowledge_database_html())
    for piece in ("A peak that holds two lines is split between them",
                  "within a peak's own fitted width of its centroid",
                  "nearer to it than to any other peak",
                  "that no peak has been given",
                  "reopening Calibrate from Fitted Peaks after an automatic run "
                  "writes the same numbers"):
        assert piece in kb, "the Knowledge Database no longer says %r" % piece
    # "its own fitted width" is one FWHM -- the constant the code uses.
    assert SHARED_PEAK_FWHM == 1.0


def _matrix_section(html):
    """Only the HowTo's matrix-analysis section, so a claim cannot be
    satisfied by the same words appearing on some unrelated part of the
    page."""
    start = html.index("Matrix analysis</h3>")
    end = html.index("<h3>", start)
    return _flat(html[start:end])


def test_howto_documents_coMPASS_json_matrices():
    section = _matrix_section(build_howto_html())
    assert ".json" in section
    assert "CoMPASS" in section
    lowered = section.lower()
    # The two facts a user cannot discover from the file itself.
    assert "calibration" in lowered and "ignored" in lowered, (
        "the Help must say the file's own calibration is not used")
    assert "each row" in lowered and "one x bin" in lowered, (
        "the Help must say how the JSON rows map to X/Y")


def test_howto_documents_symmetrize():
    section = _matrix_section(build_howto_html())
    lowered = section.lower()
    assert "Symmetrize..." in section
    assert "new window" in lowered, "the original must be said to stay as it is"
    # Why matching is needed, and how it is done.
    assert "two lines" in lowered and "scale" in lowered
    # The diagonal convention and why: self-coincidences.
    assert "self-coincidence" in lowered
    assert "twice" in lowered
    # What is refused.
    for refused in ("already symmetric", "negative", "square"):
        assert refused in lowered, refused


def test_howto_documents_cursor_readout_and_kept_view():
    html = build_howto_html()
    start = html.index("<h3>Plot toolbar</h3>")
    section = _flat(html[start:html.index("<h3>", start + 5)]).lower()
    # The readout, in both kinds of window, with its calibrated form.
    assert "status bar" in section and "channel" in section and "counts" in section
    assert "matrix panel" in section and "kev" in section
    # Opening keeps the view; Ctrl+0 is the way back to full scale.
    assert "keeps the" in section and "first spectrum" in section


# --- Sort List-Mode gamma-gamma Data (7.0.0) -----------------------------


def _listmode_howto_text():
    """Visible text of HowTo section 16 only, entities decoded, so labels
    compare with the dialogs' own strings ("&lt; Back" is "< Back")."""
    import html as _html

    page = build_howto_html()
    start = page.index("Sorting list-mode γγ data</h3>")
    end = page.index("<h3>", start)
    return _html.unescape(_rendered_text(page[start:end]))


#: (source file, label) for every control section 16 names. Read from the
#: source so a renamed control fails here rather than leaving the HowTo
#: describing a button that no longer exists.
_LISTMODE_LABELS = (
    ("main_window.py", "Sort List-Mode γγ Data..."),
    ("main_window.py", "Ctrl+Shift+G"),
    ("listmode_session.py", "< Back"),
    ("listmode_session.py", "Next >"),
    ("listmode_session.py", "Cancel"),
    ("listmode_input_dialog.py", "Browse…"),
    ("listmode_input_dialog.py", "Exclude"),
    ("listmode_input_dialog.py", "Pairing"),
    ("listmode_input_dialog.py", "X detector"),
    ("listmode_input_dialog.py", "Y detector"),
    ("listmode_input_dialog.py", "Maximum |Δt|"),
    ("listmode_singles_dialog.py", "Logarithmic counts"),
    ("listmode_singles_dialog.py", "Send to main window"),
    ("gain_match_dialog.py", "Peaks from"),
    ("gain_match_dialog.py", "This run"),
    ("gain_match_dialog.py", "Calibration run"),
    ("gain_match_dialog.py", "SData file..."),
    ("gain_match_dialog.py", "Two spectra..."),
    ("gain_match_dialog.py", "None (pair by position)"),
    ("gain_match_dialog.py", "Sensitivity"),
    ("gain_match_dialog.py", "Find and pair peaks"),
    ("gain_match_dialog.py", "Low-channel cutoff"),
    ("gain_match_dialog.py", "1 (linear)"),
    ("gain_match_dialog.py", "2 (quadratic)"),
    ("gain_match_dialog.py", "Save coefficients..."),
    ("gain_match_dialog.py", "Load coefficients..."),
    ("gain_match_dialog.py", "Skip gain matching (CH1 keeps its own scale)"),
    ("time_window_dialog.py", "A drag on the plot"),
    ("time_window_dialog.py", "sets the prompt window"),
    ("time_window_dialog.py", "adds a random window"),
    ("time_window_dialog.py", "Log scale"),
    ("time_window_dialog.py", "Prompt window"),
    ("time_window_dialog.py", "Random windows"),
    ("time_window_dialog.py", "Add random window"),
    ("time_window_dialog.py", "Remove"),
    ("listmode_output_dialog.py", "Sparse JSON"),
    ("listmode_output_dialog.py", "Dense CoMPASS-style JSON, compressed by"),
    ("listmode_output_dialog.py", "Base name"),
    ("listmode_output_dialog.py", "Will write:"),
    ("listmode_output_dialog.py", "_gg_sub"),
    ("listmode_output_dialog.py", "Sort and Save"),
    ("listmode_output_dialog.py", "Finish"),
    ("listmode_output_dialog.py", "Open result"),
    ("listmode_output_dialog.py", "Open full resolution"),
    # Several files (Task 9).
    ("listmode_input_dialog.py", "Add files…"),
    ("listmode_input_dialog.py", "Make first"),
    ("listmode_input_dialog.py", "Remove"),
    ("listmode_input_dialog.py", "(reference)"),
    ("listmode_input_dialog.py", "All files"),
    ("listmode_output_dialog.py", "Send summed singles"),
    ("listmode_output_dialog.py", "files_gg_sub"),
    ("listmode_output_dialog.py", "files summed)"),
    # 7.0.1: rebinning, the variance, the gain-matched singles.
    ("listmode_output_dialog.py", "Rebin X by"),
    ("listmode_output_dialog.py", "and Y by"),
    ("listmode_output_dialog.py", "bins (X × Y)"),
    ("listmode_output_dialog.py", "same on Y"),
    ("listmode_output_dialog.py", "Open rebinned"),
    ("listmode_output_dialog.py", "Added to the main window:"),
    ("listmode_operation.py", "Gain-matching the singles…"),
    ("matrix_panel.py", "Variance: P + w²R"),
)


def test_howto_names_the_list_mode_controls_as_the_dialogs_label_them():
    import io as _io

    text = _listmode_howto_text()
    checked = 0
    for source, label in _LISTMODE_LABELS:
        code = _io.open(source, encoding="utf-8").read()
        assert label in code, f"{source} no longer has the label {label!r}"
        assert label in text, f"the HowTo does not name {label!r} ({source})"
        checked += 1
    assert checked == len(_LISTMODE_LABELS) == 60, checked
    # Control: the same check rejects a label that is not there.
    assert "Sort and Save!" not in text


def test_howto_list_mode_defaults_are_the_codes_defaults():
    """Each default the section states, derived from the constant the
    dialog uses, so changing a default fails here."""
    import gain_match_dialog
    import listmode_session
    import peak_search
    import time_window_dialog
    from listmode_sort import window_weight

    text = _listmode_howto_text()
    assert f"{gain_match_dialog.DEFAULT_LOW_CUTOFF} channels" in text
    assert f"{listmode_session.DEFAULT_MAX_DT_PS // 1000:,} ns" in text
    assert f"default {peak_search.DEFAULT_SENSITIVITY:g} sigma" in text
    assert f"±{time_window_dialog.DEFAULT_PROMPT_HALF_WIDTH_PS // 1000} ns" in text
    assert f"±{time_window_dialog.DEFAULT_RANDOM_INNER_PS // 1000} ns" in text
    assert f"fewer than {time_window_dialog.RANDOM_WARN_MIN} pairs" in text
    # The worked weight: default windows on 10 ns ticks over +-2 us.
    g, m = 10_000, listmode_session.DEFAULT_MAX_DT_PS
    prompt, randoms = time_window_dialog.default_windows(
        [0], [1], g, m)
    w, n_p, n_r = window_weight(prompt, randoms, g, m)
    assert f"w = {n_p}/{n_r}" in text, (n_p, n_r)
    assert f"{-w:.4f}".replace("-", "−") in text, w


def test_howto_states_the_several_file_rules_as_the_code_has_them():
    """Section 16 on sorting several files: the seeds, the base name and
    the rules, each derived from the code so a change fails here."""
    from types import SimpleNamespace

    import listmode_output_dialog as lod
    from listmode_session import InputFile, ListModeSession

    text = _listmode_howto_text()
    k = lod.FILE_SEED_STRIDE
    assert lod.file_seeds(0, 2) == (2 * k, 2 * k + 1)
    # (the rendered text spaces the italic i: "seed + 3 i")
    assert f"seed + {k} i for the prompt, seed + {k} i + 1 for the random" in text
    assert lod.file_seeds(0, 0) == (0, 1)        # "the first ... exactly as"
    assert "exactly as in a one-file sort" in text
    s = ListModeSession(path="X/UNFILTERED/SData_runA.root",
                        more_files=[InputFile(SimpleNamespace(path="b"))] * 2)
    assert lod.default_base_name(s) == "runA_3files_gg_sub"
    assert "<run>_<n>files_gg_sub" in text
    assert "first file is the reference" in text
    assert "never between the end of one file and the start of the next" in text
    assert "offered once" in text
    # The fact-check's corrections (Task 9 review), each tied to code.
    from listmode_input_dialog import _live_totals, file_incompatibility
    assert "apart from the first file's pairs" in text
    assert _live_totals([InputFile(None, None)]).startswith("unknown")
    assert 'total reads "unknown" unless every file has its info.txt' in text
    zero = SimpleNamespace(stream="RAW", granularity_ps=None)
    assert file_incompatibility(SimpleNamespace(stream="RAW"), zero) \
        == "all its timestamps are zero"
    assert "timestamps that are all zero" in text
    assert "two levels above the (first) SData file" in text
    assert "kept as long as the list of files is unchanged" in text
    assert "the first file's singles are sorted and its pairs formed" in text
    # Control: a stride the code does not use is not claimed.
    assert f"seed + {k + 1} i" not in text


def test_howto_explains_the_filtered_stream_and_the_memory_check():
    text = _listmode_howto_text()
    assert "Use the UNFILTERED stream" in text
    assert "FILTERED" in text and "nothing to measure" in text
    assert "2.0 GiB" in text and "+2,090 MiB" in text and "+2,118 MiB" in text
    assert "2.1 GiB" not in text
    assert "+2.15 GiB" in text
    assert "refuses" in text
    assert "stochastically rounded" in text
    assert "Symmetrize..." in text


def _random_subtraction_kb_text():
    import html as _html

    page = build_knowledge_database_html()
    start = page.index('<h2 id="random-subtraction-in-a-sorted-matrix">')
    end = page.find("<h2", start + 5)
    return _html.unescape(_rendered_text(page[start:end if end > 0 else None]))


def test_knowledge_database_explains_random_subtraction():
    text = _random_subtraction_kb_text()
    assert "S = P − w · R" in text
    assert "N prompt / N random" in text
    assert "inclusively" in text
    # The limitation is stated, not hidden -- now only where it still
    # applies (7.0.1; see the test below).
    assert "P+w²R" in text.replace(" ", "") and "too small" in text
    assert "stochastic rounding" in text.lower()
    # The TV citation, and that it points at what it says.
    assert "tv-1.9.13/src/VsCut.c" in text and "line 478" in text
    assert "lib/tv/vsMark.c" in text and "lines 29-37" in text


# --- 7.0.1: rebinning, the subtraction variance, gain-matched singles ------


def test_knowledge_database_says_where_the_variance_is_carried():
    """7.0.0 documented that cut error bars on a random-subtracted matrix
    were short by w(1 + w)R. 7.0.1 carries Var = P + w²R, so the page must
    say the limitation is confined to the files that cannot carry it, and
    state the rules the code applies -- each checked against the code."""
    import numpy as np

    import json_matrix_io
    import listmode_sort
    from matrix_cut import compute_cut_with_variance

    text = _random_subtraction_kb_text()
    flat = text.replace(" ", "")
    assert "Var=P+w²·R" in flat
    assert "Var(net)=Var(cut)+f²·Var(bg)" in flat
    assert "f=Ncut/Nbg" in flat
    # The variance the sort keeps is that formula, per cell.
    P = listmode_sort.SparseMatrix((1, 2), np.array([0, 1]), np.array([5, 0]))
    R = listmode_sort.SparseMatrix((1, 2), np.array([0, 1]), np.array([2, 3]))
    var = listmode_sort.subtraction_variance(P, R, 0.5)
    assert dict(zip(var.index.tolist(), var.values.tolist())) == {0: 5.5, 1: 0.75}
    # A cut with a cell variance uses Var(cut) + f² Var(bg).
    m = np.array([[1.0, -1.0], [2.0, 0.5]])          # [y][x]
    v = np.array([[3.0, 4.0], [5.0, 6.0]])
    net, variance = compute_cut_with_variance(
        m, "x", [(0, 0)], [(1, 1)], cell_variance=v)
    assert np.allclose(variance, [3.0 + 4.0, 5.0 + 6.0])
    # The symmetrized diagonal: 4 V_ii, the missing 2 V_ii added.
    assert "4·V ii" in text and "2·V ii" in text and "V + V T" in text
    # Where the limitation still applies, by the code: .mtx, 7.0.0 JSON,
    # CoMPASS; and it is the size the page gives.
    assert "short by w (1 + w )R" in text
    for kind in (".mtx", "7.0.0", "CoMPASS", "ROOT"):
        assert kind in text, kind
    assert json_matrix_io.load_json_matrix_full  # the reader that brings it
    # Control: the 7.0.0 sentence that it is not written is gone.
    assert "does not yet write the variance" not in text


def _matrix_howto_text():
    import html as _html

    page = build_howto_html()
    start = page.index("Matrix analysis</h3>")
    end = page.index("<h3>", start)
    return _html.unescape(_rendered_text(page[start:end]))


#: (source file, label) for the Matrix-panel controls and messages 7.0.1
#: added that section 15 names.
_MATRIX_701_LABELS = (
    ("matrix_panel.py", "Rebin..."),
    ("rebin_dialog.py", "Rebin Matrix"),
    ("matrix_panel.py", "Rebinned"),
    ("matrix_panel.py", "Cannot rebin"),
    ("matrix_panel.py", "Cannot symmetrize"),
    ("matrix_panel.py", "Variance: P + w²R"),
)


def test_howto_names_the_rebin_and_variance_controls_as_the_panel_labels_them():
    import io as _io

    text = _matrix_howto_text()
    for source, label in _MATRIX_701_LABELS:
        code = _io.open(source, encoding="utf-8").read()
        assert label in code, f"{source} no longer has the label {label!r}"
        assert label in text, f"the HowTo does not name {label!r} ({source})"
    # Control: the same check rejects a label that is not there.
    assert "Rebin Matrix..." not in text


def test_howto_rebin_rules_are_the_codes_rules():
    """Factors, names, the remainder and the symmetrize refusal, each
    derived from the code."""
    from matrix_rebin import FACTORS, binning_suffix, dividing_factors

    text = _matrix_howto_text()
    assert f"×{FACTORS[1]}" in text and f"×{FACTORS[-1]}" in text
    assert binning_suffix(4, 4) == "_x4" and "_x4 added for ×4 on both axes" in text
    assert binning_suffix(2, 8) == "_x2y8" and "_x2y8 for ×2 on X and ×8 on Y" in text
    # A CoMPASS ROOT matrix's 1023 bins: no factor above x1 divides them.
    assert dividing_factors(1023) == [1]
    assert "1023 bins, which no factor above ×1 divides" in text
    assert "left out" in text and "binned differently" in text
    # Control: a suffix the code never makes is not claimed.
    assert binning_suffix(4, 4) != "_x4y4" and "_x4y4" not in text


def test_howto_step5_rebin_and_open_result_are_the_codes():
    import listmode_output_dialog as lod
    from listmode_session import step_title
    from matrix_rebin import binning_suffix

    text = _listmode_howto_text()
    n = 16384
    factors = lod.rebin_factors(n)
    assert factors == [1, 2, 4, 8, 16, 32, 64]
    assert f"×{factors[0]} to ×{factors[-1]}" in text
    # The size line, as the dialog formats it, for x4 on X and x1 on Y.
    assert f"→ {n // 4:,} × {n // 1:,} bins (X × Y)" in text
    # Names.
    assert binning_suffix(4, 4) == "_x4" and "<base>_x4.mtx" in text
    assert "<base>_x2y8.json" in text
    assert lod.dense_suffix((16, 32)) == "_x16y32" and "<base>_x16y32.json" in text
    # Opening without asking below the warning size: x4 on both is 128 MiB.
    assert lod.OPEN_WARN_BYTES == 256 * 2**20 and "under 256 MiB" in text
    assert (n // 4) ** 2 * 8 == 128 * 2**20 and "128 MiB" in text
    # The variance line of the summary.
    assert "P + w ²R summed over the cells" in text
    # One title form for every step.
    assert step_title(1, "Input") in text
    assert step_title(5, "Sort and Save").split(" — ")[1] in text
    # The step-4 windows are re-placed when step 1 changes, per the code.
    from listmode_session import ListModeSession
    s = ListModeSession(prompt_window=(-10, 10), random_windows=[(500, 900)])
    s.invalidate_from(5)
    assert s.prompt_window is not None             # a later file: kept
    s.invalidate_from(1)
    assert s.prompt_window is None and s.random_windows == []
    assert "The time windows are placed afresh too" in text
    assert "kept, not placed afresh" not in text   # control: 7.0.0's claim


def test_howto_names_the_gain_matched_singles_as_the_main_window_does():
    """The names section 16 gives are what the main window shows: the
    operation's names made path-safe by MainWindow._listmode_output_path."""
    from types import SimpleNamespace

    import numpy as np

    import listmode_output_dialog as lod
    from main_window import MainWindow

    session = SimpleNamespace(
        x_channel=1, y_channel=0, nchan=4, gain_skipped=False, multi=False,
        gain=SimpleNamespace(map_histogram=lambda c, seed, nchan: (c, 0, 0)),
        run_info=None, path="F/UNFILTERED/SData_run.root", written=["F/x"])
    singles = {0: np.ones(4, int), 1: np.ones(4, int)}

    def shown(matched):
        return [os.path.basename(MainWindow._listmode_output_path(
            name, session, ".txt")) for name, _ in matched.spectra]

    text = _listmode_howto_text()
    names = shown(lod.gain_matched_singles(session, singles))
    assert names == ["run_CH0_singles_gain_reference.txt",
                     "run_CH1_singles_gain-matched_to_CH0.txt"], names
    for name in names:
        assert name.replace("run", "<run>", 1) in text, name
    session.gain_skipped = True
    skipped = shown(lod.gain_matched_singles(session, singles))[1]
    assert skipped.replace("run", "<run>", 1) in text, skipped
    summed = shown(lod.gain_matched_singles(session, singles, n_summed=3))[1]
    assert summed.endswith("_3_files_summed.txt") and "_ n _files_summed" in text
    # Control: the raw step-2 name is not the gain-matched one.
    assert "<run>_CH1_singles.txt" not in text


def test_howto_documents_the_readout_format_and_reload_of_made_spectra():
    from value_format import COUNT_SIG_DIGITS, count_text

    html = build_howto_html()
    text = _rendered_text(html)
    words = {6: "six"}
    assert f"{words[COUNT_SIG_DIGITS]} significant digits" in text
    assert count_text(-1 / 3) == "-0.333333" and "-0.333333" in text
    assert count_text(float("nan")) == "—" and "reads &mdash;" in html
    assert count_text(np_int(123456789)) == "123456789"
    # F5 on a spectrum made in the program: the message's title, and that
    # the code says it was made in SpectraTools.
    code = open("main_window.py", encoding="utf-8").read()
    assert '"Reload Spectrum"' in code and "was made in SpectraTools" in code
    assert "F5 says so in a Reload Spectrum message" in text
    # Control.
    assert "-0.33333333333333326" not in text


def np_int(value):
    import numpy as np
    return np.int64(value)


def test_the_tv_lines_the_knowledge_database_cites_say_what_it_says():
    """Skipped when the vendored TV source (untracked) is absent."""
    import pytest

    cut = os.path.join("tv-1.9.13", "src", "VsCut.c")
    mark = os.path.join("tv-1.9.13", "lib", "tv", "vsMark.c")
    if not (os.path.exists(cut) and os.path.exists(mark)):
        pytest.skip("tv-1.9.13 source not present")
    cut_lines = open(cut, encoding="latin-1").read().splitlines()
    assert "MrkRange(VcutsGate(&vCut)) / MrkRange(VcutsBgGate(&vCut))" in cut_lines[477]
    mark_lines = open(mark, encoding="latin-1").read().splitlines()
    assert mark_lines[28].startswith("double MrkRange(")
    body = "\n".join(mark_lines[28:37])
    assert "NPVecX2(mp,i) - NPVecX1(mp,i)" in body
    assert "return (range + VecNum(mp));" in body


def test_help_explains_wide_peaks_and_the_quadratic():
    text = _rendered_text(build_howto_html())
    start = text.index("calibration spectrum and make it")
    section = text[start:text.index("Go To an energy or channel", start)]
    assert "too wide" in section
    assert "compression" in section
    assert "quadratic" in section
    assert "152Eu_LaBr.sou" in section
    assert "leaves the rest most consistent" in section
    assert "only if the quadratic step reaches it" in section


# ---------------------------------------- Help audit 7.4.2, H1-H13, H16, H17


def _section(html, title):
    """The rendered text of the one section whose heading is `title`, up to
    the next heading -- by heading, so a cross-reference is never taken."""
    parts = re.split(r"(?=<h[23][ >])", html)
    found = [part for part in parts if re.match(rf"<h[23][^>]*>{re.escape(title)}</h", part)]
    assert len(found) == 1, (title, len(found))
    return _rendered_text(found[0])


def test_howto_stale_statements_are_gone():
    text = _rendered_text(build_howto_html())
    for stale in ("three checkboxes", "Restore", "Re-run",
                  "rescales that one spectrum's calibration",
                  "After an automatic calibration has matched",
                  '"Independent widths"/"Left tail" options'):
        assert stale not in text, stale
    assert "five checkboxes" in text
    assert "the same five options" in text
    assert "After a calibration against a source file" in text
    # H9, H11: named as the app names them.
    assert "hidden spectra are not drawn" in text
    code = open("main_window.py", encoding="utf-8").read()
    fit_code = open("fit_mode.py", encoding="utf-8").read()
    assert '"Load Calibration..."' in code and "Load Calibration..." in text
    for name in ("Remove Fit", "Clear All Fits"):
        assert f'"{name}"' in fit_code and name in text


def test_howto_matrix_shortcuts_include_go_to_and_log_scale():
    html = build_howto_html()
    table = html[html.index("<h3>Matrix panel</h3>"):html.index("<h3>Help menu</h3>")]
    panel = open("matrix_panel.py", encoding="utf-8").read()
    for key in ("Ctrl+G", "Ctrl+Y"):
        assert f'setShortcut("{key}")' in panel
        assert f"<kbd>{key}</kbd>" in table


def test_howto_says_how_a_text_file_is_read(tmp_path):
    import pytest
    from histogram_io import load_histogram_with_notes
    from spe_io import ParseError

    section = _section(build_howto_html(), "1. Loading a spectrum")
    path = tmp_path / "a.txt"
    path.write_text("#:Matrix\n\nCounts\n5\n12,\n", encoding="utf-8")
    counts, skipped = load_histogram_with_notes(str(path))
    assert list(counts[:3]) == [5, 12, 0] and skipped == 1 and len(counts) == 4096
    for said in ('"#"', "status bar", '"12,"', "4096", "8192", "line number"):
        assert said in section, said
    for bad in ("2.5\n", "1 7\n"):
        path.write_text("5\n" + bad, encoding="utf-8")
        with pytest.raises(ParseError, match="line 2"):
            load_histogram_with_notes(str(path))


def test_howto_describes_load_fits_with_the_dialogs_own_buttons():
    howto = _section(build_howto_html(), "10. Saving and reloading fits")
    for said in ("Yes restores the saved numbers", "No re-runs each fit from its saved marks",
                 "Cancel loads nothing", "you are asked OK or Cancel instead",
                 "binned differently"):
        assert said in howto, said
    kb = _section(build_knowledge_database_html(), "Saving and reloading your work")
    assert '"10. Saving and reloading fits"' in kb and "binned differently" in kb
    for text in (howto, kb):
        assert "Restore " not in text and "Re-run" not in text


def test_kb_tail_fraction_is_a_share_of_the_height():
    from peak_fit import hypermet_area

    text = _rendered_text(build_knowledge_database_html())
    at = text.index("share of the peak")
    assert "height" in text[at:at + 40]
    assert "What fraction of the peak's area" not in text
    assert "14% of the volume" not in text

    def tail_share(sigma, beta, r):
        core = (1 - r) * hypermet_area(1.0, sigma, 0.0, beta)
        return 1 - core / hypermet_area(1.0, sigma, r, beta)

    assert f"about {100 * tail_share(1, 1, .3):.0f}%" == "about 40%"
    assert f"about {100 * tail_share(3, 10, .3):.0f}%" == "about 59%"
    assert "about 40% of the volume" in text and "about 59%" in text


def test_kb_stale_statements_are_gone():
    text = _rendered_text(build_knowledge_database_html())
    for stale in ("three times the expected width", "fitted together, since a doublet",
                  "before this version", "streak of counts", "diagonal ridge",
                  "still includes random, uncorrelated"):
        assert stale not in text, stale
    assert "SpectraTools before 7.4.0" in text
    assert "Compton continuum of higher-energy" in text


def test_kb_explains_aligning_spectra():
    import numpy as np
    import main_window
    import spectrum_align as sa

    section = _section(build_knowledge_database_html(), "Aligning spectra")
    assert "0.67" in section
    lo, hi = main_window.ALIGN_FACTOR_BAND
    assert f"{lo:g}-{hi:g}" in section
    lo, hi = main_window.ALIGN_WIDTH_MATCH
    assert f"{lo:g}-{hi:g}" in section
    assert f"{100 * sa.REGION_BG_FRACTION:.0f}%" in section
    assert "offset" in section

    # The two averages the section quotes, from the code: an old channel
    # split f : 1-f gives a new one f^2 + (1-f)^2 of the variance it is
    # credited with, and spreads a line by f(1-f). Averaged over one whole
    # cycle of f (1/0.0007 channels) those are 2/3 and 1/6.
    n, spread, share = 4001, [], []
    data = np.zeros(n)
    for i in range(1000, 2429):
        data[:] = 0.0
        data[i] = 1.0
        out, _var, _lost = sa.stretch(data, None, None, 1.0007)
        k = np.arange(n)
        mean = (out * k).sum()
        spread.append((out * (k - mean) ** 2).sum())
        share.append((out ** 2).sum())
    assert abs(np.mean(spread) - 1 / 6) < 0.002
    assert abs(np.mean(share) - 2 / 3) < 0.004
    for sigma, percent in ((0.8, "12% at &sigma; = 0.8"), (1.2, "6% at 1.2"),
                           (2.0, "2% at 2"), (4.0, "0.5% at 4")):
        grown = 100 * ((1 + 1 / (6 * sigma ** 2)) ** 0.5 - 1)
        stated = float(percent.split("%")[0])
        assert round(grown, 0 if stated >= 1 else 1) == stated, (sigma, grown)
        assert percent in section, percent
    # The growth is on top of the stretch itself.
    assert "multiplied by g" in section
    # The overlap alone gives f^2 + (1-f)^2, between 1/2 and 1.
    assert 0.5 <= min(share) < 0.51 and 0.99 < max(share) <= 1.0
    assert "between 0.5 and 1" in section and "statistical scatter" in section
    # The offset formula and its worked example: channel = o + k E in the
    # active spectrum, o + (k / gain) E in the other; g from the marked line.
    assert ("(g &minus; 1) &middot; o &middot; (1 &minus; E / E marked )"
            in section), section
    o, g, e_marked, e = 20.0, 1.01, 1000.0, 2000.0
    k = 1.0
    # p_ref = o + k Em; the other line sits at p_ref / g = o + k' Em.
    k2 = ((o + k * e_marked) / g - o) / e_marked
    off = abs(g * (o + k2 * e) - (o + k * e))
    assert abs(off - abs((g - 1) * o * (1 - e / e_marked))) < 1e-9
    assert round(off, 3) == 0.2 and "0.2 channels off" in section


def test_kb_says_the_variance_floor_follows_the_scale():
    from spectrum_operations import scaled_floor

    assert scaled_floor(1.0, 0.1) == 0.1 ** 2 and scaled_floor(1.0, 10) == 100
    section = _section(build_knowledge_database_html(),
                       "Why a cut's uncertainty is not &radic;N")
    assert "one count in the spectrum's own units" in section
    assert "Align Spectra" in section


# ---------------------------- Help audit 7.4.2, K1-K5 and H15 (structure)


def test_howto_carries_no_version_history():
    """K1: a version is named only where a file's contents depend on it
    (JSON matrices without a variance) or a saved fit does (v4.0.0)."""
    text = _rendered_text(build_howto_html())
    history = re.findall(r"(?i)\b(?:since|before|until) (?:version )?v?\d\.\d", text)
    assert len(history) <= 1, history            # "since v4.0.0 changed how ..."
    assert set(re.findall(r"(?<![\d.])\d\.\d\.\d\b", text)) == {"4.0.0", "7.0.0", "7.0.1"}
    assert "Earlier versions" not in text and "earlier versions" not in text
    # Control: the pattern finds the asides this replaced.
    assert re.search(r"(?i)\bsince (?:version )?v?\d\.\d", "(since 7.1.0)")


def test_list_mode_section_opens_with_a_short_list():
    """K2: what holds for every step, before step 1, as a list."""
    html = build_howto_html()
    start = html.index("Sorting list-mode γγ data</h3>")
    opening = html[start:html.index("<ol>", start)]
    assert "Before you start" in opening and opening.count("<li>") >= 4
    assert len(_rendered_text(opening).split()) < 650
    for block in re.split(r"</(?:p|li)>", opening):
        assert len(_rendered_text(block).split()) <= 150, _rendered_text(block)[:80]
    text = _rendered_text(opening)
    for said in ("Nothing is written to disk before", "Another job is still running",
                 "have no Cancel button"):
        assert said in text, said


def test_kb_above_and_below_point_the_right_way():
    """K3: every '"<section>" above/below' on the page is on that side."""
    html = _strip_base64_images(build_knowledge_database_html())
    headings = [(m.start(), _rendered_text(m.group(1)).strip().lower())
                for m in re.finditer(r"<h[234][^>]*>(.*?)</h[234]>", html, re.S)]
    checked = 0
    for m in re.finditer(r'"([^"<>]{5,90}(?:<[^>]+>[^"<>]*)*)"\s+(above|below)', html):
        name = _rendered_text(m.group(1)).strip().lower().rstrip("?")
        at = [pos for pos, title in headings if title.startswith(name)]
        if not at:
            continue
        checked += 1
        right = min(at) < m.start() if m.group(2) == "above" else max(at) > m.start()
        assert right, (name, m.group(2))
    assert checked >= 6, checked
    titles = [title for _pos, title in headings]
    assert (titles.index("how the cut's background is weighted")
            < titles.index("gating on more than one peak"))


def test_kb_does_not_repeat_the_howto_steps():
    """K4: the KB gives reasons and names the HowTo section for the steps."""
    html = build_knowledge_database_html()
    saving = _section(html, "Saving and reloading your work")
    export = _section(html, "Exporting results")
    assert '"1. Loading a spectrum"' in saving
    assert '"9. Saving and exporting fit results"' in export
    assert "writes every fit on the active" not in saving
    assert "ready to paste" not in export
    howto = _rendered_text(build_howto_html())
    assert "ready to paste into a paper" in howto and "writes every fit on the active" in howto


def test_kb_tail_cause_covers_both_detector_kinds():
    section = _section(build_knowledge_database_html(), "Why a tailed Gaussian?")
    assert "charge trapping" not in section
    assert "incomplete charge collection in germanium" in section
    assert "scintillator" in section


def test_kb_explains_gain_matching():
    """H15: the why of step 3, with its numbers taken from the code."""
    import numpy as np
    import auto_calibrate
    import gain_match

    section = _section(build_knowledge_database_html(), "Gain matching two detectors")
    flat = section.replace(" ", "")
    assert gain_match.MIN_PAIRS_QUADRATIC == 4 and "at least four ticked pairs" in section
    assert auto_calibrate.INLIER_FWHM == 0.5 and "half the expected FWHM" in section
    assert auto_calibrate.EFFICIENCY_MIN_POINTS == 5 and "five or more pairs" in section
    assert gain_match.EXTEND_REACH == 0.75 and "three quarters of the paired range" in section
    assert gain_match._WEIGHT_ITERATIONS == 3 and "three times" in section
    assert "P&prime;(ch1)&middot;&sigma;CH1" in flat
    assert "floor(P(ch1&minus;&frac12;+u)+&frac12;)" in flat
    assert "picket fence" in section
    # The sort log prints the coefficient errors (listmode_output_dialog),
    # so the page says what they are worth for a re-anchored map.
    assert "(+/- " in open("listmode_output_dialog.py", encoding="utf-8").read()
    assert "in the sort log" in section and "are approximate" in section
    assert "ch0=a0+a1&middot;P(ch1)" in flat and "P(D1(ch1))" in flat
    # The picket fence is real: rounding without the dither leaves every
    # CH0 channel the gain skips empty; the sort's rule fills them.
    m = gain_match.GainMatch([0.0, 1.25])
    e = np.repeat(np.arange(100, 200), 400)
    plain = np.bincount(np.floor(m.map(e) + 0.5).astype(int), minlength=260)[130:240]
    dithered = np.bincount(m.apply(e, seed=1, nchan=400)[0], minlength=260)[130:240]
    assert (plain == 0).sum() > 15 and (dithered == 0).sum() == 0

    howto = _listmode_howto_text()
    assert '"Gain matching two detectors" on the Knowledge Database page' in howto
    for moved in ("picket", "dithered once rather than twice",
                  "Nothing constrains the curvature"):
        assert moved not in howto, moved


def test_kb_says_which_gain_pairs_have_their_areas_checked():
    """Only the straight-line pairs are: pair_peaks adds the quadratic's
    pairs after the check. The same bad area refuses the pairing on a
    straight line and passes unflagged on a pair the quadratic added."""
    from gain_match import GainPeak, pair_peaks

    def peaks(centroids, areas):
        return [GainPeak(centroid=c, centroid_err=0.1, fwhm=40.0, area=a,
                         area_err=a ** 0.5) for c, a in zip(centroids, areas)]

    ch1 = [1000, 1900, 3100, 4600, 6000, 8200, 9900]
    areas = [1e5] * 6 + [3e2]

    def paired(quadratic):
        ch0 = [20 + 1.05 * c + quadratic * c * c for c in ch1]
        return pair_peaks(peaks(ch1, [1e5] * 7), peaks(ch0, areas))

    straight, curved = paired(0.0), paired(3e-6)
    assert not straight.ok and "efficiency curve" in straight.reason
    assert curved.ok and len(curved.pairs) == 7
    assert curved.pairs[-1].included

    section = _section(build_knowledge_database_html(), "Gain matching two detectors")
    for said in ("With five or more pairs on the straight line",
                 "scatter too much is refused",
                 "added under the quadratic are not checked this way",
                 "compared with the source's intensities",
                 "the slope at channel 0"):
        assert said in section, said


def test_howto_fix_round_wording():
    text = _listmode_howto_text()
    assert "and CH1 then through the gain match" in text
    assert ("is not kept, except the sensitivity and cutoff of step 3 and the "
            "file options of step 5") in text
    # What comes back with Next's choices (gain_match_dialog._store_peak_source)
    # is not the same as what survives an edit followed by Back.
    assert ("last left it with Next (in step 3 also the calibration run and the "
            "re-anchor box)") in text
    align = _section(build_howto_html(), "5. Multiply, Rebin, Normalize, and Align")
    assert "nothing is aligned if that happens in the active spectrum" in align
    assert "another spectrum is skipped" in align


def test_howto_align_says_which_peak_is_taken():
    section = _section(build_howto_html(), "5. Multiply, Rebin, Normalize, and Align")
    assert "nearest the click" in section
    assert "first or last bin" in section
    assert "exactly as marked" in section
    kb = _section(build_knowledge_database_html(), "Aligning spectra")
    assert "makes the fit use exactly that region" not in kb


def test_kb_limits_the_scaling_claim_to_the_default_weights():
    section = _section(build_knowledge_database_html(),
                       "Why a cut's uncertainty is not &radic;N")
    assert "With the default weights" in section and "Model weights" in section


def test_kb_new_figures_sit_in_their_own_sections():
    html = build_knowledge_database_html()
    assert "<!-- figure" not in html
    for title, caption in (
            ("2D matrices, projections, and cuts", "Figure 7."),
            ("Aligning spectra", "Figure 8."),
            ("Gain matching two detectors", "Figure 9."),
            ("Self-radiation of LaBr<sub>3</sub> detectors", "Figure 10."),
            ("Random subtraction in a sorted \u03b3\u03b3 matrix", "Figure 11.")):
        assert caption in _section(html, title), title
    cut = _section(html, "2D matrices, projections, and cuts")
    assert "not shown here" not in cut
    assert "the gated spectrum" in cut


def test_pages_have_a_dark_theme_that_keeps_the_figures_on_white():
    for html in (build_howto_html(), build_knowledge_database_html()):
        assert "@media (prefers-color-scheme: dark)" in html
        dark = html.split("@media (prefers-color-scheme: dark)", 1)[1].split("</style>")[0]
        assert "background: #fff" in dark
        for selector in ("body", "th", "kbd", "figcaption"):
            assert selector in dark, selector


def test_order_1_is_not_advised_where_it_misses_the_pairs():
    """Figure 9's straight line misses its pairs by up to 80 channels, so
    neither page may say to use order 1 whenever the two orders part."""
    kb = _section(build_knowledge_database_html(), "Gain matching two detectors")
    assert "agrees with it among the pairs" not in kb
    assert "misses them by up to about 80 channels" in kb
    assert "about 610 channels" in kb
    assert "Use order 1 there" not in kb
    howto = _listmode_howto_text()
    assert "Then use order 1, or" not in howto
    for text in (kb, howto):
        assert "If order 1 fits the pairs about as well" in text


# ------------------------------- 7.4.4: aligning on two or more regions


def test_howto_shortcut_table_lists_the_alignment_region_actions():
    html = build_howto_html()
    table = html.split("<h3>Operations menu</h3>")[1].split("</table>")[0]
    assert ("<tr><td><kbd>Ctrl+K</kbd></td><td>Add Alignment Region "
            "(store the marked R region for Align)</td></tr>") in table
    assert "<tr><td><kbd>Ctrl+Shift+K</kbd></td><td>Clear Alignment Regions</td></tr>" in table
    # Next to Align and Undo Alignment, in menu order.
    rows = [table.index(k) for k in ("<kbd>Ctrl+J</kbd>", "<kbd>Ctrl+K</kbd>",
                                       "<kbd>Ctrl+Shift+K</kbd>", "<kbd>Ctrl+Shift+J</kbd>")]
    assert rows == sorted(rows)


def test_howto_align_section_gives_the_several_region_procedure():
    import main_window

    html = build_howto_html()
    raw = html.split("<h3>5. Multiply, Rebin, Normalize, and Align</h3>")[1].split("<h3>")[0]
    assert "<h4>Aligning on two or more regions</h4>" in raw
    procedure = raw.split("<h4>Aligning on two or more regions</h4>")[1]
    steps = procedure.split("<ol>")[1].split("</ol>")[0].split("<li>")[1:]
    assert len(steps) == 5
    assert "<kbd>R</kbd>" in steps[1] and "<kbd>B</kbd>" in steps[1]
    assert "<kbd>Ctrl+K</kbd>" in steps[2]
    assert "<kbd>Ctrl+J</kbd>" in steps[4] and "need not be stored" in steps[4]

    section = _section(html, "5. Multiply, Rebin, Normalize, and Align")
    assert "Ctrl+K" in section and "Ctrl+Shift+K" in section
    assert "x' = a + b&middot;x" in section
    # One region and several are told apart, and the old sentence is gone.
    assert "Only the marked line is placed exactly" not in section
    assert "With one line, only that line is placed exactly" in section
    assert "stretches about channel 0 as described above" in section
    # Thresholds as coded.
    assert main_window.ALIGN_MIN_REGION_SEPARATION_FWHM == 5.0
    assert "closer than 5 times the larger FWHM" in section
    assert main_window.ALIGN_FAR_LINE_FWHM == 2.0
    assert "more than 2 FWHM (of the active line) from where the fitted map" in section
    lo, hi = main_window.ALIGN_WIDTH_MATCH
    assert f"width {lo:g}-{hi:g}x the active FWHM / b" in section
    lo, hi = main_window.ALIGN_FACTOR_BAND
    assert f"b within {lo:g}-{hi:g}" in section
    # Kept after a refusal, cleared after a successful align, Undo.
    assert "every region's line is found in it" in section
    assert "when Align refuses, or skips every spectrum, they are kept" in section
    assert "does not bring back the stored regions" in section


def test_howto_align_quotes_the_status_bar_as_the_code_writes_it():
    """Each message the Help quotes is the one main_window writes, so a
    reworded message fails here instead of leaving the Help stale."""
    import inspect
    import main_window

    source = inspect.getsource(main_window)
    section = _section(build_howto_html(), "5. Multiply, Rebin, Normalize, and Align")
    for quoted, coded in (
            ("Mark another, or Ctrl+J to align.", '"Mark another, or Ctrl+J to align."'),
            ("Align: regions 1 and 2 overlap.", 'overlap."'),
            ("are too close to fix a gain and an offset.",
             '"a gain and an offset."'),
            ("could not be fitted in the active spectrum", "could not be fitted in the active "),
            ("&chi;&sup2;/&nu; 0.84", "χ²/ν {m.chi2_ndf:.2f}"),
            ("at 2 regions (channels", "at {len(regions)} regions ({where})")):
        assert quoted in section, quoted
        assert coded in source, coded
    assert '", χ²/ν n/a"' in source
    assert '"n/a"' in section

    # The far-line note, both wordings, written by the code itself: the
    # straight line with two or three regions, the quadratic from four.
    assert 'shape="quadratic" if quadratic else "straight line"' in source
    assert "quadratic = len(regions) >= ALIGN_QUADRATIC_MIN_REGIONS" in source
    for shape in ("straight line", "quadratic"):
        (note,) = main_window._aligned_line_checks(
            "run3.txt", 1.0, [("region 2", 2.0, 2.0, 106.3, 100.0, 0)], shape=shape)
        quoted = note.split("run3.txt: ", 1)[1].rstrip(".")
        assert quoted == f"region 2 is 6.3 channels off the {shape} through all regions, check it"
        assert quoted in section, quoted


def test_kb_aligning_spectra_explains_the_straight_line():
    section = _section(build_knowledge_database_html(), "Aligning spectra")
    assert "The straight line, with two or three regions." in section
    assert "x' = a + b&middot;x" in section
    assert "the stretch is the case a = 0, b = g" in section
    assert "1 / (&sigma; ref,i &sup2; + b&sup2; &middot; &sigma; i &sup2;)" in section
    assert "&radic;(&chi;&sup2;/&nu;)" in section and "never makes them smaller" in section
    assert "never a quadratic" not in section
    assert "One region: gain only, no offset." in section
    assert "Bottom: run 3 has its gain 3% lower and its zero 30 channels higher" in section


# ------------------------------------- 7.4.5: the quadratic from four regions


def _as_entities(text):
    """A status-bar string as the Help's HTML source writes it."""
    for char, entity in (("·", "&middot;"), ("²", "&sup2;"), ("χ", "&chi;"),
                         ("ν", "&nu;"), ("−", "&minus;")):
        text = text.replace(char, entity)
    return text


def _align_sections():
    return (_section(build_howto_html(), "5. Multiply, Rebin, Normalize, and Align"),
            _section(build_knowledge_database_html(), "Aligning spectra"))


def test_help_says_four_regions_give_a_quadratic_that_can_turn_back():
    import main_window
    import spectrum_align as sa

    assert main_window.ALIGN_QUADRATIC_MIN_REGIONS == 4
    # The skip reason the Help quotes is the one poly_rebin raises.
    try:
        sa.poly_rebin([1.0] * 4096, None, None, (-20.0, 1.03, -1.5e-4))
    except sa.AlignError as exc:
        reason = str(exc)
    else:
        raise AssertionError("a map that turns back was not refused")
    assert "turns back (is not strictly increasing) within channels" in reason
    howto, kb = _align_sections()
    assert f"Skipped: run4.txt ({reason})" in howto
    # The KB's size of a curvature that turns back a 4096-channel map
    # with b = 1: slope 1 + 2c*4095.5 = 0.
    c = 1.0 / (2 * 4095.5)
    assert round(c, 5) == 1.2e-4 and round(c * 4095.5 ** 2, -3) == 2000
    assert "1.2&middot;10 &minus;4" in kb and "about 2000 channels" in kb
    for section in (howto, kb):
        assert "four or more" in section
        assert "x' = a + b&middot;x + c&middot;x&sup2;" in section
        assert "turns back" in section
        assert "b + 2c&middot;x" in section
        assert "outermost regions" in section
        assert "Undo Alignment" in section
        # Two or three regions still give the straight line.
        assert "two or three regions" in section
        assert "always a straight line" not in section
        assert "never a quadratic" not in section
        assert "The map is always" not in section
        for sentence in re.split(r"(?<=[.:;])\s", section):
            if "always" in sentence and "straight line" in sentence:
                assert "two points" in sentence, sentence


def test_howto_quotes_a_quadratic_status_as_the_code_computes_it():
    """The example map is a real quadratic_map result, formatted with the
    status bar's own _with_error, so its digits are what Ctrl+J prints."""
    import inspect
    import main_window
    import spectrum_align as sa

    source = inspect.getsource(main_window.MainWindow._align_to_regions)
    assert 'text = f"{name} x\' = {_with_error(m.a, m.a_err)} + {_with_error(m.b, m.b_err)}·x"' in source
    assert 'text += f" {_quadratic_term(m.c, m.c_err)}"' in source
    assert "gain = m.b + 2.0 * m.c * (sum(found) / len(found))" in source
    found = [250.0, 700.0, 1300.0, 1900.0]
    p_ref = [237.29, 698.98, 1312.29, 1922.53]
    err = [0.05, 0.06, 0.07, 0.08]
    m = sa.quadratic_map(p_ref, err, found, err)
    w = main_window._with_error
    status = (f"run3.txt x' = {w(m.a, m.a_err)} + {w(m.b, m.b_err)}·x"
              f" {main_window._quadratic_term(m.c, m.c_err)}, χ²/ν {m.chi2_ndf:.2f}")
    assert m.c < 0
    assert f" − {w(abs(m.c), m.c_err)}·x²" in status
    assert " + -" not in status
    assert status.startswith("run3.txt x' = -19.96(13) + 1.02991(33)·x − 0.0000039")
    assert status.endswith("(16)·x², χ²/ν 0.98")
    howto, kb = _align_sections()
    assert _as_entities(status) in howto
    assert "250, 700, 1300 and 1900" in howto

    # The KB's numbers for the same fit: the error of x' between and
    # beyond the outermost regions, from the covariance, and the b-c
    # correlation.
    import numpy as np
    cov = np.array(m.cov)

    def err_at(x):
        v = np.array([1.0, x, x * x])
        return float(np.sqrt(v @ cov @ v))
    errs_inside = [err_at(x) for x in np.linspace(250.0, 1900.0, 34)]
    assert round(min(errs_inside), 2) == 0.05 and round(max(errs_inside), 2) == 0.11
    assert round(err_at(3000.0), 1) == 0.6 and round(err_at(4000.0), 1) == 1.4
    corr_bc = cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2])
    assert round(corr_bc, 2) == -0.97
    for quoted in ("0.05-0.11 channels", "0.6 channels at channel 3000",
                   "1.4 at 4000", "&minus;0.97", "&nu; = regions &minus; 3"):
        assert quoted in kb, quoted


def test_changelog_has_a_7_4_5_section_above_7_4_4():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as fh:
        log = fh.read()
    assert "## [7.4.5] - " in log
    new = log.split("## [7.4.5] - ", 1)[1].split("## [7.4.4]", 1)[0]
    assert log.index("## [7.4.5]") < log.index("## [7.4.4]")
    assert "four or more regions" in new and "turns back" in new
    assert "Contents" in new


class _HeadingCollector(HTMLParser):
    """Collects h2/h3 ids, every in-page href, all ids, and the links
    inside the Contents block."""

    def __init__(self):
        super().__init__()
        self.heading_ids = {"h2": [], "h3": []}
        self.heading_missing = []
        self.all_ids = []
        self.hrefs = []
        self.toc_hrefs = []
        self.first_toc_text = None
        self._div_depth = 0
        self._in_toc = False
        self._capture = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.all_ids.append(a["id"])
        if tag in self.heading_ids:
            if "id" in a:
                self.heading_ids[tag].append(a["id"])
            else:
                self.heading_missing.append(tag)
        if tag == "div":
            if a.get("id") == "contents":
                self._in_toc = True
                self._div_depth = 0
            if self._in_toc:
                self._div_depth += 1
        if tag == "a" and a.get("href", "").startswith("#"):
            self.hrefs.append(a["href"][1:])
            if self._in_toc:
                self.toc_hrefs.append(a["href"][1:])
                if self.first_toc_text is None and a["href"] != "#contents":
                    self._capture = True
                    self.first_toc_text = ""

    def handle_endtag(self, tag):
        if tag == "a":
            self._capture = False
        if tag == "div" and self._in_toc:
            self._div_depth -= 1
            if self._div_depth == 0:
                self._in_toc = False

    def handle_data(self, data):
        if self._capture:
            self.first_toc_text += data


def _kb_headings():
    c = _HeadingCollector()
    c.feed(build_knowledge_database_html())
    return c


def test_kb_every_h2_and_h3_has_a_unique_id():
    c = _kb_headings()
    assert not c.heading_missing
    assert len(c.heading_ids["h2"]) >= 30
    assert len(c.all_ids) == len(set(c.all_ids))


def test_kb_contents_links_every_heading_and_every_anchor_resolves():
    c = _kb_headings()
    headings = set(c.heading_ids["h2"]) | set(c.heading_ids["h3"])
    assert set(c.toc_hrefs) - {"contents"} == headings
    assert set(c.hrefs) <= set(c.all_ids)


def test_kb_contents_starts_with_the_first_section():
    c = _kb_headings()
    assert c.first_toc_text == "Why a tailed Gaussian?"
    assert c.heading_ids["h2"][0] == c.toc_hrefs[0]


def test_slug_has_no_markup_and_ids_clash_gets_suffix():
    slug = help_content._slug(
        "How the background is determined, and what <kbd>Ctrl+B</kbd> shows"
    )
    assert slug == "how-the-background-is-determined-and-what-ctrl-b-shows"
    assert "<" not in slug and "&" not in slug
    out = help_content._with_contents("<h1>T</h1><p>x</p><h2>A b</h2><h2>A b</h2>")
    assert 'id="a-b"' in out and 'id="a-b-2"' in out


def _howto_headings():
    c = _HeadingCollector()
    c.feed(help_content.build_howto_html())
    return c


def test_howto_contents_sits_after_the_shortcut_tables():
    page = help_content.build_howto_html()
    assert page.count('id="contents"') == 1
    contents = page.index('id="contents"')
    assert page.rindex('<h3 id="help-menu">', 0, contents) < contents
    assert contents < page.index('<h2 id="step-by-step-guides"')
    # nothing but the Help menu table between its heading and the contents
    between = page[page.index('<h3 id="help-menu">'):contents]
    assert "<h2" not in between and "<h3 id=" not in between.split("</h3>", 1)[1]


def test_howto_contents_links_every_heading_and_every_anchor_resolves():
    c = _howto_headings()
    assert not c.heading_missing
    assert len(c.heading_ids["h2"]) == 2
    guides = [i for i in c.heading_ids["h3"] if re.match(r"\d+-", i)]
    assert len(guides) == 17
    headings = set(c.heading_ids["h2"]) | set(c.heading_ids["h3"])
    assert set(c.toc_hrefs) - {"contents"} == headings
    assert set(c.hrefs) <= set(c.all_ids)
    assert len(c.all_ids) == len(set(c.all_ids))
    assert c.first_toc_text == "Keyboard shortcuts"


def test_howto_each_guide_has_a_back_link():
    page = help_content.build_howto_html()
    up = '<p class="toc-up"><a href="#contents">&uarr; Contents</a></p>\n'
    guide_ids = re.findall(r'<h3 id="(\d+-[^"]*)"', page)
    assert len(guide_ids) == 17
    for gid in guide_ids[1:]:
        assert page.count(up + f'<h3 id="{gid}">') == 1, gid
    # none before guide 1, none in the shortcut section; 16 in between + 1 at the end
    assert page.count(up) == 17
    assert page.rstrip().endswith("</html>")
    assert page.rindex(up) > page.index(f'<h3 id="{guide_ids[-1]}">')
    assert page.index(up) > page.index('<h2 id="step-by-step-guides"')


def test_kb_page_unchanged_by_the_before_option():
    body_h = "<h1>T</h1><p>x</p><h2>A</h2><h3>B</h3><h2>C</h2>"
    assert help_content._with_contents(body_h) == help_content._with_contents(
        body_h, before=None, back_level="2"
    )
    out = help_content._with_contents(body_h)
    assert out.count('<p class="toc-up"') == 3  # under the list, before C, at the end
    assert out.index('id="contents"') < out.index('<h2 id="a">')


def test_about_page_has_no_contents_block():
    assert 'id="contents"' not in build_about_html()


# ------------------------- 7.4.6: the automatic refit reads its background locally


def _refit_sections():
    return (_section(build_howto_html(), "12. Automatic calibration"),
            _section(build_knowledge_database_html(),
                     "How the automatic refit chooses its background"))


def test_help_says_the_refit_fits_neighbours_with_a_local_floating_background():
    import auto_calibrate
    import peak_search

    howto, kb = _refit_sections()
    inner = f"{peak_search.LOCAL_BG_INNER_FWHM:g}"
    outer = f"{peak_search.LOCAL_BG_INNER_FWHM + peak_search.BG_WINDOW_FWHM:g}"
    assert (inner, outer) == ("2.5", "4")
    weak = round(100 * peak_search.WEAK_NEIGHBOUR_FRACTION)
    for text in (howto, kb):
        assert f"{inner} to {outer} found widths" in text
        assert "floating straight line" in text
        assert f"at least {weak} % as prominent as the line" in text
        assert f"at most {peak_search.MAX_GROUP_NEIGHBOURS} neighbours" in text
    tie = round(100 * auto_calibrate.TIE_WIDTH_TOLERANCE)
    assert f"within {tie} % of the resolution trend" in kb
    assert f"off the trend by more than {tie} %" in kb
    assert "867, 964 and 1408 keV" in kb


def test_help_names_the_valley_fallback_and_the_suspicious_background_summary():
    import auto_calibrate
    import peak_search

    outcome = auto_calibrate.RefitOutcome()
    outcome.results = [object()]
    outcome.suspicious = [121.8, 344.3]
    quoted = outcome.summary("Eu-152").split("; ")[-1].rstrip(".")
    assert quoted == "2 fits with a suspicious background (121.8, 344.3 keV)"
    howto, kb = _refit_sections()
    for text in (howto, kb):
        assert "flagged, not dropped" in text or "A flagged fit is still exported" in text
        assert "dropped and counted in the status bar" in text
        assert "<i>2 fits with a suspicious background" not in text  # tags are stripped
        assert "2 fits with a suspicious background (121.8, 344.3 keV)" in text
    assert "A flagged fit is still exported" in kb
    assert f"{peak_search.VALLEY_WINDOW_FWHM:g} found width of the line wide" in kb
    assert "valleys beside the line" in howto
    assert (f"farther than {auto_calibrate.NEAR_WINDOW_FWHM:g} fitted widths from the "
            "outermost peak") in kb
    assert "outer edge of a window" in kb
    assert f"reduced chi-squared is above {auto_calibrate.SUSPICIOUS_CHI2:g}" in kb
    assert f"more than {round(100 * auto_calibrate.WIDTH_TREND_TOLERANCE)} % off the trend" in kb
    assert "first with the pinned source lines" in kb
    assert "which have the same line shape, and that shape has no tail" in kb
    assert "1085.8 keV (reduced chi-squared 596) lies beside the 1089.7 keV line" in kb
    assert "marked context" in kb
    for step in ("Step 1", "Step 2", "Step 3", "Step 4"):
        assert step in kb
    for what in ('"context": true', "trailing <code>context</code> column", "dagger"):
        assert what in re.sub(r"\s+", " ", build_knowledge_database_html()), what


def test_help_says_the_identification_pass_keeps_its_windows():
    _howto, kb = _refit_sections()
    assert "identification fits that Run makes" in kb
    assert "gain matching" in kb and "fit_one callers" in kb
    assert "replaces the identification fits before anything is exported" in kb


def test_installer_names_the_current_version():
    """installer.iss and the Windows INSTALL.md examples name the version of
    the newest CHANGELOG entry (scripts/release.py bump sets both). Read from
    the CHANGELOG, so a freeze does not need this test edited."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as fh:
        version = re.search(r"^## \[(\d+\.\d+\.\d+)\]", fh.read(), re.M).group(1)
    with open(os.path.join(root, "packaging", "windows", "installer.iss"),
              encoding="utf-8") as fh:
        assert f'#define AppVersion "{version}"' in fh.read()
    with open(os.path.join(root, "packaging", "windows", "INSTALL.md"),
              encoding="utf-8") as fh:
        guide = fh.read()
    named = re.findall(r"SpectraTools-v(\d+\.\d+\.\d+)-Setup\.exe", guide)
    assert named == [version] * 3, named


def test_changelog_has_a_7_4_6_section_above_7_4_5():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as fh:
        log = fh.read()
    assert "## [7.4.6] - " in log
    new = log.split("## [7.4.6] - ", 1)[1].split("## [7.4.5]", 1)[0]
    assert log.index("## [7.4.6]") < log.index("## [7.4.5]")
    for energy in ("867", "964", "1408"):
        assert energy in new
    assert "1292.78" in new and "674.64" in new

def _labr_self_section():
    kb = build_knowledge_database_html()
    heads = re.findall(r"<h2 id=\"[^\"]*\">(.*?)</h2>", kb)
    found = [h for h in heads if "labr" in h.lower() and "self" in h.lower()]
    assert len(found) == 1, heads
    text = _section(kb, found[0])
    return kb, heads, found[0], text


def test_kb_has_a_labr3_self_radiation_section_after_gain_matching():
    kb, heads, title, _text = _labr_self_section()
    gain = [i for i, h in enumerate(heads) if h == "Gain matching two detectors"]
    assert gain and heads.index(title) == gain[0] + 1
    contents = kb.split('<div id="contents"', 1)[1].split("</div>", 1)[0]
    assert f">{title}</a>" in contents


def test_labr3_self_radiation_section_gives_the_lines_and_their_effects():
    _kb, _heads, _title, text = _labr_self_section()
    flat = re.sub(r"\s+", " ", text)
    for what in ("1435.8", "788.7", "1473", "1441", "35 keV", "260", "1.5 Bq",
                 "1460.8", "867", "964", "automatic refit",
                 "How the automatic refit chooses its background",
                 "Subtract Spectra", "live time", "coincidence"):
        assert what in flat, what
    assert re.search(r"227\s*Ac", flat)
    coin = flat.split("Coincidence measurements.", 1)[1].split("</li>", 1)[0]
    coin = coin.split("Sources.", 1)[0]
    assert "35 keV" in coin and "1435.8" in coin
    assert "1050" in flat or "1 050" in flat
    assert "117" not in flat and "KRF" not in flat
    for source in ("Quarati", "arXiv:2007.07552", "S0969804315303328"):
        assert source in flat, source


def test_changelog_7_4_6_mentions_the_labr3_self_radiation_section():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as fh:
        log = fh.read()
    new = log.split("## [7.4.6] - ", 1)[1].split("## [7.4.5]", 1)[0]
    assert "Self-radiation of LaBr3" in new
