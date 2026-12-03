import os

# Must be set before any PySide6/Qt import, including ones triggered by
# importing project modules below -- lets the Qt-dependent tests in this
# suite run headlessly without requiring the environment variable to be
# set externally every time.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import atexit
import shutil
import tempfile

import pytest
from PySide6.QtCore import QEvent, QSettings
from PySide6.QtWidgets import QApplication

# --- keep the suite out of the user's real settings --------------------
#
# settings.Settings is QSettings(ORG_NAME, APP_NAME) with no injection
# point, so every test that opens a dialog wrote to the developer's own
# per-user store -- the registry on Windows, under
# HKCU\SOFTWARE\PeakFinderFitting\SpectraTools.
#
# That is not hypothetical. It put pytest temp paths into last_folder,
# last_source_folder and recent_files on this machine, and the stale
# last_source_folder then sent the real application's "Load source..."
# dialog into a pytest temp directory instead of the .sou files shipped
# with it -- breaking a hand-verification of v5.2.3 that was supposed to
# catch exactly what the tests cannot.
#
# Redirecting has to happen HERE, at import, before anything constructs a
# Settings(). settings.py:10 is the ONLY QSettings construction in the
# application, which is what makes one seam enough.
#
# QSettings.setDefaultFormat(IniFormat) looks like the obvious lever and
# does NOT work: PySide6's two-argument QSettings(organization,
# application) still resolves to NativeFormat, i.e. the registry on
# Windows, even after the default reports Ini. Measured, not assumed --
# the explicit four-argument form is the one that honours setPath. So the
# constructor settings.py reaches for is replaced with that form.
_SETTINGS_DIR = tempfile.mkdtemp(prefix="spectratools-qsettings-")
QSettings.setPath(
    QSettings.Format.IniFormat, QSettings.Scope.UserScope, _SETTINGS_DIR
)

import settings as _settings

_REAL_QSETTINGS = _settings.QSettings


def _isolated_qsettings(*args, **kwargs):
    """QSettings(ORG, APP) -> an Ini file under the temp directory."""
    return _REAL_QSETTINGS(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, *args, **kwargs
    )


_settings.QSettings = _isolated_qsettings
atexit.register(shutil.rmtree, _SETTINGS_DIR, True)


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def close_all_windows():
    """Close every top-level window, releasing what it holds.

    One QApplication serves the whole session, so a window a test leaves
    open stays open for every test that follows. That is not a leak in
    the app -- MatrixPanel.closeEvent drops its decoded matrix and
    MainWindow.closeEvent closes its panels first -- but those handlers
    only run if something closes the window, and tests overwhelmingly do
    not: test_matrix_panel.py alone opens 75 panels and closes none.

    Each abandoned panel keeps an 8192x8192 matrix (512 MB) reachable
    through the Qt signal closures made in its __init__, which capture
    `self`. Measured before this existed: a four-file Qt run climbed from
    1.6 GB to 3.4 GB over 57 minutes, and a full run died at 52% with a
    Windows access violation inside a MainWindow constructor.

    close() rather than deleteLater() alone: it is close() that triggers
    the closeEvent handlers doing the releasing, and deleting the widget
    without closing it would skip them.
    """
    app = QApplication.instance()
    if app is None:
        return
    for widget in list(app.topLevelWidgets()):
        try:
            widget.close()
            # Only windows nobody owns. topLevelWidgets() also lists popups
            # that belong to another widget -- a QComboBox's dropdown frame,
            # the QMenus of tool buttons and menu bars -- and deleting one of
            # those behind its owner's back leaves the owner holding a
            # dangling pointer: the combo box touches its dead dropdown when
            # it is destroyed in turn, inside its panel, and the process dies
            # with an access violation. That crashed ~1 run in 3 of
            # test_matrix_heatmap.py + test_matrix_integration.py +
            # test_matrix_panel.py, always while destroying a MatrixPanel,
            # and a full run at 58%. Owned popups are destroyed with their
            # owner, so skipping them here loses nothing.
            if widget.parent() is None:
                widget.deleteLater()
        except RuntimeError:
            # Already destroyed on the C++ side -- closing a MainWindow
            # cascades to its panels, so a widget listed a moment ago can
            # be gone by the time this loop reaches it.
            pass
    app.processEvents()
    _settle_flows()
    # deleteLater only POSTS a DeferredDelete event, and processEvents()
    # does not deliver those outside a running event loop -- which this
    # suite never starts. So without this line nothing closed here was ever
    # destroyed: every MainWindow, panel and dialog, and every QMenu (each
    # a top-level of its own), stayed queued and listed by
    # topLevelWidgets() until some test happened to spin a real loop.
    # Measured on a full run before this: the count reached ~2,500, and
    # because this loop and MainWindow.closeEvent both walk that list,
    # trivial tests took ~2.5 s each and the suite 43 min to over 2 h
    # (1 h 16 min for v6.3.1 on NUCLINO-III).
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _settle_flows(timeout=60.0):
    """Let every dialog_utils flow that can end on its own end: a job's
    worker finishing, a step's resume after close_all_windows closed it
    (7.1.1). A flow left mid-way would otherwise resume in a later test,
    and a QThread still running when its owner is destroyed aborts the
    process."""
    import time

    import dialog_utils
    from PySide6.QtCore import QEventLoop, QTimer

    deadline = time.monotonic() + timeout
    while (dialog_utils.unsettled_flows() or dialog_utils.running_jobs()) \
            and time.monotonic() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()
    dialog_utils.wait_for_running_jobs()


@pytest.fixture(autouse=True)
def _close_windows_after_each_test():
    """Teardown, so a test still sees whatever it opened while it runs --
    several assert on windows they deliberately leave open."""
    yield
    close_all_windows()


@pytest.fixture(autouse=True)
def _no_job_left_running():
    """7.1.1: a job no longer blocks the call that starts it, so a test
    that asserts right after that call, without waiting for the flow
    (tests/flows.py), may pass on the state from BEFORE the job. Such a
    test ends with the job still running or its continuation not yet
    run: fail it, after letting the job end. Set up after
    _close_windows_after_each_test, so this runs first at teardown,
    while the test's windows are still open."""
    yield
    import dialog_utils
    unsettled = repr(dialog_utils.unsettled_flows())
    if unsettled != "[]":
        _settle_flows()
        pytest.fail(f"the test ended with a job or its continuation still "
                    f"pending: {unsettled} -- wait for the flow "
                    f"(tests/flows.py) before asserting")


@pytest.fixture(autouse=True)
def _no_remembered_listmode_output_folder():
    """Forget Sort List-Mode's remembered step-5 folder before each test.

    The redirected settings file above is one file for the whole session,
    and a step-5 save remembers its folder there (7.0.1); pytest keeps
    every tmp_path until the session ends, so without this a later test's
    step 5 would open in an earlier test's folder instead of its run's."""
    _settings.Settings().set_listmode_output_folder("")
    yield


@pytest.fixture(autouse=True)
def _isolated_matrix_cache(tmp_path_factory, monkeypatch):
    """Point the on-disk matrix cache at a scratch directory for every
    test.

    Two things go wrong without this, and both bit during development.
    A test that patches load_mtx to observe the decode is silently
    satisfied by a cache entry some earlier test wrote, so it passes or
    fails depending on the order tests happen to run in. And a suite run
    leaves real cache files -- hundreds of megabytes, for the larger
    fixtures -- in the developer's own profile.

    Autouse rather than opt-in: any test that opens a matrix touches the
    cache, whether or not it mentions caching, so opting in would mean
    remembering on every future test.
    """
    import matrix_cache

    monkeypatch.setenv(
        matrix_cache.CACHE_DIR_ENV,
        str(tmp_path_factory.mktemp("matrix-cache")),
    )
