"""7.0.3: plots keep the window's space.

User, on step 3 under the new zoom toolbar: "this is also unusable" -- the
three gain-match plots were squeezed to 116 px. And on a maximized matrix
panel: "problem with rescaling the window" -- the spare height was shared
among the button row, the toolbar and the plot, so the buttons floated in
a gap. Each check has a must-fail control in the same terms.
"""

import os

from PySide6.QtWidgets import QApplication

import gain_match_dialog as D
from listmode_session import ListModeSession, place_over
from main_window import MainWindow
from matrix_panel import MatrixPanel
from test_gain_match_dialog import AREAS, C0, QUAD_TRUTH, _singles
from flows import wait_flow

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def test_step3_plots_keep_their_floor(qapp):
    dlg = D.GainMatchDialog(ListModeSession(
        singles=_singles(QUAD_TRUTH, C0, AREAS, seed=11)))
    wait_flow(dlg.find_and_pair())
    place_over(dlg, None)
    dlg.show()
    QApplication.processEvents()
    assert dlg.canvas.height() >= D.MIN_PLOT_HEIGHT
    # Control: without the floor the same dialog squeezes the plots.
    dlg.canvas.setMinimumHeight(0)
    dlg.resize(dlg.width(), 500)
    QApplication.processEvents()
    assert dlg.canvas.height() < D.MIN_PLOT_HEIGHT
    dlg.close()
    dlg.deleteLater()


def test_a_tall_matrix_panel_gives_the_height_to_the_plot(qapp):
    panel = MatrixPanel(MainWindow(), os.path.join(FIXTURES, "gg.mtx"))
    # A background-subtracted matrix shows "Variance: P + w2R" in the top
    # bar; that label (vertical policy Preferred, like the canvas) is what
    # took a share of the height in the user's maximized _gg_sub panel.
    panel.variance_label.setVisible(True)
    panel.show()
    panel.resize(1200, 600)
    QApplication.processEvents()
    short = panel.canvas.height()
    toolbar_y = panel.nav_toolbar.y()
    panel.resize(1200, 1400)
    QApplication.processEvents()
    grown = panel.canvas.height() - short
    assert grown >= 790                         # (nearly) all 800 px
    assert panel.nav_toolbar.y() == toolbar_y   # the bars did not move
    # Control: with no stretch the layout spreads the height around.
    layout = panel.centralWidget().layout()
    layout.setStretchFactor(panel.canvas, 0)
    QApplication.processEvents()
    assert panel.nav_toolbar.y() > toolbar_y + 50
    panel.close()
    panel.deleteLater()
