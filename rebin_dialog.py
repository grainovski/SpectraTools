"""The Matrix panel's Rebin... dialog (v7.0.1): X and Y factors, chosen
independently.

Only collects and checks the two factors; the work is matrix_rebin's and
the panel's. Kept free of exec()-time logic, like SymmetrizeDialog, so a
test can set the combos and read `factors` without a modal loop.
"""

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QGridLayout, QLabel, QVBoxLayout,
)

from channel_axis import to_channel
from matrix_rebin import binning_text, rebinned_axis, usable_factors

INTRO = (
    "Sums blocks of bins into one, X and Y independently, and opens the "
    "result in a new window; this one is left as it is. Counts (and the "
    "per-cell variance, when the matrix carries one) are summed exactly, "
    "and each new bin sits at the mean channel of the bins it holds, so a "
    "peak keeps its channel.")

#: Why a symmetrized matrix takes one factor for both axes.
SYMMETRIC_NOTE = (
    "This matrix is symmetrized: it is rebinned with the same factor on X "
    "and Y, so that it stays symmetric and its doubled diagonal stays "
    "where the error bars expect it.")


class RebinDialog(QDialog):
    def __init__(self, parent, shape, axes=None, symmetrized=False):
        super().__init__(parent)
        self.setWindowTitle("Rebin Matrix")
        self._ny, self._nx = (int(v) for v in shape)
        self._x_axis, self._y_axis = axes if axes is not None else (None, None)
        self.symmetrized = bool(symmetrized)
        #: (fx, fy) once a usable choice is made, else None.
        self.factors = None

        layout = QVBoxLayout(self)
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        grid = QGridLayout()
        grid.addWidget(QLabel("X factor"), 0, 0)
        grid.addWidget(QLabel("Y factor"), 1, 0)
        self.x_combo = QComboBox()
        self.y_combo = QComboBox()
        for combo, n in ((self.x_combo, self._nx), (self.y_combo, self._ny)):
            for f in usable_factors(n):
                combo.addItem(f"×{f}", f)
        grid.addWidget(self.x_combo, 0, 1)
        grid.addWidget(self.y_combo, 1, 1)
        layout.addLayout(grid)
        self.symmetric_note = None
        if self.symmetrized:
            self.y_combo.setEnabled(False)
            self.symmetric_note = QLabel(SYMMETRIC_NOTE)
            self.symmetric_note.setWordWrap(True)
            layout.addWidget(self.symmetric_note)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.x_combo.currentIndexChanged.connect(self._recompute)
        self.y_combo.currentIndexChanged.connect(self._recompute)
        self._recompute()

    def set_factors(self, fx, fy):
        """Select (fx, fy) as a user would; for tests and callers."""
        self.x_combo.setCurrentIndex(self.x_combo.findData(int(fx)))
        if not self.symmetrized:
            self.y_combo.setCurrentIndex(self.y_combo.findData(int(fy)))
        self._recompute()

    def _axis_text(self, name, n, f, axis):
        new = n // f
        width = rebinned_axis(axis, f)
        chans = 1.0 if width is None else width.width
        text = f"{name}: {n:,} → {new:,} bins of {chans:g} channel{'s' if chans != 1 else ''}"
        left = n - new * f
        if left:
            lo = float(to_channel(axis, new * f))
            hi = float(to_channel(axis, n - 1))
            text += (f"; the last {left} bin(s), channel {lo:g} to {hi:g}, do not "
                     f"fill a whole ×{f} bin and are left out (the counts in them "
                     f"are reported)")
        return text + "."

    def _recompute(self, *_):
        if self.symmetrized:
            self.y_combo.blockSignals(True)
            self.y_combo.setCurrentIndex(self.y_combo.findData(self.x_combo.currentData()))
            self.y_combo.blockSignals(False)
        fx, fy = self.x_combo.currentData(), self.y_combo.currentData()
        if fx is None or fy is None:
            self.factors = None
            self.summary.setText("No factor fits this matrix.")
        elif fx == 1 and fy == 1:
            self.factors = None
            self.summary.setText("Choose a factor above ×1 for X, Y or both.")
        else:
            self.factors = (int(fx), int(fy))
            self.summary.setText(
                f"Rebinned {binning_text(fx, fy)}.\n"
                + self._axis_text("X", self._nx, int(fx), self._x_axis) + "\n"
                + self._axis_text("Y", self._ny, int(fy), self._y_axis))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            self.factors is not None)
