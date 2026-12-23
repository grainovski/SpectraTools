"""Qt dialog for setting a channel/energy Calibration -- the thin UI
layer on top of calibration.py's pure logic."""

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from calibration import (
    Calibration, CalibrationError, CalibrationFileError, read_coefficients_file,
    write_coefficients_file)


class CalibrationDialog(QDialog):
    """`result_calibration`/`result_active` are set only after a
    successful OK (`_on_accept` calls `self.accept()`); both stay at
    their initial `None`/`False` if the dialog is cancelled or closed
    without a valid OK."""

    def __init__(self, parent, initial=None, initially_active=False, default_path=""):
        super().__init__(parent)
        self._default_path = default_path
        self.setWindowTitle("Calibration")
        self.result_calibration = None
        self.result_active = False
        self._initial = initial

        self._linear_radio = QRadioButton("Linear")
        self._quadratic_radio = QRadioButton("Quadratic")
        self._linear_radio.setChecked(True)
        self._quadratic_radio.toggled.connect(self._update_c_field_visibility)
        self._linear_radio.toggled.connect(self._update_c_field_visibility)

        self._a_field = QLineEdit()
        self._b_field = QLineEdit()
        self._c_field = QLineEdit()
        self._c_label = QLabel("c:")

        self._load_button = QPushButton("Load from file...")
        # Through a lambda: clicked() passes a `checked` bool, which would
        # land in _on_load_file's optional `path` -- and open(False) opens
        # file descriptor 0, standard input.
        self._load_button.clicked.connect(lambda: self._on_load_file())
        self._save_button = QPushButton("Save to file...")
        self._save_button.clicked.connect(lambda: self._on_save_file())

        self._active_checkbox = QCheckBox("Active")

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)

        type_row = QHBoxLayout()
        type_row.addWidget(self._linear_radio)
        type_row.addWidget(self._quadratic_radio)

        form = QFormLayout()
        form.addRow("a:", self._a_field)
        form.addRow("b:", self._b_field)
        form.addRow(self._c_label, self._c_field)

        layout = QVBoxLayout(self)
        layout.addLayout(type_row)
        layout.addLayout(form)
        file_row = QHBoxLayout()
        file_row.addWidget(self._load_button)
        file_row.addWidget(self._save_button)
        layout.addLayout(file_row)
        layout.addWidget(self._active_checkbox)
        layout.addWidget(button_box)

        if initial is not None:
            self._quadratic_radio.setChecked(initial.kind == "quadratic")
            self._linear_radio.setChecked(initial.kind == "linear")
            self._a_field.setText(str(initial.a))
            self._b_field.setText(str(initial.b))
            self._c_field.setText(str(initial.c))
        self._active_checkbox.setChecked(initially_active)
        self._update_c_field_visibility()

    def _update_c_field_visibility(self):
        is_quadratic = self._quadratic_radio.isChecked()
        self._c_field.setVisible(is_quadratic)
        self._c_label.setVisible(is_quadratic)

    def _on_load_file(self, path=None):
        """Fill the fields from a file: either a plain coefficients file
        (one number per line; two numbers are a linear calibration, three a
        quadratic one), or an efficiency saved by this program.

        The second matters because it is the only place an energy
        calibration the program produced is ever written down. A saved
        efficiency records the exact calibration it was made under, kind
        included, so loading one sets the linear/quadratic choice as well as
        the numbers -- a plain coefficients file says its kind by how many
        numbers it holds.

        `path` skips the file dialog, which is how the tests reach this.
        """
        from efficiency_io import (
            SavedEfficiencyError, is_saved_efficiency, read_energy_calibration)

        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load Calibration Coefficients", "",
                "Text files (*.txt);;All files (*)"
            )
            if not path:
                return
        if is_saved_efficiency(path):
            try:
                calibration = read_energy_calibration(path)
            except SavedEfficiencyError as exc:
                QMessageBox.warning(self, "Calibration", str(exc))
                return
            quadratic = calibration.kind == "quadratic"
            self._quadratic_radio.setChecked(quadratic)
            self._linear_radio.setChecked(not quadratic)
            self._a_field.setText(str(calibration.a))
            self._b_field.setText(str(calibration.b))
            self._c_field.setText(str(calibration.c))
            self._update_c_field_visibility()
            return
        try:
            values = read_coefficients_file(path)
        except CalibrationFileError as exc:
            QMessageBox.warning(self, "Calibration", str(exc))
            return
        quadratic = len(values) == 3
        self._quadratic_radio.setChecked(quadratic)
        self._linear_radio.setChecked(not quadratic)
        self._a_field.setText(str(values[0]))
        self._b_field.setText(str(values[1]))
        if quadratic:
            self._c_field.setText(str(values[2]))
        self._update_c_field_visibility()

    def _calibration_from_fields(self):
        """The Calibration the fields describe, or None after showing why
        they do not describe one."""
        try:
            a = float(self._a_field.text())
            b = float(self._b_field.text())
            c = float(self._c_field.text()) if self._quadratic_radio.isChecked() else 0.0
        except ValueError:
            QMessageBox.warning(self, "Calibration", "Coefficients must be valid numbers.")
            return None
        kind = "quadratic" if self._quadratic_radio.isChecked() else "linear"
        try:
            return Calibration(kind=kind, a=a, b=b, c=c)
        except CalibrationError as exc:
            QMessageBox.warning(self, "Calibration", str(exc))
            return None

    def _on_save_file(self, path=None):
        """Write the coefficients in the fields to a file that Load from
        file... reads back. `path` skips the file dialog (tests)."""
        calibration = self._calibration_from_fields()
        if calibration is None:
            return
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Calibration Coefficients", self._default_path,
                "Text files (*.txt);;All files (*)"
            )
            if not path:
                return
        try:
            write_coefficients_file(path, calibration)
        except Exception as exc:  # a slot must not let anything escape
            QMessageBox.warning(
                self, "Calibration",
                f"Could not write {path}: {getattr(exc, 'strerror', None) or exc}")

    def _on_accept(self):
        calibration = self._calibration_from_fields()
        if calibration is None:
            return
        # Nothing changed: the fitted calibration itself, with its
        # covariance, which the fields do not show (7.5.0). Without it
        # every keV uncertainty would lose the calibration's part.
        if calibration == self._initial:
            calibration = self._initial
        self.result_calibration = calibration
        self.result_active = self._active_checkbox.isChecked()
        self.accept()
