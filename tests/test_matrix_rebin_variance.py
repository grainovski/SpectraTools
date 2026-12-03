"""v7.0.1, plan sections C and E: rebinning X and Y independently, and the
subtraction variance Var = P + w² R carried from the sort to the panel.

Every expected number is recomputed here independently of the code under
test (plain loops / numpy over the same synthetic data), and the key ones
have a must-fail control that shows the comparison can tell right from
wrong.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

import listmode_output_dialog as lod
import rebin_dialog
from channel_axis import ChannelAxis
from gain_match import GainMatch
from json_matrix_io import (
    axis_for_compression, compress_matrix, load_json_matrix_full,
    load_json_matrix_with_meta, save_json_matrix,
)
from listmode_output_dialog import ListModeOutputDialog, OutputChoice, sort_and_write
from listmode_session import ListModeSession
from listmode_sort import (
    Pairs, SparseMatrix, stochastic_round, subtract,
    subtraction_variance, to_dense, window_mask, window_weight,
)
from main_window import MainWindow
from matrix_cut import compute_cut_with_variance
from matrix_rebin import (
    RebinError, binning_suffix, rebin_dense, rebin_sparse, rebinned_axis,
)
from matrix_symmetrize import DEFAULT_SEED
from mtx_io import load_mtx, save_mtx
from flows import settle, wait_flow

G = 10_000
MAX = 2_000_000
NCHAN = 64
PROMPT = (-G, G)
RANDOMS = [(-MAX, -500_000), (500_000, MAX)]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _block_sum(m, fx, fy):
    """Independent rebin: explicit loops over whole blocks."""
    ny, nx = m.shape
    out = np.zeros((ny // fy, nx // fx), dtype=float)
    for r in range(ny // fy):
        for c in range(nx // fx):
            out[r, c] = m[r * fy:(r + 1) * fy, c * fx:(c + 1) * fx].sum()
    return out


def _synthetic_pairs(seed=3, n_prompt=4000, n_random=6000):
    rng = np.random.default_rng(seed)
    p_dt = rng.choice([-G, 0, G], size=n_prompt, p=[0.05, 0.9, 0.05])
    p_ex = rng.choice([10, 30, 50], size=n_prompt)
    p_ey = rng.choice([12, 33], size=n_prompt)
    k = MAX // G
    r_dt = rng.integers(-k, k + 1, size=n_random) * G
    r_ex = rng.integers(0, NCHAN, size=n_random)
    r_ey = rng.integers(0, NCHAN, size=n_random)
    return Pairs(np.concatenate([p_dt, r_dt]).astype(np.int64),
                 np.concatenate([p_ex, r_ex]).astype(np.int64),
                 np.concatenate([p_ey, r_ey]).astype(np.int64))


def _session(tmp_path, gain=False):
    run = tmp_path / "Run_A"
    (run / "UNFILTERED").mkdir(parents=True)
    s = ListModeSession(path=str(run / "UNFILTERED" / "SData_Run_A.root"),
                        max_dt_ps=MAX, nchan=NCHAN)
    s.listmode = SimpleNamespace(granularity_ps=G)
    s.pairs = _synthetic_pairs()
    if gain:
        s.gain = GainMatch([1.5, 0.93], nchan=NCHAN)
    else:
        s.gain_skipped = True
    s.prompt_window = PROMPT
    s.random_windows = list(RANDOMS)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(PROMPT, RANDOMS, G, MAX)
    return s


def _expected_p_r(s):
    """Dense P and R, gain skipped, straight from the pairs."""
    pm = window_mask(s.pairs.dt, s.prompt_window, G)
    rm = window_mask(s.pairs.dt, s.random_windows, G)
    P = np.zeros((NCHAN, NCHAN))
    R = np.zeros((NCHAN, NCHAN))
    np.add.at(P, (s.pairs.ey[pm], s.pairs.ex[pm]), 1)
    np.add.at(R, (s.pairs.ey[rm], s.pairs.ex[rm]), 1)
    return P, R


@pytest.fixture
def popups(monkeypatch):
    seen = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: seen.append((_n, a[2] if len(a) > 2 else ""))))
    return seen


def _signed_with_variance(n=48, seed=8, w=1 / 3):
    """S = P - w R and V = P + w² R, dense, with a coincidence line."""
    rng = np.random.default_rng(seed)
    P = rng.poisson(0.6, (n, n)).astype(float)
    R = rng.poisson(2.0, (n, n)).astype(float)
    a, b, c = n * 20 // 48, n * 30 // 48, n * 33 // 48
    P[a, b] += 400
    P[a, b + 1] += 150
    P[c, b] += 220
    return P - w * R, P + w * w * R


def _cut_on(panel, axis, lo, hi, bg=()):
    """Gate as hold-C / hold-G clicks would, then Activate Cut."""
    if panel.working_axis != axis:
        panel.axis_selector.setCurrentIndex(panel.axis_selector.findData(axis))
    state = panel.cut_controller.state
    state.add_cut_click(panel.display_to_channel(lo))
    state.add_cut_click(panel.display_to_channel(hi))
    for blo, bhi in bg:
        state.add_bg_click(panel.display_to_channel(blo))
        state.add_bg_click(panel.display_to_channel(bhi))
    panel._activate_cut()
    return panel.main_window.spectra[-1]


# ----------------------------------------------------------------------
# C. Rebinning: the arithmetic
# ----------------------------------------------------------------------

def test_rebin_dense_per_axis_factors_are_exact_block_sums():
    rng = np.random.default_rng(1)
    m = rng.integers(0, 50, size=(64, 96))           # ny = 64, nx = 96
    out, left = rebin_dense(m, fx=4, fy=2)
    assert out.shape == (32, 24) and out.dtype == np.int64 and left == 0
    np.testing.assert_array_equal(out, _block_sum(m, 4, 2))
    assert out.sum() == m.sum()
    # Must-fail control: the factors swapped give another matrix.
    swapped, _ = rebin_dense(m, fx=2, fy=4)
    assert swapped.shape != out.shape
    # Float input stays float and exact.
    f = m / 3.0
    outf, _ = rebin_dense(f, 4, 2)
    np.testing.assert_allclose(outf, _block_sum(f, 4, 2), rtol=0, atol=1e-9)


def test_rebin_remainder_is_left_out_and_reported():
    rng = np.random.default_rng(2)
    m = rng.integers(0, 9, size=(1023, 1023))        # a ROOT CoMPASS matrix
    out, left = rebin_dense(m, 2, 4)
    assert out.shape == (255, 511)
    np.testing.assert_array_equal(out, _block_sum(m, 2, 4))
    assert left == m.sum() - m[:1020, :1022].sum() > 0
    assert out.sum() + left == m.sum()


def test_rebin_sparse_matches_dense_and_refuses_ragged_factors():
    rng = np.random.default_rng(3)
    m = rng.integers(-3, 4, size=(32, 64)).astype(float) * 0.5
    flat = np.flatnonzero(m)
    shape, idx, vals, left = rebin_sparse(m.shape, flat, m.ravel()[flat], 8, 2)
    dense = np.zeros(shape[0] * shape[1])
    dense[idx] = vals
    np.testing.assert_allclose(dense.reshape(shape), _block_sum(m, 8, 2), atol=1e-12)
    assert left == 0
    with pytest.raises(RebinError):
        rebin_sparse((30, 64), [0], [1.0], 8, 4, exact=True)


def test_rebinned_axes_put_each_bin_at_its_mean_channel():
    assert rebinned_axis(None, 1) is None
    assert rebinned_axis(None, 4) == ChannelAxis(1.5, 4.0) == axis_for_compression(4)
    assert rebinned_axis(ChannelAxis(7.5, 16.0), 2) == ChannelAxis(15.5, 32.0)
    assert binning_suffix(1, 1) == "" and binning_suffix(4, 4) == "_x4"
    assert binning_suffix(2, 8) == "_x2y8"


def test_a_peak_keeps_its_channel_through_a_rebin():
    """A broad line at X = 300.3, Y = 500.7 ADC channels. Its centroid on
    the rebinned axes is the same channel (to 0.02); read as bin * f it
    would be (f - 1)/2 low -- the must-fail control."""
    rng = np.random.default_rng(4)
    x = np.rint(rng.normal(300.3, 18.0, 200_000)).astype(int)
    y = np.rint(rng.normal(500.7, 25.0, 200_000)).astype(int)
    m = np.zeros((1024, 1024), dtype=np.int64)
    np.add.at(m, (y, x), 1)
    fx, fy = 4, 8
    out, _ = rebin_dense(m, fx, fy)
    ax, ay = rebinned_axis(None, fx), rebinned_axis(None, fy)
    px, py = out.sum(axis=0), out.sum(axis=1)
    cx = (ax.to_channel(np.arange(px.size)) * px).sum() / px.sum()
    cy = (ay.to_channel(np.arange(py.size)) * py).sum() / py.sum()
    raw_x = (np.arange(1024) * m.sum(axis=0)).sum() / m.sum()
    raw_y = (np.arange(1024) * m.sum(axis=1)).sum() / m.sum()
    # Not exact: a bin's channel is the mean of its channels, not of its
    # counts; across a broad line that averages to a few thousandths.
    assert cx == pytest.approx(raw_x, abs=0.02)
    assert cy == pytest.approx(raw_y, abs=0.02)
    naive = (fx * np.arange(px.size) * px).sum() / px.sum()
    assert abs(naive - raw_x) > 1.0


# ----------------------------------------------------------------------
# C. Rebin... in the Matrix panel
# ----------------------------------------------------------------------

def _accept_with(monkeypatch, fx, fy):
    def exec_(self):
        self.set_factors(fx, fy)
        return 1
    monkeypatch.setattr(rebin_dialog.RebinDialog, "exec", exec_)


def test_rebin_button_opens_a_new_panel_and_leaves_the_original(qapp, monkeypatch, popups):
    rng = np.random.default_rng(5)
    m = rng.integers(0, 20, size=(64, 128))
    m[40, 100] += 5000                               # Y = 40, X = 100
    window = MainWindow()
    panel = window._open_matrix_panel("C:/runs/synthetic.mtx", matrix=m)
    original = panel.matrix
    assert panel.rebin_button.text() == "Rebin..."
    _accept_with(monkeypatch, 4, 2)
    before = len(window._matrix_panels)
    panel.rebin_button.click()
    settle()
    assert popups == []
    assert len(window._matrix_panels) == before + 1
    new = window._matrix_panels[-1]
    np.testing.assert_array_equal(new.matrix, _block_sum(m, 4, 2))
    assert new.channel_axes == {"x": ChannelAxis(1.5, 4.0), "y": ChannelAxis(0.5, 2.0)}
    assert Path(new.path).name == "synthetic_x4y2.mtx"
    assert new.variance is None and new.spectra[0].variance is None
    # The peak cell reads at its channels through the new axes.
    r, c = np.unravel_index(np.argmax(new.matrix), new.matrix.shape)
    assert abs(new.channel_axes["x"].to_channel(c) - 100) <= 1.5
    assert abs(new.channel_axes["y"].to_channel(r) - 40) <= 0.5
    # The original is untouched.
    assert panel.matrix is original and panel.matrix.shape == (64, 128)
    new.close(); panel.close(); window.close()


def test_rebin_of_a_root_matrix_reports_the_remainder(qapp, monkeypatch, popups):
    path = str(Path(__file__).parent / "fixtures" / "compass" / "co60.root")
    window = MainWindow()
    window._open_root_matrix(
        path, "ENERGY_ENERGY/_F_EvsECH0@DT5780SCP_58363_CH1@DT5780SCP_58363;1")
    panel = window._matrix_panels[-1]
    m = np.asarray(panel.matrix)
    ny, nx = m.shape
    _accept_with(monkeypatch, 2, 4)
    panel.rebin_button.click()
    settle()
    new = window._matrix_panels[-1]
    assert new is not panel
    assert new.matrix.shape == (ny // 4, nx // 2)
    left = m.sum() - m[:ny // 4 * 4, :nx // 2 * 2].sum()
    assert new.matrix.sum() + left == m.sum()
    for a, f in (("x", 2), ("y", 4)):
        old = panel.channel_axes[a]
        assert new.channel_axes[a] == ChannelAxis(old.offset + old.width * (f - 1) / 2,
                                                  old.width * f)
    if left:
        assert popups and popups[-1][0] == "information" and f"{left:g}" in popups[-1][1]
    new.close(); panel.close(); window.close()


def test_rebin_refusals(qapp, monkeypatch, popups):
    import system_memory

    window = MainWindow()
    panel = window._open_matrix_panel("a.json", matrix=np.ones((16, 16)))
    # Both x1: the dialog's OK stays disabled.
    d = rebin_dialog.RebinDialog(panel, (16, 16))
    d.set_factors(1, 1)
    assert d.factors is None
    from PySide6.QtWidgets import QDialogButtonBox
    assert not d.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    d.set_factors(2, 1)
    assert d.factors == (2, 1)
    with pytest.raises(RebinError):
        panel._rebin_with(1, 1)
    with pytest.raises(RebinError):
        panel._rebin_with(32, 1)                     # larger than the axis
    # Not enough memory: refused through the button, nothing opened.
    monkeypatch.setattr(system_memory, "available_bytes", lambda: 1000)
    _accept_with(monkeypatch, 2, 2)
    before = len(window._matrix_panels)
    panel.rebin_button.click()
    settle()
    assert len(window._matrix_panels) == before
    assert popups[-1][0] == "warning" and "needs about" in popups[-1][1]
    # A symmetrized matrix takes one factor for both axes.
    monkeypatch.setattr(system_memory, "available_bytes", lambda: None)
    m = np.arange(256, dtype=np.int64).reshape(16, 16)
    sym = window._open_matrix_panel("s.json", matrix=m + m.T,
                                    symmetric_diagonal=np.diag(m))
    with pytest.raises(RebinError, match="same factor"):
        sym._rebin_with(2, 4)
    sym.close(); panel.close(); window.close()


def test_rebinning_a_symmetrized_matrix_keeps_it_symmetrized(qapp):
    rng = np.random.default_rng(6)
    M = rng.integers(0, 30, size=(32, 32))
    S = M + M.T
    window = MainWindow()
    panel = window._open_matrix_panel("s.json", matrix=S, symmetric_diagonal=np.diag(M))
    new = panel._rebin_with(4, 4)
    Mr = _block_sum(M, 4, 4)
    np.testing.assert_array_equal(new.matrix, Mr + Mr.T)
    np.testing.assert_array_equal(new.symmetric_diagonal, np.diag(Mr))
    assert "(symmetrized)" in new.windowTitle()
    new.close(); panel.close(); window.close()


def test_symmetrize_refuses_unequal_binnings_and_allows_equal(qapp, popups):
    rng = np.random.default_rng(7)
    m = rng.integers(0, 9, size=(128, 64))           # ny = 128, nx = 64
    window = MainWindow()
    panel = window._open_matrix_panel("u.mtx", matrix=m)
    unequal = panel._rebin_with(2, 4)                # 32 x 32, widths 2 and 4
    assert unequal.matrix.shape == (32, 32)
    before = len(window._matrix_panels)
    unequal.symmetrize_button.click()
    settle()
    assert len(window._matrix_panels) == before
    assert popups[-1][0] == "information" and "binned differently" in popups[-1][1]
    # Must-fail control: equal binnings are not refused by this rule.
    square = window._open_matrix_panel("q.mtx", matrix=rng.integers(0, 9, (64, 64)))
    equal = square._rebin_with(2, 2)
    assert equal._binning_mismatch() is None
    for p in (equal, square, unequal, panel):
        p.close()
    window.close()


# ----------------------------------------------------------------------
# E. The variance: the sort
# ----------------------------------------------------------------------

def test_subtraction_variance_is_p_plus_w_squared_r_exactly():
    P = SparseMatrix((4, 4), np.array([0, 5, 9]), np.array([3, 1, 2]))
    R = SparseMatrix((4, 4), np.array([5, 9, 15]), np.array([4, 6, 1]))
    w = 3 / 302
    V = subtraction_variance(P, R, w)
    dense = to_dense(V)
    expected = np.zeros(16)
    expected[[0, 5, 9]] += [3, 1, 2]
    expected[[5, 9, 15]] += np.array([4, 6, 1]) * w * w
    np.testing.assert_array_equal(dense.ravel(), expected)
    # A cell where S cancels to zero still has its variance.
    S = subtract(SparseMatrix((1, 2), np.array([0]), np.array([3])),
                 SparseMatrix((1, 2), np.array([0]), np.array([9])), 1 / 3)
    assert S.index.size == 0
    V0 = subtraction_variance(SparseMatrix((1, 2), np.array([0]), np.array([3])),
                              SparseMatrix((1, 2), np.array([0]), np.array([9])), 1 / 3)
    assert V0.values.tolist() == [3 + 9 / 9]
    # Must-fail control: P + w R is another matrix.
    linear = np.zeros(16)
    linear[[0, 5, 9]] += [3, 1, 2]
    linear[[5, 9, 15]] += np.array([4, 6, 1]) * w
    assert not np.allclose(dense.ravel(), linear)


def test_sort_keeps_the_variance_exactly(qapp, tmp_path):
    s = _session(tmp_path)
    o = sort_and_write(s, OutputChoice(tmp_path, "m", False, False, None))
    P, R = _expected_p_r(s)
    w = s.weight
    np.testing.assert_allclose(to_dense(o.variance), P + w * w * R, rtol=0, atol=1e-12)
    np.testing.assert_allclose(to_dense(o.result), P - w * R, rtol=0, atol=1e-12)
    assert not np.allclose(to_dense(o.variance), np.maximum(P - w * R, 0))


# ----------------------------------------------------------------------
# E. The variance: files
# ----------------------------------------------------------------------

META = {"compression": 1, "source_run": None, "windows": None, "w": 0.5,
        "seed": 1, "gain_coefficients": None}


def test_json_round_trip_of_the_variance_both_layouts(tmp_path):
    S, V = _signed_with_variance(n=32)
    sparse = tmp_path / "s.json"
    save_json_matrix(sparse, S, META, layout="sparse", variance=V)
    m, meta, axes, var = load_json_matrix_full(sparse)
    np.testing.assert_array_equal(m, S)
    assert var.is_sparse is False or var.is_sparse is True
    np.testing.assert_array_equal(var.to_dense(), V)
    dense = tmp_path / "d.json"
    meta4 = dict(META, compression=4, compression_x=4, compression_y=2)
    Sd, Vd = _block_sum(S, 4, 2), _block_sum(V, 4, 2)
    save_json_matrix(dense, Sd, meta4, layout="dense", variance=Vd)
    m2, meta2, axes2, var2 = load_json_matrix_full(dense)
    np.testing.assert_allclose(m2, Sd, atol=0)
    np.testing.assert_array_equal(var2.to_dense(), Vd)
    assert axes2 == (axis_for_compression(4), axis_for_compression(2))
    # The 7.0.0 interface is unchanged.
    m3, meta3, axes3 = load_json_matrix_with_meta(dense)
    np.testing.assert_array_equal(m3, m2)


def test_a_negative_variance_is_refused(tmp_path):
    from histogram_io import ParseError
    import json
    p = tmp_path / "bad.json"
    S, V = _signed_with_variance(n=8)
    save_json_matrix(p, S, META, variance=V)
    doc = json.loads(p.read_text())
    doc["variance"]["v"][0] = -1.0
    p.write_text(json.dumps(doc))
    with pytest.raises(ParseError, match="negative"):
        load_json_matrix_full(p)


def _open_via_menu(monkeypatch, window, path):
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(path), "")))
    before = len(window._matrix_panels)
    wait_flow(window._open_matrix_dialog())
    return window._matrix_panels[before:]


def test_a_7_0_0_json_opens_as_before_with_no_variance(qapp, monkeypatch, tmp_path, popups):
    S, _V = _signed_with_variance(n=16)
    p = tmp_path / "old.json"
    save_json_matrix(p, compress_matrix(S, 2), dict(META, compression=2), layout="dense")
    assert '"variance"' not in p.read_text() and "compression_x" not in p.read_text()
    window = MainWindow()
    (panel,) = _open_via_menu(monkeypatch, window, p)
    assert panel.variance is None and panel.spectra[0].variance is None
    assert panel.channel_axes == {"x": axis_for_compression(2), "y": axis_for_compression(2)}
    assert not panel.variance_label.isVisibleTo(panel)
    panel.close(); window.close()


def test_a_spectratools_json_with_variance_opens_with_it(qapp, monkeypatch, tmp_path, popups):
    S, V = _signed_with_variance(n=16)
    p = tmp_path / "new.json"
    save_json_matrix(p, S, META, variance=V)
    window = MainWindow()
    (panel,) = _open_via_menu(monkeypatch, window, p)
    np.testing.assert_array_equal(panel.variance.to_dense(), V)
    np.testing.assert_allclose(panel.spectra[0].variance, V.sum(axis=0), atol=1e-12)
    assert panel.variance_label.isVisibleTo(panel)
    panel.close(); window.close()


def test_an_mtx_falls_back_to_counts(qapp, monkeypatch, tmp_path, popups):
    rng = np.random.default_rng(9)
    m = rng.integers(0, 40, size=(32, 32))
    p = tmp_path / "raw.mtx"
    save_mtx(str(p), m)
    window = MainWindow()
    (panel,) = _open_via_menu(monkeypatch, window, p)
    assert panel.variance is None
    cut = _cut_on(panel, "x", 10, 12)
    np.testing.assert_array_equal(cut.variance, m[:, 10:13].sum(axis=1))
    panel.close(); window.close()


# ----------------------------------------------------------------------
# E. The variance in the panel: projections, cuts, Symmetrize, Rebin
# ----------------------------------------------------------------------

@pytest.fixture
def signed_panel(qapp):
    S, V = _signed_with_variance()
    window = MainWindow()
    panel = window._open_matrix_panel("C:/runs/Run_A/Run_A_gg_sub.json", matrix=S,
                                      variance=V)
    yield window, panel, S, V
    for p in list(window._matrix_panels):
        p.close()
    window.close()


def test_projection_error_bars_come_from_the_variance(signed_panel):
    window, panel, S, V = signed_panel
    np.testing.assert_allclose(panel.spectra[0].variance, V.sum(axis=0), atol=1e-12)
    panel.axis_selector.setCurrentIndex(panel.axis_selector.findData("y"))
    np.testing.assert_allclose(panel.spectra[0].variance, V.sum(axis=1), atol=1e-12)


def test_cut_variance_without_and_with_background(signed_panel):
    window, panel, S, V = signed_panel
    cut = _cut_on(panel, "x", 29, 31)
    np.testing.assert_allclose(cut.data, S[:, 29:32].sum(axis=1), atol=1e-12)
    expected = V[:, 29:32].sum(axis=1)
    np.testing.assert_allclose(cut.variance, expected, rtol=0, atol=1e-12)
    # Must-fail control: the old counts-as-variance rule differs.
    assert not np.allclose(cut.variance, np.maximum(S[:, 29:32].sum(axis=1), 0))

    panel.cut_controller.clear()
    cut = _cut_on(panel, "x", 29, 31, bg=[(2, 7), (40, 45)])
    f = 3 / 12
    np.testing.assert_allclose(
        cut.data, S[:, 29:32].sum(axis=1) - f * (S[:, 2:8].sum(axis=1)
                                                 + S[:, 40:46].sum(axis=1)), atol=1e-9)
    expected = V[:, 29:32].sum(axis=1) + f ** 2 * (V[:, 2:8].sum(axis=1)
                                                   + V[:, 40:46].sum(axis=1))
    np.testing.assert_allclose(cut.variance, expected, rtol=0, atol=1e-9)
    # Gated on Y too (rows).
    panel.cut_controller.clear()
    cut = _cut_on(panel, "y", 20, 20)
    np.testing.assert_allclose(cut.variance, V[20], atol=1e-12)


def _true_symmetric_variance(V):
    """Var(S_ij) of S = M + Mᵀ: V_ij + V_ji off the diagonal, 4 V_ii on it."""
    n = V.shape[0]
    out = np.empty_like(V)
    for i in range(n):
        for j in range(n):
            out[i, j] = 4 * V[i, i] if i == j else V[i, j] + V[j, i]
    return out


def test_symmetrized_variance_including_the_diagonal(signed_panel):
    window, panel, S, V = signed_panel
    new = panel._symmetrize_with(0.0, 1.0)
    np.testing.assert_allclose(new.matrix, S + S.T, atol=1e-12)
    np.testing.assert_allclose(new.variance.to_dense(), V + V.T, atol=1e-12)
    T = _true_symmetric_variance(V)
    # Projection: every channel j holds the doubled diagonal cell once.
    np.testing.assert_allclose(new.spectra[0].variance, T.sum(axis=0), atol=1e-9)
    # A cut whose gate holds diagonal cells 29..31.
    cut = _cut_on(new, "x", 29, 31, bg=[(2, 7)])
    f = 3 / 6
    expected = T[:, 29:32].sum(axis=1) + f ** 2 * T[:, 2:8].sum(axis=1)
    np.testing.assert_allclose(cut.variance, expected, rtol=0, atol=1e-9)
    # Must-fail control: V + Vᵀ alone, without the diagonal correction.
    plain = (V + V.T)[:, 29:32].sum(axis=1) + f ** 2 * (V + V.T)[:, 2:8].sum(axis=1)
    assert not np.allclose(cut.variance[29:32], plain[29:32])
    # Only the identity fold carries a variance.
    from matrix_symmetrize import SymmetrizeError
    with pytest.raises(SymmetrizeError, match="variance"):
        panel._symmetrize_with(1.0, 1.01)


def test_rebin_sums_the_variance(signed_panel):
    window, panel, S, V = signed_panel
    new = panel._rebin_with(4, 2)
    np.testing.assert_allclose(new.matrix, _block_sum(S, 4, 2), atol=1e-9)
    np.testing.assert_allclose(new.variance.to_dense(), _block_sum(V, 4, 2), atol=1e-9)
    np.testing.assert_allclose(new.spectra[0].variance, _block_sum(V, 4, 2).sum(axis=0),
                               atol=1e-9)
    # A symmetrized one, rebinned with one factor, keeps a consistent
    # variance: the cut equals that of the folded rebinned original.
    sym = panel._symmetrize_with(0.0, 1.0)
    sym4 = sym._rebin_with(4, 4)
    Vr = _block_sum(V, 4, 4)
    T = _true_symmetric_variance(Vr)
    cut = _cut_on(sym4, "x", sym4.channel_axes["x"].to_channel(5),
                  sym4.channel_axes["x"].to_channel(5))
    np.testing.assert_allclose(cut.variance, T[:, 5], atol=1e-9)


def test_compute_cut_with_variance_without_cell_variance_is_unchanged():
    S, V = _signed_with_variance(n=16)
    a, va = compute_cut_with_variance(S, "x", (3, 5), [(8, 10)])
    b, vb = compute_cut_with_variance(S, "x", (3, 5), [(8, 10)], cell_variance=None)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(va, vb)


# ----------------------------------------------------------------------
# C + E through step 5's real dialog
# ----------------------------------------------------------------------

@pytest.fixture
def no_dialogs(monkeypatch):
    seen = []
    monkeypatch.setattr(lod.QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    return seen


def _pick(combo, value):
    combo.setCurrentIndex(combo.findData(value))


def test_step5_per_axis_rebin_writes_every_file_and_opens_it(qapp, tmp_path, no_dialogs):
    s = _session(tmp_path)
    window = MainWindow()
    s.open_matrix = lambda name, matrix, axes, variance=None: window._open_listmode_matrix(
        name, matrix, axes, s, variance=variance)
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    _pick(d.x_rebin_combo, 2)
    _pick(d.y_rebin_combo, 4)
    d.dense_check.setChecked(True)
    _pick(d.factor_combo, 4)
    _pick(d.dense_y_combo, 8)
    assert "32 × 16 bins" in d.rebin_label.text()
    planned = d.planned_label.text()
    for name in ("Run_A_gg_sub_x2y4.mtx", "Run_A_gg_sub_x2y4.json", "Run_A_gg_sub_x4y8.json"):
        assert name in planned
    assert wait_flow(d.sort_and_save()), no_dialogs
    P, R = _expected_p_r(s)
    w = s.weight
    S, V = P - w * R, P + w * w * R
    Sb, Vb = _block_sum(S, 2, 4), _block_sum(V, 2, 4)

    m, meta, axes, var = load_json_matrix_full(tmp_path / "Run_A_gg_sub_x2y4.json")
    np.testing.assert_allclose(m, Sb, atol=1e-9)
    np.testing.assert_allclose(var.to_dense(), Vb, atol=1e-9)
    assert (meta["compression_x"], meta["compression_y"]) == (2, 4)
    assert axes == (ChannelAxis(0.5, 2.0), ChannelAxis(1.5, 4.0))
    # The .mtx: the binned S, stochastically rounded with seed + 2.
    binned = rebin_sparse(o_shape := (NCHAN, NCHAN), d.outcome.result.index,
                          d.outcome.result.values, 2, 4)
    expected_int = to_dense(stochastic_round(
        SparseMatrix(binned[0], binned[1], binned[2]), seed=DEFAULT_SEED + 2))
    mtx = load_mtx(str(tmp_path / "Run_A_gg_sub_x2y4.mtx"))
    assert mtx.shape == (16, 32) and o_shape == (64, 64)
    np.testing.assert_array_equal(mtx, expected_int)
    # The dense JSON at its own factors from the full-resolution S.
    md, metad, axesd, vard = load_json_matrix_full(tmp_path / "Run_A_gg_sub_x4y8.json")
    np.testing.assert_allclose(md, _block_sum(S, 4, 8), atol=1e-9)
    np.testing.assert_allclose(vard.to_dense(), _block_sum(V, 4, 8), atol=1e-9)
    assert axesd == (axis_for_compression(4), axis_for_compression(8))
    assert "Variance of the net" in d.summary_label.text()

    # Open result: at the chosen binning, with its variance.
    assert d.open_result() == "full"
    panel = window._matrix_panels[-1]
    np.testing.assert_allclose(panel.matrix, Sb, atol=1e-9)
    np.testing.assert_allclose(panel.variance.to_dense(), Vb, atol=1e-9)
    assert panel.channel_axes == {"x": ChannelAxis(0.5, 2.0), "y": ChannelAxis(1.5, 4.0)}
    assert Path(panel.path).name == "Run_A_gg_sub_x2y4.json"
    panel.close(); window.close()


def test_step5_options_survive_and_collisions_are_refused(qapp, tmp_path, no_dialogs):
    s = _session(tmp_path)
    d = ListModeOutputDialog(s)
    d.folder_edit.setText(str(tmp_path))
    _pick(d.x_rebin_combo, 4)
    _pick(d.y_rebin_combo, 4)
    d.dense_check.setChecked(True)
    _pick(d.factor_combo, 4)
    assert not wait_flow(d.sort_and_save())
    assert "would both be called" in no_dialogs[-1]
    assert [p for p in tmp_path.iterdir() if p.is_file()] == []
    _pick(d.y_rebin_combo, 8)
    again = ListModeOutputDialog(s)
    assert again.rebin() == (4, 8)
    assert again.dense_choice() == 4


def test_step5_default_is_unchanged(qapp, tmp_path):
    s = _session(tmp_path)
    d = ListModeOutputDialog(s)
    assert d.rebin() == (1, 1)
    assert d.choice().files()[0][1].name == "Run_A_gg_sub.mtx"
    assert d.choice().files()[1][1].name == "Run_A_gg_sub.json"


# ----------------------------------------------------------------------
# Real data: the Na-22 run (skips when the untracked run is absent)
# ----------------------------------------------------------------------

REAL = (Path(__file__).resolve().parent.parent / "Na22_261126_ANI_STEF_180"
        / "UNFILTERED" / "SData_Na22_261126_ANI_STEF.root")


@pytest.mark.skipif(not REAL.is_file(),
                    reason="Na22_261126_ANI_STEF_180/ (untracked run) absent")
def test_real_na22_totals_and_the_511_gate_error(qapp, tmp_path):
    import listmode_io
    import listmode_operation

    lm = listmode_io.open_listmode(str(REAL))
    s = ListModeSession(path=str(REAL), listmode=lm, max_dt_ps=MAX, nchan=16384)
    s.exclude_flags = listmode_io.default_excluded_flags(lm.flag_counts)
    s.singles, s.pairs = listmode_operation.sort_singles_and_pairs(s)
    s.gain_skipped = True
    s.prompt_window, s.random_windows = PROMPT, list(RANDOMS)
    s.weight, s.n_prompt_bins, s.n_random_bins = window_weight(PROMPT, RANDOMS, G, MAX)
    o = sort_and_write(s, OutputChoice(tmp_path, "m", False, False, None))
    P, R, w = o.prompt.matrix, o.random.matrix, o.w
    assert int(P.total()) == 43_387 and int(R.total()) == 449
    assert w == 3 / 302
    assert float(o.result.total()) == pytest.approx(43_382.54, abs=0.005)
    assert float(o.variance.total()) == pytest.approx(43_387 + w * w * 449, abs=1e-6)

    # The 511 keV line on CH0 (Y): gate the Y projection over its peak, on
    # the x16 matrix CoMPASS itself uses, and compare the gated spectrum's
    # error with and without the per-cell variance.
    f = 16
    S16 = compress_matrix((o.result.shape, o.result.index, o.result.values), f)
    V16 = compress_matrix((o.variance.shape, o.variance.index, o.variance.values), f)
    py = S16.sum(axis=1)
    peak = int(np.argmax(py[64:])) + 64           # above the low-energy noise
    gate = (peak - 4, peak + 4)
    net_new, var_new = compute_cut_with_variance(S16, "y", gate, [],
                                                 cell_variance=V16)
    net_old, var_old = compute_cut_with_variance(S16, "y", gate, [])
    np.testing.assert_allclose(net_new, net_old)
    # Independent: sum P + w² R over the gate rows, straight from P and R.
    rows = (P.rows // f >= gate[0]) & (P.rows // f <= gate[1])
    rrows = (R.rows // f >= gate[0]) & (R.rows // f <= gate[1])
    independent = float(P.values[rows].sum()) + w * w * float(R.values[rrows].sum())
    assert var_new.sum() == pytest.approx(independent, rel=1e-12)
    assert np.all(var_new >= var_old - 1e-9)
    print(f"\nNa-22 511 gate on Y bins {gate} (x16, ADC {gate[0] * 16}-{gate[1] * 16 + 15}): "
          f"net {net_new.sum():.2f}, sigma from P + w^2 R {var_new.sum() ** 0.5:.4f} "
          f"(variance {var_new.sum():.4f}), sigma from counts {var_old.sum() ** 0.5:.4f} "
          f"(variance {var_old.sum():.4f})")


# ----------------------------------------------------------------------
# 7.0.1 real-app check: the Symmetrize note on a signed matrix with a
# variance says the variance is folded too
# ----------------------------------------------------------------------

def _symmetrize_note(monkeypatch, panel):
    """Click Symmetrize... on `panel`; the REAL dialog is built, its note
    read, and it is accepted as it stands (no modal loop). Returns
    (note text or None, the new panel)."""
    seen = {}

    def exec_(self):
        seen["note"] = self.signed_note.text() if self.signed_note else None
        seen["match"] = self.match_radio.isEnabled()
        return 1
    monkeypatch.setattr("symmetrize_dialog.SymmetrizeDialog.exec", exec_)
    window = panel.main_window
    before = len(window._matrix_panels)
    panel.symmetrize_button.click()
    settle()
    assert len(window._matrix_panels) == before + 1, "nothing was folded"
    assert seen["match"] is False
    return seen["note"], window._matrix_panels[-1]


def test_symmetrize_note_on_a_subtracted_matrix_with_variance(
        signed_panel, monkeypatch, popups):
    # 7.0.1 audit: the panel's own signed note, which does not say every
    # Sort List-Mode result was gain-matched (one sorted with the gain
    # match skipped is refused instead; test_v701_audit_fixes).
    from matrix_panel import SIGNED_IDENTITY_NOTE as SIGNED_NEEDS_IDENTITY
    from matrix_panel import VARIANCE_FOLDED_TOO

    window, panel, S, V = signed_panel
    assert (S < 0).any() and not np.allclose(S, np.rint(S))    # signed, fractional
    note, new = _symmetrize_note(monkeypatch, panel)
    # The signed reason, and then the variance: folded as V + Vᵀ, 4 V_ii
    # on the diagonal in cuts and projections.
    assert note == f"{SIGNED_NEEDS_IDENTITY} {VARIANCE_FOLDED_TOO}", note
    assert "variance" in note and "V + Vᵀ" in note and "4 V_ii" in note
    # ... which is what the fold did.
    np.testing.assert_allclose(new.variance.to_dense(), V + V.T, atol=1e-12)
    T = _true_symmetric_variance(V)
    np.testing.assert_allclose(new.spectra[0].variance, T.sum(axis=0), atol=1e-9)

    # Control: the same matrix without a variance keeps the plain note.
    plain = window._open_matrix_panel("C:/runs/Run_A/plain.json", matrix=S)
    note, folded = _symmetrize_note(monkeypatch, plain)
    assert note == SIGNED_NEEDS_IDENTITY
    assert folded.variance is None
