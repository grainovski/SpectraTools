"""Derive sources/152Eu_LaBr.sou from sources/eu152.sou for LaBr3 detectors.

eu152.sou lists every Eu-152 gamma line an HPGe detector can see, 41 of
them. A LaBr3(Ce) detector, with 8-26 keV FWHM, sees a different
spectrum, and matching it against the HPGe list fails (2026-12-09, run
Ani_Stefan_Eu152_031226) for two reasons this file removes:

1. The Sm K X-rays (Eu-152 electron capture) make the STRONGEST peak of
   a LaBr3 spectrum, at about 40 keV, and eu152.sou has no line for it.
   Unexplained, it counts against the right calibration.
2. Most of the 41 lines are too weak to show at LaBr3 resolution, and a
   few sit closer together than one FWHM, so the detector sees one peak
   where the file has two. Weak lines that cannot be seen still match
   peaks by chance within a LaBr3 tolerance window, which is how wrong
   calibrations come to explain as many peaks as the right one.

Rules, applied in this order:

* X-rays: every K X-ray of the 13.517 y decay (Sm K from EC, Gd K from
  beta-minus) is added. Values: ENSDF, M. J. Martin, Nucl. Data Sheets
  114, 1497 (2013), via NNDC NuDat, read 2026-12-09.
* Merge: lines are grouped when each is closer than MERGE_FWHM times the
  LaBr3 FWHM at that energy to the next. A group becomes one line at its
  intensity-weighted energy with the summed intensity -- the peak the
  detector actually shows. The FWHM model is fitted to the widths
  measured on the Ani_Stefan_Eu152_031226 run (both channels).
* Keep: a line (after merging) is kept when its intensity is at least
  MIN_RELATIVE_INTENSITY of the 121.78 keV line's.

Errors: a merged line's energy error propagates the members' energy
errors and the intensity errors that move the weighted centroid; its
intensity error adds the members' in quadrature. Intensities stay on
eu152.sou's scale (121.78 keV = 10000).

Run from the repository root:  python scripts/make_labr_eu152_sou.py
It rewrites sources/152Eu_LaBr.sou and prints what it merged and dropped.
"""

import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from sou_io import load_sou  # noqa: E402

SOURCE = os.path.join(REPO, "sources", "eu152.sou")
TARGET = os.path.join(REPO, "sources", "152Eu_LaBr.sou")

#: Percent per decay of the 121.78 keV line (ENSDF, same evaluation),
#: which eu152.sou sets to 10000. Converts the X-ray percentages.
I_121_PERCENT = 28.53
I_121_PERCENT_ERR = 0.16

#: (energy keV, energy err, intensity %, intensity err %).
K_XRAYS = [
    # Sm K, EC branch
    (39.522, 0.001, 21.0, 0.5),    # Ka2
    (40.118, 0.001, 37.7, 0.8),    # Ka1
    (45.293, 0.001, 3.75, 0.08),   # Kb3
    (45.414, 0.001, 7.26, 0.16),   # Kb1
    (46.578, 0.001, 2.40, 0.05),   # Kb2
    # Gd K, beta-minus branch
    (42.309, 0.001, 0.248, 0.007),
    (42.996, 0.001, 0.443, 0.012),
    (48.551, 0.001, 0.0448, 0.0012),
    (48.695, 0.001, 0.0867, 0.0022),
    (49.959, 0.001, 0.0290, 0.0007),
]

#: FWHM (keV) measured on Ani_Stefan_Eu152_031226 with the gain match's
#: peak fits, converted with 0.229 keV/channel. CH0 and CH1 together.
MEASURED_FWHM = [
    (121.8, 8.2), (121.8, 8.3), (244.7, 10.0), (244.7, 10.0),
    (344.3, 12.2), (344.3, 12.0), (444.0, 11.4), (444.0, 12.1),
    (778.9, 19.0), (778.9, 17.9), (964.1, 20.6), (964.1, 19.8),
    (1408.0, 25.8), (1408.0, 24.1),
]

#: Lines closer than this many FWHM are one peak to the detector. Two
#: equal Gaussians 1.2 FWHM apart (the 1085.8 / 1112.1 keV pair) show a
#: dip of a few percent, which the peak search's smoothing removes; on
#: the measured run that pair is one lump over channels 4640-4880.
MERGE_FWHM = 1.5

#: Lines weaker than this fraction of the 121.78 keV line are dropped.
#: The weakest line found on the measured run is 411.1 keV (7.8 %).
MIN_RELATIVE_INTENSITY = 0.05


def fwhm_model():
    """FWHM(E) = sqrt(a + b E + c E^2), least squares on FWHM^2."""
    e = np.array([p[0] for p in MEASURED_FWHM])
    w = np.array([p[1] for p in MEASURED_FWHM])
    design = np.vstack([np.ones_like(e), e, e * e]).T
    coef, *_ = np.linalg.lstsq(design, w * w, rcond=None)
    return lambda energy: math.sqrt(max(coef @ [1.0, energy, energy * energy], 1e-6))


def merged(group):
    """One line for a group of (E, dE, I, dI): weighted energy, summed
    intensity, propagated errors."""
    e = np.array([g[0] for g in group])
    de = np.array([g[1] for g in group])
    i = np.array([g[2] for g in group])
    di = np.array([g[3] for g in group])
    total = i.sum()
    energy = float((i * e).sum() / total)
    # d(energy)/dE_k = I_k / total ; d(energy)/dI_k = (E_k - energy) / total
    energy_err = math.sqrt(float(((i / total * de) ** 2).sum()
                                 + (((e - energy) / total * di) ** 2).sum()))
    return energy, energy_err, float(total), math.sqrt(float((di ** 2).sum()))


def main(target=TARGET, verbose=True):
    width = fwhm_model()
    scale = 10000.0 / I_121_PERCENT
    lines = [(l.energy, l.energy_err, l.intensity, l.intensity_err)
             for l in load_sou(SOURCE)]
    lines += [(e, de, p * scale, p * scale * math.hypot(dp / p, I_121_PERCENT_ERR / I_121_PERCENT))
              for e, de, p, dp in K_XRAYS]
    lines.sort()

    # The whole group, first member to last, must fit inside MERGE_FWHM
    # widths -- not just each neighbouring pair. Chaining pairs merged
    # four weak lines spread over 656-689 keV, 33 keV, into one "line"
    # no detector shows as one peak.
    groups = [[lines[0]]]
    for line in lines[1:]:
        first = groups[-1][0]
        if line[0] - first[0] < MERGE_FWHM * width(0.5 * (line[0] + first[0])):
            groups[-1].append(line)
        else:
            groups.append([line])

    kept, dropped = [], []
    for group in groups:
        line = merged(group)
        (kept if line[2] >= MIN_RELATIVE_INTENSITY * 10000.0 else dropped).append((line, group))

    if verbose:
        for energy in (122.0, 344.0, 779.0, 1100.0, 1408.0):
            print(f"FWHM model at {energy:6.0f} keV: {width(energy):5.1f} keV")
        print("\nKEPT")
        for line, group in kept:
            members = ", ".join(f"{g[0]:.2f}" for g in group)
            print(f"  {line[0]:9.3f} keV  I {line[2]:8.1f}   from {members}")
        print("\nDROPPED")
        for line, group in dropped:
            members = ", ".join(f"{g[0]:.2f}" for g in group)
            print(f"  {line[0]:9.3f} keV  I {line[2]:8.1f}   from {members}")

    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        for (energy, energy_err, intensity, intensity_err), _group in kept:
            handle.write(f"{energy:15.4f}{energy_err:12.4f}{intensity:14.1f}{intensity_err:10.1f}\n")
    if verbose:
        print(f"\nwrote {target}: {len(kept)} lines")


if __name__ == "__main__":
    main()
