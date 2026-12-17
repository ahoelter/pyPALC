"""Sound field model of the target slope optimization test.

reference_spl_over_distance uses pyPALC's own functions in a loop. FastSpl
computes the same for all frequencies, points and cabinets at once, with the
piston directivity 2 J1(q)/q from a table, and the analytic derivatives with
respect to the tilt angles. check_model.py compares them. FitCase adds the
target line, the angle limits and both objectives.
"""
import contextlib
import dataclasses
import io
from pathlib import Path

import numpy as np
import scipy.special as sp
from scipy.optimize import least_squares

from pypalc.core import pipeline
from pypalc.core.geometry import source_positions
from pypalc.core.settings import (TargetPoint, TargetSlopeSettings,
                                  load_setup)
from pypalc.core.sound_field import (air_absorption_coefficient,
                                     frequency_vector, green_functions)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P0 = 2e-5
FREQUENCIES = frequency_vector(120, 1/12, (20, 20000))
ALPHA_AIR, C = air_absorption_coefficient(FREQUENCIES, T=293.15, p=101.325e3,
                                          h=50)
SPLAY_DEG = (0.0, 10.0)    # angle between neighbouring cabinets
TOP_DEG = 10.0             # top tilt: PALC start +- this

# label, setup file, level drop of the target over the audience in dB
# (None: the target of the setup file)
CASES = [
    ('target_slope (test case)', 'tests/cases/target_slope.yaml', None),
    ('gap_soft_margin_target_slope (test case)',
     'tests/cases/gap_soft_margin_target_slope.yaml', None),
    ('Amphitheater, flat target', 'pypalc/examples/Amphitheater.yaml', 0.0),
    ('Amphitheater, -6 dB over the range',
     'pypalc/examples/Amphitheater.yaml', 6.0),
    ('Venue with gap, flat target', 'pypalc/examples/Venue_with_gap.yaml',
     0.0),
]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def tilt_of(x):
    return np.cumsum(x)


def x_of(tilt_deg):
    tilt = np.asarray(tilt_deg, float)
    return np.concatenate(([tilt[0]], np.diff(tilt)))


def rms(r):
    return float(np.sqrt(np.mean(r ** 2)))


def reference_spl_over_distance(tilt_angles_deg, setup, venue, sfc):
    """Distances and levels (normalized to max) as compute_spl_over_distance,
    with the array center of these angles."""
    # predict_sound_field, but only at the frequencies of the range
    tilt = np.asarray(tilt_angles_deg, float) / 180 * np.pi
    lo, hi = setup.algorithm.frequency_range_hz
    i0 = np.argmin(abs(FREQUENCIES - lo))
    i1 = np.argmin(abs(FREQUENCIES - hi))
    *_, ccx, ccy, cx, cy = source_positions(tilt, sfc)
    lines = venue.drawn_lines
    p = np.zeros(len(lines.points_x))
    for n in range(i0, i1 + 1):
        g = green_functions(lines.points_x, lines.points_y, np.array([0]),
                            ccx, ccy, 0.82, sfc.directivity,
                            sfc.cabinet_height, tilt, C, 2 * np.pi *
                            FREQUENCIES[n], 1,
                            np.array(sfc.measured_directivity_data[:, n]),
                            np.array(sfc.measured_angles_deg[:, 1]),
                            ALPHA_AIR[n], FREQUENCIES, n)
        p += np.abs(g @ np.ones(sfc.cabinet_count))
    levels = 20 * np.log10(p / P0)
    x, y = venue.drawn_lines.points_x, venue.drawn_lines.points_y
    d = np.hypot(cx - np.asarray(x), cy - np.asarray(y))
    return d, levels - levels.max()


def flat_target(setup, level_drop_db=0.0):
    """Target over the whole audience: from the first to the last point of
    the initial target proposal, falling by level_drop_db."""
    venue = pipeline.build_venue(setup.venue, setup.array)
    proposal = quiet(pipeline.initial_target_slope, setup, venue, 0)
    d0, d1 = proposal.points[0].distance, proposal.points[-1].distance
    return TargetSlopeSettings(
        points=(TargetPoint(d0, 0.0), TargetPoint(d1, -level_drop_db)),
        reference_distance=d0)


class FastSpl:
    """SPL over distance of one venue and setup, for many tilt angles."""

    def __init__(self, setup, venue, sfc, table_step=1e-3):
        if sfc.directivity != 'Circular Piston':
            raise NotImplementedError(
                f'directivity {sfc.directivity!r}: only the circular piston '
                'is implemented in this test')
        lo, hi = setup.algorithm.frequency_range_hz
        i0 = np.argmin(abs(FREQUENCIES - lo))
        i1 = np.argmin(abs(FREQUENCIES - hi))
        self.frequencies = FREQUENCIES[i0:i1 + 1]
        self.k = (2 * np.pi * self.frequencies / C)[:, None, None]
        self.air = ALPHA_AIR[i0:i1 + 1][:, None, None]
        self.sfc = sfc
        self.x = np.asarray(venue.drawn_lines.points_x, float)[:, None]
        self.y = np.asarray(venue.drawn_lines.points_y, float)[:, None]
        self.radius = 0.82 * sfc.cabinet_height / 2
        # H(q) = 2 J1(q)/q (even in q) and dH/dq = -2 J2(q)/q (odd in q)
        q_max = float(self.k.max()) * self.radius * 1.0001
        self.grid = np.arange(0.0, q_max + table_step, table_step)
        q = self.grid[1:]
        self.table = np.concatenate(([1.0], 2 * sp.jv(1, q) / q))
        self.dtable = np.concatenate(([0.0], -2 * sp.jv(2, q) / q))

    def piston(self, q):
        return np.interp(np.abs(q), self.grid, self.table)

    def dpiston(self, q):
        return np.sign(q) * np.interp(np.abs(q), self.grid, self.dtable)

    def pressure(self, tilt_deg):
        """Distances of the venue points and |p| (frequencies x points)."""
        tilt = np.asarray(tilt_deg, float) / 180 * np.pi
        *_, cx_l, cy_l, cx, cy = source_positions(tilt, self.sfc)
        dx = self.x - cx_l[None, :]
        dy = self.y - cy_l[None, :]
        r = np.sqrt(dx ** 2 + dy ** 2)                      # points x cab.
        beta = np.arcsin(dy / r) + tilt[None, :]
        g = np.exp(-1j * self.k * r) / r                    # f x p x cab.
        g *= 10 ** (-(self.air * r) / 20)
        g *= self.piston(self.k * self.radius * np.sin(beta))
        d = np.hypot(cx - self.x[:, 0], cy - self.y[:, 0])
        return d, np.abs(g.sum(axis=2))

    def __call__(self, tilt_deg):
        d, p = self.pressure(tilt_deg)
        levels = 20 * np.log10(p.sum(axis=0) / P0)
        return d, levels - levels.max()

    def with_jacobian(self, tilt_deg):
        """Distances, levels and their derivatives per degree of tilt
        (points x cabinets)."""
        tilt = np.asarray(tilt_deg, float) / 180 * np.pi
        *_, cx_l, cy_l, cx, cy = source_positions(tilt, self.sfc)
        h = self.sfc.cabinet_height
        s = h + self.sfc.cabinet_gap
        dx = self.x - cx_l[None, :]
        dy = self.y - cy_l[None, :]
        r = np.sqrt(dx ** 2 + dy ** 2)
        beta = np.arcsin(dy / r) + tilt[None, :]
        kR = self.k * self.radius
        q = kR * np.sin(beta)
        e = np.exp(-1j * self.k * r) * 10 ** (-(self.air * r) / 20) / r
        hq = self.piston(q)
        g = e * hq
        p = g.sum(axis=2)                                   # f x p
        dg_dr = e * hq * (-1j * self.k - self.air * np.log(10) / 20 - 1 / r)
        dg_db = e * self.dpiston(q) * kR * np.cos(beta)
        a = dg_dr * (-dx / r) + dg_db * (np.sign(dx) * dy / r ** 2)
        b = dg_dr * (-dy / r) + dg_db * (-np.abs(dx) / r ** 2)
        # sum over the cabinets below m (l > m)
        a_below = np.cumsum(a[..., ::-1], axis=2)[..., ::-1] - a
        b_below = np.cumsum(b[..., ::-1], axis=2)[..., ::-1] - b
        c, sn = np.cos(tilt), np.sin(tilt)
        dp = (a_below * (-s * c) + b_below * (s * sn)
              + a * (-h / 2 * c) + b * (h / 2 * sn) + dg_db)  # f x p x m
        absp = np.abs(p)
        S = absp.sum(axis=0)
        dS = (np.real(np.conj(p)[..., None] * dp) / absp[..., None]).sum(0)
        levels = 20 * np.log10(S / P0)
        dlevels = 20 / np.log(10) * dS / S[:, None]
        # array center
        dacx = -s * c / 2
        dacy = s * sn / 2
        dacx[-1] = -h * c[-1] / 2
        dacy[-1] = h * sn[-1] / 2
        ex, ey = cx - self.x[:, 0], cy - self.y[:, 0]
        d = np.hypot(ex, ey)
        dd = (ex[:, None] * dacx[None, :] + ey[:, None] * dacy[None, :]) \
            / d[:, None]
        deg = np.pi / 180
        return d, levels - levels.max(), dlevels * deg, dd * deg




class FitCase:
    """One setup with its target line; angles as x = [top tilt, angles
    between the cabinets] in degree."""

    def __init__(self, setup_file, level_drop_db=None):
        self.setup = load_setup(REPO / setup_file)
        self.venue = pipeline.build_venue(self.setup.venue, self.setup.array)
        sfc = pipeline._sound_field_config(self.setup)
        target = self.setup.target_slope if level_drop_db is None else \
            flat_target(self.setup, level_drop_db)
        self.target_d = np.array([p.distance for p in target.points])
        self.target_db = np.array([p.level_db for p in target.points])
        self.model = FastSpl(self.setup, self.venue, sfc)
        # start: PALC without weighting
        plain = dataclasses.replace(self.setup, algorithm=dataclasses.replace(
            self.setup.algorithm, weighting='without'))
        start = quiet(pipeline.run, plain, self.venue)
        tilt = np.asarray(start.optimized.tilt_angles_deg, float)
        # venue points within the target's distance range, fixed for the fit
        d, _ = self.model(tilt)
        self.region = (d >= self.target_d[0]) & (d <= self.target_d[-1])
        splays = np.ones(len(tilt) - 1)
        self.lower = np.concatenate(([tilt[0] - TOP_DEG],
                                     SPLAY_DEG[0] * splays))
        self.upper = np.concatenate(([tilt[0] + TOP_DEG],
                                     SPLAY_DEG[1] * splays))
        self.start_tilt = tilt
        self.x_start = np.clip(x_of(tilt), self.lower, self.upper)

    def old_target_slope(self):
        """x of pyPALC's weight-based target slope; None if the setup file
        does not use it."""
        if self.setup.algorithm.weighting != 'target_slope':
            return None
        result = quiet(pipeline.run, self.setup, self.venue)
        return x_of(result.optimized.tilt_angles_deg)

    def deviation(self, d, levels):
        """Deviation from the target line after the best level shift."""
        e = levels[self.region] - np.interp(d[self.region], self.target_d,
                                            self.target_db)
        return e - e.mean()

    def level_offset(self, d, levels):
        return float(np.mean(levels[self.region] - np.interp(
            d[self.region], self.target_d, self.target_db)))

    def residuals(self, x):
        return self.deviation(*self.model(tilt_of(x)))

    def jacobian(self, x):
        d, _, dlevels, dd = self.model.with_jacobian(tilt_of(x))
        slopes = np.diff(self.target_db) / np.diff(self.target_d)
        segment = np.clip(np.searchsorted(self.target_d, d[self.region]) - 1,
                          0, len(slopes) - 1)
        de = dlevels[self.region] - slopes[segment][:, None] * dd[self.region]
        de -= de.mean(axis=0)
        # tilt = cumsum(x): x_j moves all cabinets from j downwards
        return np.cumsum(de[:, ::-1], axis=1)[:, ::-1]

    def fit(self):
        """Fast mode: least squares fit of the angles to the target."""
        return least_squares(self.residuals, self.x_start, jac=self.jacobian,
                             bounds=(self.lower, self.upper), method='trf',
                             ftol=1e-3, max_nfev=40)

    def evaluate(self, x):
        """rms deviation from the target, mean homogeneity, homogeneity per
        frequency (10-90 % spread over all venue points), distances, levels."""
        d, p = self.model.pressure(tilt_of(x))
        levels = 20 * np.log10(p.sum(axis=0) / P0)
        spl = 20 * np.log10(p / P0)
        low, high = np.quantile(spl, [0.1, 0.9], axis=1, method='hazen')
        h = high - low
        return (rms(self.deviation(d, levels)), float(h.mean()), h, d,
                levels - levels.max())
