"""Checks of model.py against pyPALC's own functions.

Levels: FastSpl against the loop over green_functions. Derivatives: analytic
against central differences. Homogeneity: FitCase.evaluate against the result
of pipeline.run for the PALC start.

Run from the repository root:
    python experiments/target_slope_optimization/check_model.py
"""
import dataclasses
import time

import numpy as np

from model import (FREQUENCIES, REPO, FastSpl, FitCase, load_setup, pipeline,
                   quiet, reference_spl_over_distance, x_of)


def main():
    for name in ('tests/cases/target_slope.yaml',
                 'pypalc/examples/Venue_with_gap.yaml',
                 'pypalc/examples/Amphitheater.yaml'):
        setup = load_setup(REPO / name)
        venue = pipeline.build_venue(setup.venue, setup.array)
        sfc = pipeline._sound_field_config(setup)
        n = setup.array.cabinet_count
        tilt = np.linspace(-8, 30, n) + \
            np.random.default_rng(0).uniform(-1, 1, n)
        model = FastSpl(setup, venue, sfc)
        t = time.perf_counter()
        d0, l0 = reference_spl_over_distance(tilt, setup, venue, sfc)
        t_loop = time.perf_counter() - t
        t = time.perf_counter()
        d, levels, dlevels, dd = model.with_jacobian(tilt)
        t_jac = time.perf_counter() - t
        eps = 1e-5
        num_l, num_d = np.zeros_like(dlevels), np.zeros_like(dd)
        for m in range(n):
            step = eps * (np.arange(n) == m)
            d_up, l_up = model(tilt + step)
            d_down, l_down = model(tilt - step)
            num_l[:, m] = (l_up - l_down) / (2 * eps)
            num_d[:, m] = (d_up - d_down) / (2 * eps)
        # the normalization to the maximum shifts all levels equally
        error = (dlevels - dlevels.mean(0)) - (num_l - num_l.mean(0))
        print(f'{name}: {n} cabinets, {len(d)} points; level deviation '
              f'{np.abs(levels - l0).max():.1e} dB, distance deviation '
              f'{np.abs(d - d0).max():.1e} m; derivative deviation '
              f'{np.abs(error).max():.1e} dB/deg and '
              f'{np.abs(dd - num_d).max():.1e} m/deg; loop '
              f'{t_loop * 1e3:.0f} ms, levels with derivatives '
              f'{t_jac * 1e3:.0f} ms', flush=True)
        case = FitCase(name, 0.0)
        plain = dataclasses.replace(setup, algorithm=dataclasses.replace(
            setup.algorithm, weighting='without'))
        start = quiet(pipeline.run, plain, venue).optimized
        _, _, h, *_ = case.evaluate(x_of(start.tilt_angles_deg))
        band = np.isin(FREQUENCIES, case.model.frequencies)
        h0 = np.asarray(start.evaluation.homogeneity_db)[band]
        print(f'    homogeneity deviation {np.abs(h - h0).max():.1e} dB',
              flush=True)


if __name__ == '__main__':
    main()
