"""Multi-objective mode: target match against homogeneity with NSGA-II.

Needs pymoo (pip install pymoo==0.6.2). Writes reports/multi_objective.html.
Run from the repository root:
    python experiments/target_slope_optimization/multi_objective.py
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
from bokeh.io import save
from bokeh.layouts import column, row
from bokeh.models import Div
from bokeh.plotting import figure
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from model import CASES, HERE, FitCase
from report import COLORS, case_figures, describe, place_legend

SEED = 1
_worker = {}


def _init_worker(setup_file, drop):
    _worker['case'] = FitCase(setup_file, drop)


def _objectives(x):
    return _worker['case'].evaluate(x)[:2]


class AngleProblem(Problem):
    def __init__(self, case, pool):
        super().__init__(n_var=len(case.lower), n_obj=2, xl=case.lower,
                         xu=case.upper)
        self.pool = pool

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = np.array(self.pool.map(_objectives, list(x)))


def start_population(case, x_fit, size):
    """PALC start, fast fit, random variations around both, random sets."""
    rng = np.random.default_rng(SEED)
    n = len(x_fit)
    sets = [case.x_start, x_fit]
    for base in (case.x_start, x_fit):
        sets += [np.clip(base + rng.normal(0, 1.0, n), case.lower, case.upper)
                 for _ in range(size // 4)]
    while len(sets) < size:
        sets.append(rng.uniform(case.lower, case.upper))
    return np.array(sets[:size])


def run_case(label, setup_file, drop, args):
    case = FitCase(setup_file, drop)
    x_fit = case.fit().x
    with Pool(args.processes, _init_worker, (setup_file, drop)) as pool:
        t = time.perf_counter()
        result = minimize(
            AngleProblem(case, pool),
            NSGA2(pop_size=args.population,
                  sampling=start_population(case, x_fit, args.population)),
            ('n_gen', args.generations), seed=SEED)
        seconds = time.perf_counter() - t
    order = np.argsort(result.F[:, 0])
    f, x = result.F[order], result.X[order]
    # knee: closest to the best value of both objectives (each scaled 0..1)
    scaled = (f - f.min(0)) / np.maximum(np.ptp(f, 0), 1e-12)
    knee = int(np.argmin(np.hypot(*scaled.T)))
    arrays = {'PALC start': case.x_start}
    old = case.old_target_slope()
    if old is not None:
        arrays['old target slope'] = old
    arrays |= {'fast fit': x_fit, 'best target': x[0], 'knee': x[knee],
               'best homogeneity': x[-1]}
    print(f'{label}: {len(x_fit)} cabinets, {seconds:.1f} s, {len(f)} points '
          'on the curve; ' + ', '.join(
              '{}: rms {:.2f} H {:.2f}'.format(k, *case.evaluate(v)[:2])
              for k, v in arrays.items()), flush=True)
    curve = figure(title='Compromise curve', width=440, height=430,
                   x_axis_label='rms deviation from the target in dB',
                   y_axis_label='mean homogeneity in dB')
    curve.scatter(f[:, 0], f[:, 1], size=6, color='black',
                  legend_label='curve')
    for k, v in arrays.items():
        rms, h, *_ = case.evaluate(v)
        curve.scatter([rms], [h], size=12, fill_alpha=0.3, line_width=2,
                      color=COLORS[k], legend_label=k)
    place_legend(curve)
    text = Div(text=f'<h3>{label}</h3>{args.population} arrays x '
                    f'{args.generations} generations in {seconds:.1f} s '
                    f'({args.processes} processes)<br>' + '<br>'.join(
                        describe(case, k, v) for k, v in arrays.items()),
               width=1300)
    sod, hom, ang = case_figures(case, arrays)
    return [text, row(curve, sod), row(hom, ang)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population', type=int, default=60)
    parser.add_argument('--generations', type=int, default=80)
    parser.add_argument('--processes', type=int,
                        default=max(1, (os.cpu_count() or 1) - 4))
    args = parser.parse_args()
    blocks = [Div(text='<h2>Multi-objective mode: target match against '
                       'homogeneity (NSGA-II)</h2><p>rms: deviation from the '
                       'target line after the best level shift. H: mean '
                       'homogeneity over the frequency range of the SPL over '
                       'distance. Lower is better for both.</p>', width=1300)]
    for label, setup_file, drop in CASES:
        blocks += run_case(label, setup_file, drop, args)
    (HERE / 'reports').mkdir(exist_ok=True)
    save(column(*blocks), filename=HERE / 'reports' / 'multi_objective.html',
         title='Target slope: multi-objective mode', resources='cdn')


if __name__ == '__main__':
    main()
