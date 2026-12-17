"""Fast mode: least squares fit of the tilt angles to the target line.

Writes reports/fast_mode.html. Run from the repository root:
    python experiments/target_slope_optimization/fast_mode.py
"""
import time

from bokeh.io import save
from bokeh.layouts import column, row
from bokeh.models import Div

from model import CASES, HERE, FitCase
from report import case_figures, describe


def main():
    blocks = [Div(text='<h2>Fast mode: angle fit to the target line</h2>'
                       '<p>rms: deviation from the target line after the best '
                       'level shift. H: mean homogeneity over the frequency '
                       'range of the SPL over distance.</p>', width=1300)]
    for label, setup_file, drop in CASES:
        case = FitCase(setup_file, drop)
        t = time.perf_counter()
        fit = case.fit()
        seconds = time.perf_counter() - t
        arrays = {'PALC start': case.x_start}
        old = case.old_target_slope()
        if old is not None:
            arrays['old target slope'] = old
        arrays['fast fit'] = fit.x
        print(f'{label}: {len(fit.x)} cabinets, {seconds:.2f} s, '
              f'{fit.nfev} steps; ' + ', '.join(
                  '{}: rms {:.2f} H {:.2f}'.format(k, *case.evaluate(x)[:2])
                  for k, x in arrays.items()), flush=True)
        blocks += [Div(text=f'<h3>{label}</h3>fit {seconds:.2f} s, '
                            f'{fit.nfev} steps<br>' + '<br>'.join(
                                describe(case, k, x)
                                for k, x in arrays.items()), width=1300),
                   row(*case_figures(case, arrays))]
    (HERE / 'reports').mkdir(exist_ok=True)
    save(column(*blocks), filename=HERE / 'reports' / 'fast_mode.html',
         title='Target slope: fast mode', resources='cdn')


if __name__ == '__main__':
    main()
