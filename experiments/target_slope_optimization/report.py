"""Figures shared by the reports of fast_mode.py and multi_objective.py."""
import numpy as np
from bokeh.models import FixedTicker
from bokeh.plotting import figure

COLORS = {'PALC start': 'gray', 'old target slope': 'orange',
          'fast fit': 'royalblue', 'best target': 'crimson',
          'knee': 'purple', 'best homogeneity': 'seagreen'}


def place_legend(fig):
    """Legend below the figure, so that it hides no data."""
    legend = fig.legend[0]
    fig.add_layout(legend, 'below')
    legend.ncols = 4
    legend.orientation = 'horizontal'
    legend.label_text_font_size = '8pt'
    legend.border_line_alpha = 0


def case_figures(case, arrays):
    """SPL over distance, H(f) and angles of some arrays ({label: x})."""
    size = dict(width=440, height=430)
    sod = figure(title='SPL over distance (shifted to the target)',
                 x_axis_label='distance in m', y_axis_label='dB', **size)
    hom = figure(title='Homogeneity H(f), 10-90 % spread',
                 x_axis_type='log', x_axis_label='f in Hz',
                 y_axis_label='dB', **size)
    ang = figure(title='Tilt angles', x_axis_label='cabinet',
                 y_axis_label='deg', **size)
    for label, x in arrays.items():
        _, _, h, d, levels = case.evaluate(x)
        order = np.argsort(d)
        style = dict(color=COLORS[label], line_width=2, legend_label=label)
        sod.line(d[order], (levels - case.level_offset(d, levels))[order],
                 **style)
        hom.line(case.model.frequencies, h, **style)
        cabinets = np.arange(1, len(x) + 1)
        ang.line(cabinets, np.cumsum(x), **style)
        ang.scatter(cabinets, np.cumsum(x), color=COLORS[label])
    sod.line(case.target_d, case.target_db, color='lime', line_dash='dashed',
             line_width=3, legend_label='target')
    hom.xaxis.ticker = FixedTicker(ticks=[250, 500, 1000, 2000, 4000, 8000])
    for fig in (sod, hom, ang):
        place_legend(fig)
    return sod, hom, ang


def describe(case, label, x):
    rms, h, *_ = case.evaluate(x)
    return (f'{label}: rms {rms:.2f} dB, H {h:.2f} dB; tilt '
            f'{np.round(np.cumsum(x), 1).tolist()}; between cabinets '
            f'{np.round(x[1:], 1).tolist()}')
