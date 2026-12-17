#!/usr/bin/env python
'''Plot the stable age distribution.'''

import matplotlib.pyplot
import numpy
import scipy

from _context import common, herd
import herd.age
import herd.utility

AGE_MAX = 25
AGE_STEP = 0.05

birth_peak_times = numpy.linspace(0, 1, 4, endpoint=False)
ages = herd.utility.arange(0, AGE_MAX, AGE_STEP, endpoint=True)


def get_age_structure(ages):
    parameters = herd.Parameters()
    return herd.age.Age(parameters).pdf(ages)


def plot_age_structure(age_structure):
    parameters = herd.Parameters()

    def mortality_sf(age):
        return herd.events.mortality.sf(
            parameters.mortality_age_dependent, age
        )

    (mortality_sf_scale, _) = scipy.integrate.quad(mortality_sf,
                                                   ages[0], ages[-1])
    (fig, ax) = matplotlib.pyplot.subplots()
    ax.plot(ages, age_structure, alpha=0.7)
    ax.plot(ages, mortality_sf(ages) / mortality_sf_scale,
            label='scaled mortality survival',
            color='black', linestyle='dotted')
    ax.set_xlabel(f'age ({common.TIME_UNIT})')
    ax.set_ylabel(f'density ({common.TIME_UNIT}$^{{-1}}$)')
    fig.tight_layout()
    return ax


if __name__ == '__main__':
    age_structure = get_age_structure(ages)
    plot_age_structure(age_structure)
    matplotlib.pyplot.show()
