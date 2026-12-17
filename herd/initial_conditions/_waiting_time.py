'''Handle waiting times.'''

import numpy

from .. import events


def name(waiting_time):
    module = waiting_time.__module__
    return module.split('.')[-1]


class BirthWaitingTime:
    '''Avoid the slow `_fundamental.find_birth_scaling()`'''

    def __init__(self, parameters, mortality):
        self.female_probability = parameters.female_probability
        self.birth = events.birth.WaitingTime(parameters, _scaling=1)
        self.mortality = mortality

    def hazard(self, ages):
        hazard = self.birth.hazard(ages)
        # Scale to get 0 population growth rate using the `ages`
        # from `Solver()`, rather than the ages used by
        # `_fundamental.find_birth_scaling()`
        (da, *da_rest) = numpy.diff(ages)
        assert numpy.allclose(da, da_rest)
        hazard /= (
            self.female_probability
            * hazard
            * self.mortality.sf(ages)
        ).sum() * da
        return hazard



class InfectionWaitingTime:
    '''Dummy infection waiting time with hazard = 1.'''
    def __init__(self, parameters):
        pass

    def hazard(self, ages):
        return numpy.ones_like(ages, dtype=float)


class WaitingTimes:
    '''Helper to get parameterized instances of waiting times.'''

    def __init__(self, parameters):
        self.parameters = parameters
        self._d = {}  # Cache

    def __getitem__(self, waiting_time):
        try:
            return self._d[waiting_time]
        except KeyError:
            pass
        if waiting_time is events.birth.WaitingTime:
            val = BirthWaitingTime(self.parameters,
                                   self[events.mortality.WaitingTime])
        elif waiting_time is events.infection.WaitingTime:
            val = InfectionWaitingTime(self.parameters)
        else:
            val = waiting_time(self.parameters)
        self._d[waiting_time] = val
        return val
