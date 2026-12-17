import numpy

from .. import _event, _fundamental, _rv, immune_status


class WaitingTime(_rv.MemorylessWaitingTimeMixin,
                  _rv.RV):
    '''Waiting time to the next birth.'''

    def __init__(self, parameters, seed=None, _scaling=None, **kwds):
        super().__init__(parameters, seed=seed)
        self.birth_menarche = parameters.birth_menarche
        self._alpha = 1
        self._beta = 0
        if _scaling is None:
            _scaling = _fundamental.find_birth_scaling(parameters, **kwds)
        assert _scaling > 0.
        self._scaling = _scaling

    def hazard(self, age, out=None):
        if out is None:
            out = numpy.empty(age.shape)
        out[()] = numpy.where(age >= self.birth_menarche, self._scaling, 0.)
        return out

    def logsf(self, age, age0):
        left = numpy.clip(age0, self.birth_menarche, None)
        right = numpy.clip(age, self.birth_menarche, None)
        return -self._scaling * (right - left)

    def sf(self, age, age0):
        '''Survival function.'''
        return numpy.exp(self.logsf(age, age0))

    def cdf(self, age, age0):
        '''Cumulative distribution function.'''
        return -numpy.expm1(self.logsf(age, age0))

    def logcdf(self, age, age0):
        '''The logarithm of the cumulative distribution function.'''
        return numpy.log1p(-self.sf(age, age0))

    def logpdf(self, age, age0):
        '''Logarithm of the probability density function.'''
        return (numpy.log(self.hazard(age)) + self.logsf(age, age0))

    def pdf(self, age, age0):
        '''The probability density function.'''
        return numpy.exp(self.logpdf(age, age0))

    def isf(self, q, age0):
        '''Inverse survival function.'''
        assert 0 <= q <= 1
        with numpy.errstate(divide='ignore'):
            return (
                numpy.clip(self.birth_menarche - age0, 0, None)
                - numpy.log(q) / self._scaling
            )

    def ppf(self, q, age0):
        '''Percent point function, the inverse of the CDF.'''
        return self.isf(1 - q, age0)

    def rvs(self, age0, size=None):
        return self.isf(self.rng.random(size=size), age0)


class BuffaloMixin:
    '''Mixin for `..buffalo.Buffalo()` to add the method needed by
    `Birth()`.'''
    def give_birth(self):
        '''Give birth to a new offspring.'''
        assert self.sex == 'female'
        offspring_immune_status = immune_status.birth_immune_status[
            self.immune_status]
        offspring = type(self)(self.herd, offspring_immune_status)
        self.herd.add(offspring)


class Birth(_event.ForSexMixin,
            _event.Event):
    '''A buffalo giving birth.'''
    for_sex = 'female'
    waiting_time = WaitingTime

    @property
    def waiting_time_rvs_args(self):
        '''Arguments to pass to `.waiting_time.rvs()`.'''
        return (self.buffalo.age,)

    def do(self):
        self.buffalo.give_birth()
        # Add next birth.
        self.time = self.sample_time()
        self.buffalo.events.add(self)
