import scipy

from .. import _event, _rv


# Because buffalo are born into 'maternal_immunity', age is time since
# entry
class WaitingTime(_rv.MemorylessWaitingTimeMixin,
                  _rv.ScipyRV):
    '''Time to waning of maternal immunity.'''
    def rv(self, parameters):
        scale = parameters.maternal_immunity_duration_mean
        return scipy.stats.expon(scale=scale)


class MaternalImmunityWaning(_event.ForImmuneStatusMixin,
                             _event.ToImmuneStatusEvent):
    '''A buffalo losing maternal immunity.'''
    for_immune_status = 'maternal_immunity'
    to_immune_status = 'susceptible'
    waiting_time = WaitingTime
