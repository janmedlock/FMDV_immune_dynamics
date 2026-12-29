import scipy

from .. import _event, _rv
from . import antibody_gain


class WaitingTime(_rv.MemorylessWaitingTimeMixin,
                  _rv.ScipyRV):
    '''The waiting time to recovery from carrier.'''
    def rv(self, parameters):
        mean = parameters.carrier_recovery_mean
        scale = mean / 2
        return scipy.stats.expon(scale=scale)


class CarrierRecovery(_event.ForImmuneStatusMixin,
                      _event.ToImmuneStatusEvent):
    '''A buffalo recovering from carrier infected.'''
    for_immune_status = 'carrier_1'
    to_immune_status = 'carrier_2'
    waiting_time = WaitingTime
