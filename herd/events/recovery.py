import scipy

from .. import _event, _rv
from . import antibody_gain


class WaitingTime(_rv.MemorylessWaitingTimeMixin,
                  _rv.ScipyRV):
    '''The waiting time to recovery.'''
    def rv(self, parameters):
        scale = parameters.recovery_mean
        return scipy.stats.expon(scale=scale)


class RecoveryTo(antibody_gain.AntibodyGainTo):
    '''Whether recovery leads to carrier infection or one of the
    recovered states.'''
    def choices(self, parameters):
        p_carrier = parameters.recovery_to_carrier_probability
        choices_recovered = super().choices(parameters)
        return {
            'carrier_1': p_carrier,
        } | {
            recovered: (1 - p_carrier) * p_recovered
            for (recovered, p_recovered) in choices_recovered.items()
        }


class Recovery(_event.ForImmuneStatusMixin,
               _event.ToImmuneStatusesEvent):
    '''A buffalo recovering from acute infection.'''
    for_immune_status = 'infectious'
    to_immune_status = RecoveryTo
    waiting_time = WaitingTime
