r'''The McKendrick–von Foerster age-structured PDE model
for the density u(t, a) of buffalo of age a at time t is
(d/dt + d/da) u(t, a) = - d(a) u(t, a),
u(t, 0) = \int_0^{inf} b(a) u(t, a) da
u(0, a) = u_0(a).
The birth rate `b(a)` is the product of
`female_probability` and `birth.WaitingTime().hazard(a)` in our model.

After discretizing in age, the fundamental matrix Psi(step) is the
fundamental solution of the PDEs over one time step, starting from the
initial condition Psi(0) = I, the identity matrix.

Here, the PDE is solved using the Crank–Nicolson method on
characteristics, following the work of Fabio Milner.'''

import scipy

from .. import defaults, events, parameters, utility


class Parameters(parameters.Parameters):
    '''Build a `herd.parameters.Parameters()`-like object that
    only has the parameters needed by `Solver()`
    so that it can be efficiently cached.'''

    def __init__(self, params):
        # Generally, the values of these parameters should be
        # floats, so explicitly convert them so the cache doesn't
        # get duplicated keys for the float and int representation
        # of the same number, e.g. `float(0)` and `int(0)`.
        self.birth_menarche = float(params.birth_menarche)
        self.female_probability = float(params.female_probability)
        self.mortality_age_dependent = bool(params.mortality_age_dependent)


class Solver:
    '''Solve for the fundamental matrix.'''

    def __init__(self, params, step=defaults.STEP, age_max=defaults.AGE_MAX):
        self.params = params
        self.step = step
        self.ages = utility.arange(0., age_max, step, endpoint=True)
        mortality_waiting_time = events.mortality.WaitingTime(self.params)
        self._matrices = self._build_matrices(mortality_waiting_time)
        self.birth_waiting_time = events.birth.WaitingTime(self.params,
                                                           _scaling=1)

    def _build_matrices(self, mortality_waiting_time):
        r'''The Crank–Nicolson method is
        (1 + dt / 2 * d_0) * u_0^n
        = f \sum_j (b_j u_j^n + b_{j + 1} u_{j + 1}^n) * dt / 2
          + f \sum_j (b_j u_j^{n - 1}
                      + b_{j + 1} u_{j + 1}^{n - 1}) * dt / 2,
        (u_i^n - u_{i - 1}^{n - 1}) / dt
        = - (d_i * u_i^n + d_{i - 1} * u_{i - 1}^{n - 1}) / 2,
        for i = 1, 2, ....
        This can be written as
        M_{next} @ u^n = M_{curr} @ u^{n - 1},
        with
        M_{next} = N_{next} - b * B,
        M_{curr} = N_{curr} + b * B,
        N_{next} = I - dt / 2 * F,
        N_{curr} = A @ (I + dt / 2 * F),
        A[i, i - 1] = A[-1, -1] = 1,
        F = Diag(-d),
        B[0] = f * dt * [1, 1, 1, ..., 1, 1, 1].
        The first row of B implements the composite endpoint rule for
        the birth integral, along with scaling by
        `female_probability`.'''
        n_ages = len(self.ages)
        I = scipy.sparse.eye_array(n_ages)
        A = scipy.sparse.coo_array((n_ages, n_ages))
        A.setdiag(1., -1)
        A[-1, -1] = 1.
        d = mortality_waiting_time.hazard(self.ages)
        F = scipy.sparse.diags_array(-d)
        B = scipy.sparse.coo_array((n_ages, n_ages))
        B[0, :] = self.params.female_probability * self.step / 2.
        return {
            'N_next': scipy.sparse.csc_array(I - self.step / 2. * F),
            'N_curr': scipy.sparse.csc_array(A @ (I + self.step / 2. * F)),
            'B': scipy.sparse.csc_array(B),
        }

    def solve(self, birth_scaling):
        '''Find the fundamental solution Psi_step.'''
        self.birth_waiting_time._scaling = birth_scaling
        b_times_B = (
            self.birth_waiting_time.hazard(self.ages)
            * self._matrices['B']
        )
        M_next = self._matrices['N_next'] - b_times_B
        M_curr = self._matrices['N_curr'] + b_times_B
        return scipy.sparse.linalg.spsolve(M_next, M_curr)
