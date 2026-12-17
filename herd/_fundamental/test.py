import contextlib
import functools
import math
import time

from . import _solver, fundamental


def _time_uncached(func):
    '''Decorator for timing.'''

    @functools.wraps(func)
    def wrapper(*args, **kwds):
        (t_0, p_0) = (time.perf_counter(), time.process_time())
        # Use the uncached `.func()` to force computation
        result = func.func(*args, **kwds)
        (t, p) = (time.perf_counter() - t_0, time.process_time() - p_0)
        return (result, t, p)

    return wrapper


def _find_stable_age_structure_fast(solver_params):
    '''Compute the dominant eigenvalue and eigenvector.'''
    solver = _solver.Solver(solver_params)
    # Don't time `fundamental._find_birth_scaling()`. Hopefully the result
    # is in the cache.
    birth_scaling = fundamental._find_birth_scaling(solver_params,
                                                    solver=solver)
    ((r, v, a), t, p) = _time_uncached(fundamental._find_dominant_eigen)(
        birth_scaling, solver_params, solver=solver
    )
    if not math.isclose(r, 0):
        print(f'{r=:g}')
    return (v, a, t, p)


@contextlib.contextmanager
def _uncached_find_dominant_eigen():
    '''Temporarily monkeypatch `_find_dominant_eigen()` to its
    non-caching version.'''
    _find_dominant_eigen = fundamental._find_dominant_eigen
    fundamental._find_dominant_eigen = _find_dominant_eigen.func
    try:
        yield
    finally:
        fundamental._find_dominant_eigen = _find_dominant_eigen


def _find_stable_age_structure_slow(solver_params):
    '''Compute the birth scaling.'''
    with _uncached_find_dominant_eigen():
        (_, t, p) = _time_uncached(fundamental._find_birth_scaling)(
            solver_params
        )
    (v, a) = fundamental.find_stable_age_structure(solver_params)
    return (v, a, t, p)


def find_stable_age_structure(params, fast=True):
    '''Benchmark `fundamental`.'''
    find_stable_age_structure_ = (
        _find_stable_age_structure_fast if fast
        else _find_stable_age_structure_slow
    )
    solver_params = _solver.Parameters(params)
    (v, a, t, p) = find_stable_age_structure_(solver_params)
    fast_str = 'Fast' if fast else 'Slow'
    print(f'{fast_str} benchmark took {t:g} s clock, {p:g} s CPU')
    return (v, a)
