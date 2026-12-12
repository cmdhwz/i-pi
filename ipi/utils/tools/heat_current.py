"""Heat-current correlation and Green–Kubo integration for independent runs."""

import operator

import numpy as np

# Exact SI definitions: elementary charge and Boltzmann constant.
_EV_J = 1.602176634e-19
_KB_SI = 1.380649e-23
# (eV Å/fs)^2 * fs / (k_B [J/K] * Å^3) -> W/(m K).
_GK_FACTOR = _EV_J**2 * 1e25 / _KB_SI


def heat_current_acf(current, max_lag, *, subtract_mean=False):
    """Return C[a,b](k) = mean_t J_a(t) J_b(t+k) for each lane.

    ``current`` has shape (lanes, samples, 3), in eV Å/fs. Correlations
    are linear, normalized by the number of time origins for each lag, and
    retain all nine components. Mean subtraction is per lane and component;
    it is disabled by default. The result has shape (lanes, max_lag+1, 3, 3).
    """
    if np.iscomplexobj(current):
        raise ValueError("current must be real")
    current = np.asarray(current, dtype=np.float64)
    if (
        current.ndim != 3
        or current.shape[0] == 0
        or current.shape[1] == 0
        or current.shape[2] != 3
    ):
        raise ValueError(
            "current must have shape (lanes, samples, 3) with nonempty axes"
        )
    if not np.isfinite(current).all():
        raise ValueError("current must be finite")
    try:
        if isinstance(max_lag, (bool, np.bool_)):
            raise TypeError
        max_lag = operator.index(max_lag)
    except TypeError as exc:
        raise ValueError("max_lag must be an integer") from exc
    samples = current.shape[1]
    if max_lag < 0 or max_lag >= samples:
        raise ValueError("max_lag must be between 0 and samples - 1")
    if subtract_mean:
        current = current - current.mean(axis=1, keepdims=True)
    # A power of two no smaller than 2*M-1 prevents circular wraparound.
    nfft = 1 << (2 * samples - 2).bit_length()
    spectrum = np.fft.rfft(current, n=nfft, axis=1)
    result = np.empty((current.shape[0], max_lag + 1, 3, 3), dtype=np.float64)
    origins = samples - np.arange(max_lag + 1, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            cross = spectrum[:, :, a].conj() * spectrum[:, :, b]
            result[:, :, a, b] = (
                np.fft.irfft(cross, n=nfft, axis=1)[:, : max_lag + 1] / origins
            )
    return result


def _positive_per_lane(value, lanes, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        value = np.full(lanes, value)
    if value.shape != (lanes,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError(
            f"{name} must be positive and scalar or have one value per lane"
        )
    return value


def running_conductivity(acf, dt_fs, temperature_K, volume_A3):
    """Integrate each lane's ACF into a tensor in W/(m K).

    Input ACF is in (eV Å/fs)^2, dt in fs, temperature in K and volume in
    Å^3. Temperature and volume may be scalar or one value per lane. The
    trapezoidal integral starts at zero and is normalized separately by each
    lane's k_B T^2 V. This expects the extensive heat current, not a current
    density.
    """
    if np.iscomplexobj(acf):
        raise ValueError("acf must be real")
    acf = np.asarray(acf, dtype=np.float64)
    if (
        acf.ndim != 4
        or acf.shape[0] == 0
        or acf.shape[1] == 0
        or acf.shape[2:] != (3, 3)
    ):
        raise ValueError("acf must have shape (lanes, lags, 3, 3) with nonempty axes")
    if not np.isfinite(acf).all():
        raise ValueError("acf must be finite")
    if np.ndim(dt_fs) != 0 or np.iscomplexobj(dt_fs):
        raise ValueError("dt_fs must be a positive finite scalar")
    dt = float(dt_fs)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt_fs must be a positive finite scalar")
    temperature = _positive_per_lane(temperature_K, acf.shape[0], "temperature_K")
    volume = _positive_per_lane(volume_A3, acf.shape[0], "volume_A3")
    result = np.empty_like(acf)
    result[:, 0] = 0.0
    np.add(acf[:, :-1], acf[:, 1:], out=result[:, 1:])
    result[:, 1:] *= 0.5 * dt
    np.cumsum(result[:, 1:], axis=1, out=result[:, 1:])
    result *= (_GK_FACTOR / temperature**2 / volume)[:, None, None, None]
    return result


def aggregate(values):
    """Return equal-lane mean and sample standard error; one lane gives NaN SEM."""
    if np.iscomplexobj(values):
        raise ValueError("values must be real")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 0 or values.shape[0] == 0:
        raise ValueError("values must contain at least one lane")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    mean = np.mean(values, axis=0)
    sem = (
        np.full_like(mean, np.nan)
        if values.shape[0] == 1
        else np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])
    )
    return mean, sem
