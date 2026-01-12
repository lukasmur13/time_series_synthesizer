import numpy as np
from scipy.special import erfc, erfcinv
from scipy.stats import norm
import os

PLOT_DIR = "figures"
os.makedirs(PLOT_DIR, exist_ok=True)

def Q(x):
    """Gaussian Q-function."""
    return 0.5 * erfc(x / np.sqrt(2))

def Qinv(p):
    """
    Inverse Q-function.
    p must satisfy 0 < p < 1.
    """
    return np.sqrt(2) * erfcinv(2 * p)

def lowpass_recursive(noise, beta, Ts=1.0):
    """
    Recursive low-pass filter:
        X[k] = rho * X[k-1] + sqrt(1 - rho^2) * n[k]
    """
    rho = np.exp(-beta * Ts)
    x = np.zeros_like(noise)
    for k in range(1, len(noise)):
        x[k] = rho * x[k-1] + np.sqrt(1 - rho**2) * noise[k]
    return x

def synthesize_rain_attenuation(
    n_samples,
    m,
    sigma,
    Prain,
    beta=2e-4,
    Ts=1.0,
    discard=200_000,
    seed=None,
):
    """cloud_log_distribution
    ITU-R P.1853-1 rain attenuation time series synthesizer.

    Parameters
    ----------
    n_samples : int
        Desired output length (after discarding transient).
    m, sigma : float
        Log-normal parameters of rain attenuation.
    Prain : float
        Probability of rain (fraction, not %).
    beta : float
        Time-dynamics parameter (s^-1).
    """

    if seed is not None:
        np.random.seed(seed)

    # Step C1: attenuation offset
    A_offset = np.exp(m + sigma * Qinv(Prain))

    # Step D1: white Gaussian noise
    total_len = n_samples + discard
    n = np.random.randn(total_len)

    # Step D3: low-pass filter
    x = lowpass_recursive(n, beta, Ts)

    # Step D4: log-normal transform
    y = np.exp(m + sigma * x)

    # Step D5 (robust): empirical offset to enforce Prain exactly
    A = np.exp(m + sigma * x)

    A_offset = np.quantile(A, 1 - Prain)
    A = np.maximum(A - A_offset, 0.0)


    # Step D6: discard transient
    return A[discard:]

def synthesize_cloud_ilwc(
    n_samples,
    m,
    sigma,
    PCLW,
    beta1=7.17e-4,
    beta2=2.01e-5,
    gamma1=0.349,
    gamma2=0.830,
    Ts=1.0,
    discard=500_000,
    seed=None,
):
    """
    ITU-R P.1853-1 cloud ILWC time series synthesizer.
    """

    if seed is not None:
        np.random.seed(seed)

    # Step C1: truncation threshold
    alpha = Qinv(1 - PCLW)

    total_len = n_samples + discard
    n = np.random.randn(total_len)

    # Step D3: dual low-pass filters
    x1 = lowpass_recursive(n, beta1, Ts)
    x2 = lowpass_recursive(n, beta2, Ts)

    # Step D4: correlated Gaussian process
    Gc = gamma1 * x1 + gamma2 * x2
    Gc /= np.sqrt(gamma1**2 + gamma2**2)

    # Step D5 (robust): enforce PCLW empirically

    # Find threshold so that P(Gc > threshold) = PCLW
    threshold = np.quantile(Gc, 1 - PCLW)

    L = np.zeros_like(Gc)
    idx = Gc > threshold

    # Conditional log-normal mapping
    p = Q(Gc[idx]) / PCLW
    p = np.clip(p, 1e-12, 1 - 1e-12)

    L[idx] = np.exp(m + sigma * Qinv(p))


    # Step D6: discard transient
    return L[discard:]

def apply_cloud_rain_correlation(A_rain, L_cloud):
    """
    Enforce ITU-R rule:
    If rain > 0 dB AND ILWC > 1 mm,
    cloud attenuation must be interpolated.
    """
    L = L_cloud.copy()
    mask = (A_rain > 0) & (L_cloud > 1.0)

    if np.any(mask):
        valid = ~mask
        L[mask] = np.interp(
            np.flatnonzero(mask),
            np.flatnonzero(valid),
            L_cloud[valid],
        )

    return L

# Example parameters (illustrative only)
m_rain = 1.2
sigma_rain = 0.8
Prain = 0.05

m_cloud = -0.1
sigma_cloud = 0.6
PCLW = 0.3

N = 100_000

A_rain = synthesize_rain_attenuation(
    N, m_rain, sigma_rain, Prain, seed=1
)

L_cloud = synthesize_cloud_ilwc(
    N, m_cloud, sigma_cloud, PCLW, seed=2
)

L_cloud_corr = apply_cloud_rain_correlation(A_rain, L_cloud)

print("Rain attenuation:")
print("  Mean (non-zero):", A_rain[A_rain > 0].mean())
print("  Max:", A_rain.max())
print("  Rain probability:", np.mean(A_rain > 0))

print("\nCloud ILWC:")
print("  Mean (non-zero):", L_cloud[L_cloud > 0].mean())
print("  Max:", L_cloud.max())
print("  Cloud probability:", np.mean(L_cloud > 0))

import matplotlib.pyplot as plt

t_hours = np.arange(len(A_rain)) / 3600

plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(t_hours, A_rain, lw=0.7)
plt.ylabel("Rain attenuation (dB)")
plt.title("Rain attenuation time series")

plt.subplot(2, 1, 2)
plt.plot(t_hours, L_cloud, lw=0.7)
plt.ylabel("ILWC (mm)")
plt.xlabel("Time (hours)")
plt.title("Cloud liquid water content time series")

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/timeseries_rain_cloud.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
vals = A_rain[A_rain > 0]
plt.hist(np.log(vals), bins=80, density=True)
plt.xlabel("log(Rain attenuation [dB])")
plt.ylabel("PDF")
plt.title("Rain attenuation log-domain distribution")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/rain_log_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
vals = L_cloud[L_cloud > 0]
plt.hist(np.log(vals), bins=80, density=True)
plt.xlabel("log(ILWC [mm])")
plt.ylabel("PDF")
plt.title("Cloud ILWC log-domain distribution")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/cloud_log_distribution.png", dpi=150)
plt.close()

def autocorr(x, max_lag=5000):
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")
    ac = ac[len(ac)//2:]
    return ac[:max_lag] / ac[0]

plt.figure(figsize=(6, 4))
plt.plot(autocorr(A_rain[A_rain > 0], 2000))
plt.xlabel("Lag (s)")
plt.ylabel("Normalized autocorrelation")
plt.title("Rain attenuation autocorrelation")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/rain_autocorrelation.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(autocorr(L_cloud[L_cloud > 0], 2000))
plt.xlabel("Lag (s)")
plt.ylabel("Normalized autocorrelation")
plt.title("Cloud ILWC autocorrelation")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/cloud_autocorrelation.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(A_rain[:20000], label="Rain attenuation", lw=0.8)
plt.plot(L_cloud_corr[:20000], label="Cloud ILWC (corrected)", alpha=0.7)
plt.legend()
plt.title("Rain–cloud coupling example")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/rain_cloud_coupling.png", dpi=150)
plt.close()

