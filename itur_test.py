#!/usr/bin/env python3
import numpy as np
import itur
import matplotlib.pyplot as plt
import os
from astropy.constants import c

PLOT_DIR = "figures"
os.makedirs(PLOT_DIR, exist_ok=True)
STATS_DIR = "stats"
os.makedirs(STATS_DIR, exist_ok=True)
c_si = c.value

# -------------------------------------------------
# Configuration
# -------------------------------------------------
# Kiruna, Sweden
"""
LOC = "Kiruna"
LAT = 67.848889
LON = 20.302778
HS = 0.579
EL = 13.6
"""
# Svalbard Satellite Station

LOC = "Svalbard"
LAT = 78.229772
LON = 15.407786
HS = 0.4
EL = 2.9

# López de Micay Colombia
"""
LOC = "López_de_Micay"
LAT = 2.845861
LON = -77.248056
HS = 0.089
EL = 20.2
"""
# 0°N, 0°E
"""
LOC = "0°N_0°E"
LAT = 0.0
LON = 0.0
HS = 0.0
EL = 80.8
"""

# Graz
"""
LOC = "Graz"
LAT = 47.0707
LON = 15.4395
HS = 0.35                               # km
EL = 35.0                               # degrees
"""
FREQ = 20.0                             # GHz
D = 0.7 * c_si / (FREQ * 1e9)           # m
ETA = 0.35                              # 0.3-0.4 for patch antennas when detailed antenna data is unavailable

P_EXCEED = 0.01

DAYS = 365
TS = 60                                 # sample interval
NS = int(DAYS * 24 * 3600 / TS)

MAX_FADE_DB = 40.0

# -------------------------------------------------
# Model setup
# -------------------------------------------------
itur.models.itu1853.change_version(1)
itur.models.itu1853.set_seed(42)

print(f"Simulating tropospheric attenuation for {LOC}")
print(f"Samples: {NS}")

# -------------------------------------------------
# Run synthesis
# -------------------------------------------------
Ag_Av, Ac, Ar, As, A = itur.models.itu1853.total_attenuation_synthesis(
    lat=LAT,
    lon=LON,
    f=FREQ,
    el=EL,
    p=P_EXCEED,
    D=D,
    Ns=NS,
    Ts=TS,
    hs=HS,
    eta=ETA,
    return_contributions=True,
)

# Convert to numpy
Ag_Av = np.asarray(Ag_Av)
Ac = np.asarray(Ac)
Ar = np.asarray(Ar)
As = np.asarray(As)
A = np.asarray(A)

# -------------------------------------------------
# Physical clipping
# -------------------------------------------------
A_clipped = np.clip(A, 0.0, MAX_FADE_DB)

# -------------------------------------------------
# Statistics
# -------------------------------------------------
def report(name, x):
    print(f"\n{name}")
    print(f"  Max: {np.max(x):6.2f} dB")
    print(f"  1% : {np.percentile(x, 99):6.2f} dB")
    print(f"  Mean: {np.mean(x):6.2f} dB")

print("\n--- Components ---")
report("Gaseous (O2 + H2O)", Ag_Av)
report("Cloud", Ac)
report("Rain", Ar)
report("Scintillation", As)

print("\n--- Total ---")
report("Total (raw)", A)
report("Total (clipped)", A_clipped)

# ------------------------------
# Save statistics to a text file
# ------------------------------
stats_file = os.path.join(STATS_DIR, f"attenuation_statistics_{DAYS}_days_{LOC}.txt")
with open(stats_file, "w") as f:
    def report_file(name, x):
        f.write(f"{name}\n")
        f.write(f"  Max: {np.max(x):6.2f} dB\n")
        f.write(f"  1% : {np.percentile(x, 99):6.2f} dB\n")
        f.write(f"  Mean: {np.mean(x):6.2f} dB\n\n")

    f.write("--- Components ---\n\n")
    report_file("Gaseous (O2 + H2O)", Ag_Av)
    report_file("Cloud", Ac)
    report_file("Rain", Ar)
    report_file("Scintillation", As)

    f.write("--- Total ---\n\n")
    report_file("Total (raw)", A)
    report_file("Total (clipped)", A_clipped)

print(f"\nStatistics saved to: {stats_file}")

# ------------------------------
# Plot: Time series of components (downsampled for 30 days)
# ------------------------------
plt.figure(figsize=(14, 6))
time = np.arange(NS) / 3600  # hours

# Downsample factor: 1 sample per minute
factor = 60
time_plot = time[::factor]
Ag_Av_plot = Ag_Av[::factor]
Ac_plot    = Ac[::factor]
Ar_plot    = Ar[::factor]
As_plot    = As[::factor]
A_plot     = A[::factor]

plt.plot(time_plot, Ag_Av_plot, label="Gaseous (O2 + H2O)")
plt.plot(time_plot, Ac_plot, label="Cloud")
plt.plot(time_plot, Ar_plot, label="Rain")
plt.plot(time_plot, As_plot, label="Scintillation")
plt.plot(time_plot, A_plot, label="Total", color="black", linewidth=2)

plt.xlabel("Time (hours)")
plt.ylabel("Attenuation (dB)")
plt.title(f"Tropospheric Attenuation Components ({LOC}, {DAYS} days, downsampled)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/time_series_{DAYS}_days_{LOC}.png", dpi=150)
plt.close()


# ------------------------------
# Plot: Exceedance curves for full 30 days (downsampled for plotting)
# ------------------------------
plt.figure(figsize=(10, 6))

def plot_exceedance(x, label, max_points=50000):
    x_sorted = np.sort(x)[::-1]  # sort descending
    if len(x_sorted) > max_points:
        idx = np.linspace(0, len(x_sorted)-1, max_points).astype(int)
        x_sorted = x_sorted[idx]
    p = np.linspace(0, 100, len(x_sorted))  # % of time exceeded
    plt.semilogx(p, x_sorted, label=label)

plot_exceedance(Ag_Av, "Gaseous (O2 + H2O)")
plot_exceedance(Ac, "Cloud")
plot_exceedance(Ar, "Rain")
plot_exceedance(As, "Scintillation")
plot_exceedance(A, "Total")

plt.gca().invert_xaxis()  # rare events on left
plt.xlabel("Exceedance (%)")
plt.ylabel("Attenuation (dB)")
plt.title(f"Exceedance Curves - {DAYS} days ({LOC}, {FREQ} GHz, {EL}°)")
plt.legend()
plt.grid(True, which="both", linestyle="--")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/exceedance_curves_{DAYS}_days_{LOC}.png", dpi=150)
plt.close()



print("\nDone.")


