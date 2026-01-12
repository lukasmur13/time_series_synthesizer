import numpy as np
import os
from scipy.stats import norm
import matplotlib.pyplot as plt

PLOT_DIR = "figures"
os.makedirs(PLOT_DIR, exist_ok=True)

def low_pass_filter(n, p):
    b0 = np.sqrt(1 - p**2)
    y = np.zeros_like(n)
    y[0] = b0 * n[0]
    for k in range(1, len(n)):
        y[k] = p * y[k-1] + b0 * n[k]
    return y

# ----------------------------------------------------------------------------------------------------------------------
# Water vapour attenuation
# ----------------------------------------------------------------------------------------------------------------------

# Parameters
N = 1000
p_wv = 0.9
lamda_wv = 2.0
k_wv = 1.5

# Step 1: Generate AWGN
n = np.random.randn(N)

# Step 2: Low-pass filter to get correlated Gaussian process
G_wv = low_pass_filter(n, p_wv)

# Step 3: Map to Weibull attenuation
Q_Gwv = norm.sf(G_wv)
A_wv = lamda_wv * (-np.log(Q_Gwv))**(1/k_wv)

# Plot
plt.plot(A_wv, label='Water vapor attenuation (dB)')
plt.xlabel('Sample k')
plt.ylabel('A_wv [dB]')
plt.legend()
plt.savefig(f"{PLOT_DIR}/A_wv_plot.png", dpi=300)
plt.close()


# ----------------------------------------------------------------------------------------------------------------------
# Cloud attenuation
# ----------------------------------------------------------------------------------------------------------------------

# Parameters
N = 1000
p_c = 0.9
lamda_c = 2.0
k_c = 1.5

# Step 1: Generate AWGN
n = np.random.randn(N)

#TODO pc1 pc2
X_c1 = low_pass_filter(n, p_c)
X_c2 = low_pass_filter(n, p_c)

beta1=7.17e-4
beta2=2.01e-5
gamma1=0.349
gamma2=0.830

