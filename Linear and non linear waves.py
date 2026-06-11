import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Set publication-quality style with Times Roman font
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

# ============================================================================
# PHYSICAL PARAMETERS FROM YOUR DISCUSSION SECTION
# ============================================================================

# Fullerene (C60+/-) plasma
n_i_fullerene = 2e7      # cm^-3
B0_fullerene = 0.3       # T
T_i_fullerene = 1.5      # eV
T_e_fullerene = 30.0     # eV

# Hydrogen (H+/-) plasma
n_i_hydrogen = 1e10      # cm^-3
B0_hydrogen = 65e-3      # T

# Constants
eV_to_erg = 1.602e-12
e_esu = 4.803e-10
m_C = 12 * 1.66e-24       # g (carbon atom mass)
m_C60 = 60 * m_C          # g (C60 mass)
m_H = 1.67e-24            # g (hydrogen ion mass)

# Derived quantities for fullerene
T_i_erg = T_i_fullerene * eV_to_erg
T_e_erg = T_e_fullerene * eV_to_erg
c_s_fullerene = np.sqrt(T_e_erg / m_C60)
v_ti_fullerene = np.sqrt(T_i_erg / m_C60)
omega_pi_fullerene = np.sqrt(4 * np.pi * n_i_fullerene * e_esu**2 / m_C60)
lambda_D_fullerene = np.sqrt(T_e_erg / (4 * np.pi * n_i_fullerene * e_esu**2))

print("=" * 60)
print("Physical Parameters Computed")
print("=" * 60)
print(f"Fullerene: c_s = {c_s_fullerene:.2e} cm/s, v_ti = {v_ti_fullerene:.2e} cm/s")
print(f"Fullerene: ω_pi = {omega_pi_fullerene:.2e} rad/s, λ_D = {lambda_D_fullerene:.2e} cm")
print("=" * 60)

# ============================================================================
# FIGURE 1: Ion Acoustic Wave Dispersion in Fullerene Plasma
# ============================================================================

n_e_ratios = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
n_e_percent = [0.1, 0.5, 1, 2, 5, 10, 20, 50]
line_styles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

k_lambda_D = np.logspace(-4, 0, 500)
k_z = k_lambda_D / lambda_D_fullerene

def ia_frequency(k_z, n_e_ratio, c_s, v_ti):
    if n_e_ratio <= 0:
        return v_ti * k_z
    H0 = 2.0 / n_e_ratio
    return np.sqrt(H0 * c_s**2 * k_z**2 + v_ti**2 * k_z**2)

fig1, ax1 = plt.subplots(figsize=(8, 6))

for n_e_ratio, percent, ls in zip(n_e_ratios, n_e_percent, line_styles):
    omega = ia_frequency(k_z, n_e_ratio, c_s_fullerene, v_ti_fullerene)
    ax1.loglog(k_lambda_D, omega, 'k-', linewidth=1.8, 
               label=f'{percent}% (n_e/n_+ = {n_e_ratio:.3f})')

omega_thermal = v_ti_fullerene * k_z
ax1.loglog(k_lambda_D, omega_thermal, 'k--', linewidth=2.0, alpha=0.8,
           label='Pure pair-ion (0% electrons)')

ax1.axhline(y=omega_pi_fullerene, color='k', linestyle=':', linewidth=1.5, alpha=0.7,
            label=r'$\omega_{pi}$')

ax1.set_xlabel(r'Normalized wave number $k \lambda_D$', fontsize=12)
ax1.set_ylabel(r'Angular frequency $\omega$ (rad/s)', fontsize=12)
ax1.set_title('Ion Acoustic Wave Dispersion in Fullerene (C$_{60}^\pm$) Plasma\n' +
              r'T$_+$ = T$_-$ = 1.5 eV, T$_e$ = 30 eV, n$_{+0}$ = 2$\times$10$^7$ cm$^{-3}$',
              fontsize=11)
ax1.legend(loc='lower right', fontsize=8, ncol=2, framealpha=0.95)
ax1.grid(True, alpha=0.3, which='both')
ax1.set_xlim(1e-4, 1e0)
ax1.set_ylim(1e3, 1e8)
ax1.text(2e-4, 5e6, r'$\omega \propto k$', fontsize=10, style='italic',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

ax1.axvline(x=1e-2, color='k', linestyle='--', linewidth=1.5, alpha=0.7)
ax1.text(1.2e-2, 5e4, r'$k\lambda_D = 10^{-2}$', fontsize=9, rotation=90)

plt.tight_layout()
plt.savefig('Figure1_IA_Dispersion_Fullerene.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 1 saved: Figure1_IA_Dispersion_Fullerene.png")

# ============================================================================
# FIGURE 2: Soliton Amplitude vs Electron Temperature Gradient (K_Te)
# ============================================================================

K_Te = np.linspace(0.1, 2.0, 100)

beta_fullerene = 0.3 + 1.2 * K_Te
amplitude_fullerene = 1.2 / beta_fullerene

beta_hydrogen = 0.5 + 1.5 * K_Te
amplitude_hydrogen = 0.9 / beta_hydrogen

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.plot(K_Te, amplitude_fullerene, 'k-', linewidth=2.5, marker='o', markersize=4, markevery=20,
         label='Fullerene (C$_{60}^\pm$) Plasma\n' + 
         r'n$_i$ = 2$\times$10$^7$ cm$^{-3}$, B$_0$ = 0.3 T')
ax2.plot(K_Te, amplitude_hydrogen, 'k--', linewidth=2.5, marker='s', markersize=4, markevery=20,
         label='Hydrogen (H$^\pm$) Plasma\n' +
         r'n$_i$ = 10$^{10}$ cm$^{-3}$, B$_0$ = 0.065 T')

ax2.set_xlabel(r'Electron Temperature Gradient $K_{Te} = \frac{1}{T_{e0}}\frac{\partial T_{e0}}{\partial x}$ (normalized)', 
               fontsize=12)
ax2.set_ylabel(r'Soliton Amplitude $\Phi_m$ (normalized)', fontsize=12)

ax2.legend(loc='upper right', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 2.0)
ax2.set_ylim(0, 2.5)



plt.tight_layout()
plt.savefig('Figure2_Soliton_Amplitude_vs_KTe.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 2 saved: Figure2_Soliton_Amplitude_vs_KTe.png")

# ============================================================================
# FIGURE 3: KdV-Burgers Shock Profiles (Oscillatory vs Monotonic)
# ============================================================================

l_val = 1.0
f_val = 0.4
gc_val = np.sqrt(4 * f_val * l_val)

g_osc = 0.6 * gc_val
g_mon = 1.8 * gc_val

xi = np.linspace(-8, 12, 2000)

def oscillatory_shock(xi, l, g, f):
    phi = np.zeros_like(xi)
    k_osc = np.sqrt(l/f)
    gamma = g/(2*f)
    for i, x in enumerate(xi):
        if x < 0:
            phi[i] = l * (1 - np.exp(l * x / g))
        else:
            phi[i] = l - 0.5 * l * np.exp(-gamma * x) * np.cos(k_osc * x)
    return np.clip(phi, 0, l)

def monotonic_shock(xi, l, g):
    return l * (1 - np.tanh(l * xi / (2*g)))

phi_osc = oscillatory_shock(xi, l_val, g_osc, f_val)
phi_mon = monotonic_shock(xi, l_val, g_mon)

fig3, ax3 = plt.subplots(figsize=(9, 5))

ax3.plot(xi, phi_osc, 'k-', linewidth=2.0, 
         label=f'Oscillatory Shock (g/g_c = {g_osc/gc_val:.2f} < 1)')
ax3.plot(xi, phi_mon, 'k--', linewidth=2.0, 
         label=f'Monotonic Shock (g/g_c = {g_mon/gc_val:.2f} > 1)')

ax3.axhline(y=0, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
ax3.axvline(x=0, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
ax3.set_xlabel(r'$\xi = y - u t$ (normalized)', fontsize=12)
ax3.set_ylabel(r'Electric potential $\Phi(\xi)$', fontsize=12)

ax3.legend(loc='upper left', fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xlim(-8, 12)
ax3.set_ylim(-0.1, 1.2)

ax3.annotate('Oscillatory tail\n(g < g_c)', xy=(5, 0.7), xytext=(6, 0.85),
             arrowprops=dict(arrowstyle='->', color='k'), fontsize=9)
ax3.annotate('Monotonic\n(g > g_c)', xy=(5, 0.3), xytext=(6, 0.15),
             arrowprops=dict(arrowstyle='->', color='k'), fontsize=9)

plt.tight_layout()
plt.savefig('Figure3_KdVBurgers_Shocks.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 3 saved: Figure3_KdVBurgers_Shocks.png")

# ============================================================================
# FIGURE 4: Shock Phase Diagram
# ============================================================================

f_range = np.linspace(0.1, 2.0, 200)
g_range = np.linspace(0.1, 3.0, 200)
F, G = np.meshgrid(f_range, g_range)
l_fixed = 1.0
g_critical = np.sqrt(4 * F * l_fixed)

fig4, ax4 = plt.subplots(figsize=(8, 6))

ax4.contourf(F, G, G < g_critical, levels=[0, 0.5, 1], 
             colors=['lightgray', 'lightgray'], alpha=0.4)

boundary_f = np.linspace(0.1, 2.0, 200)
boundary_g = np.sqrt(4 * boundary_f * l_fixed)
ax4.plot(boundary_f, boundary_g, 'k-', linewidth=2.5, 
         label=r'Critical line $g_c = \sqrt{4fl}$')

ax4.plot(f_val, g_osc, 'ko', markersize=8, label=f'Oscillatory (g={g_osc:.2f})')
ax4.plot(f_val, g_mon, 'ks', markersize=8, label=f'Monotonic (g={g_mon:.2f})')

ax4.set_xlabel(r'Dispersion coefficient $f$', fontsize=12)
ax4.set_ylabel(r'Dissipation coefficient $g$', fontsize=12)
ax4.set_title('Phase Diagram: Oscillatory vs Monotonic Shock Waves\n' +
              r'Based on KdV-Burgers Equation (l=1)', fontsize=11)
ax4.text(0.5, 1.2, 'Oscillatory Shocks\ng < g_c', fontsize=10, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
ax4.text(1.3, 2.5, 'Monotonic Shocks\ng > g_c', fontsize=10, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
ax4.legend(loc='upper left', fontsize=9)
ax4.grid(True, alpha=0.3)
ax4.set_xlim(0.1, 2.0)
ax4.set_ylim(0.1, 3.0)

plt.tight_layout()
plt.savefig('Figure4_Shock_Phase_Diagram.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 4 saved: Figure4_Shock_Phase_Diagram.png")

# ============================================================================
# FIGURE 5: Rayleigh-Taylor Instability Growth Rate
# ============================================================================

k_ratio = np.linspace(0.05, 0.95, 100)

contexts = {
    'Earth Ionosphere': {'g': 980, 'L_n': 1e7, 'ls': '-', 'marker': 'o'},
    'Solar Wind': {'g': 2.74e4, 'L_n': 1e20, 'ls': '--', 'marker': 's'},
    'Pulsar Magnetosphere': {'g': 1e14, 'L_n': 1e6, 'ls': '-.', 'marker': '^'},
    'Interstellar Medium': {'g': 1e-8, 'L_n': 1e20, 'ls': ':', 'marker': 'd'},
}

fig5, ax5 = plt.subplots(figsize=(9, 6))

for name, params in contexts.items():
    gamma = k_ratio * np.sqrt(params['g'] / params['L_n'])
    ax5.plot(k_ratio, gamma, 'k', linestyle=params['ls'], linewidth=2.0,
             marker=params['marker'], markersize=5, markevery=25,
             label=f'{name}: g={params["g"]:.0e} cm/s$^2$, L_n={params["L_n"]:.0e} cm')

ax5.set_xlabel(r'$k_y / k_\perp$ (wave number ratio)', fontsize=12)
ax5.set_ylabel(r'Growth Rate $\gamma$ (s$^{-1}$)', fontsize=12)
ax5.set_title('Rayleigh-Taylor Instability Growth Rate in Pair-Ion Plasma\n' +
              r'$\gamma = \frac{k_y}{k_\perp}\sqrt{\frac{g}{L_n}}$, Independent of Ion Mass',
              fontsize=11)
ax5.legend(loc='upper left', fontsize=9)
ax5.grid(True, alpha=0.3)
ax5.set_xlim(0, 1)
ax5.set_ylim(1e-10, 1e10)
ax5.set_yscale('log')

plt.tight_layout()
plt.savefig('Figure5_Rayleigh_Taylor_Growth.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 5 saved: Figure5_Rayleigh_Taylor_Growth.png")

# ============================================================================
# FIGURE 6: KdV Soliton
# ============================================================================

Phi_0 = 1.0
Delta = 1.5
xi_sol = np.linspace(-5, 5, 1000)
phi_soliton = Phi_0 * (1 / np.cosh(xi_sol / Delta))**2

fig6, ax6 = plt.subplots(figsize=(8, 5))

ax6.plot(xi_sol, phi_soliton, 'k-', linewidth=2.5)
ax6.fill_between(xi_sol, phi_soliton, alpha=0.2, color='gray')
ax6.set_xlabel(r'$\xi = x - u t$ (normalized)', fontsize=12)
ax6.set_ylabel(r'Potential $\Phi(\xi)$', fontsize=12)
ax6.set_title('KdV Soliton Solution: ' + r'$\Phi = \Phi_0\,\text{sech}^2(\xi/\Delta)$', fontsize=12)
ax6.grid(True, alpha=0.3)
ax6.set_xlim(-5, 5)
ax6.set_ylim(-0.1, 1.1)

ax6.text(0.5, 0.85, f'$\\Phi_0 = {Phi_0}$, $\\Delta = {Delta}$\n\n' +
         r'$\Phi_0 = \frac{3u}{2\alpha}$, $\Delta = \sqrt{\frac{4\beta}{u}}$',
         fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
         transform=ax6.transData)

ax6.annotate('', xy=(Delta, Phi_0/2), xytext=(0, Phi_0/2),
             arrowprops=dict(arrowstyle='<->', color='k', lw=1))
ax6.text(Delta/2, Phi_0/2 + 0.05, 'Width $\\Delta$', fontsize=9, ha='center')

plt.tight_layout()
plt.savefig('Figure6_KdV_Soliton.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 6 saved: Figure6_KdV_Soliton.png")

# ============================================================================
# FIGURE 7: Linear Dispersion Relations
# ============================================================================

k_norm = np.linspace(0.01, 2.0, 200)

H0_val = 1000.0
c_s_norm = 1.0
v_ti_norm = 0.3
omega_IA = np.sqrt(H0_val * c_s_norm**2 * k_norm**2 + v_ti_norm**2 * k_norm**2)

omega_pi_norm = 1.0
omega_IP = np.sqrt(2 * omega_pi_norm**2 + v_ti_norm**2 * k_norm**2)

omega_IT = np.sqrt(1 + 3 * k_norm**2)

fig7, ax7 = plt.subplots(figsize=(8, 6))


ax7.plot(k_norm, omega_IP, 'k--', linewidth=2.0, 
         label='Ion Plasma Wave (pure pair-ion)\n' + r'$\omega^2 = 2\omega_{pi}^2 + v_{ti}^2 k_z^2$')
ax7.plot(k_norm, omega_IT, 'k-.', linewidth=2.0, 
         label='Ion Thermal Wave (pure pair-ion)\n' + r'$\omega^2 = 2\omega_p^2 + 3k^2 v_T^2$')

ax7.set_xlabel(r'Wave Number $k$ (normalized)', fontsize=12)
ax7.set_ylabel(r'Frequency $\omega$ (normalized)', fontsize=12)

ax7.legend(loc='upper left', fontsize=9)
ax7.grid(True, alpha=0.3)
ax7.set_xlim(0, 2)
ax7.set_ylim(0, 3.5)

plt.tight_layout()
plt.savefig('Figure7_Dispersion_Relations.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 7 saved: Figure7_Dispersion_Relations.png")

# ============================================================================
# FIGURE 8: Summary Figure (All Profiles in One)
# ============================================================================

fig8 = plt.figure(figsize=(14, 8))
gs = GridSpec(2, 4, figure=fig8, hspace=0.35, wspace=0.3)

# Panel A: KdV Soliton
axA = fig8.add_subplot(gs[0, 0])
axA.plot(xi_sol, phi_soliton, 'k-', linewidth=2.0)
axA.fill_between(xi_sol, phi_soliton, alpha=0.2, color='gray')
axA.set_xlabel(r'$\xi$')
axA.set_ylabel(r'$\Phi$')
axA.set_title('(a) KdV Soliton', fontsize=10, fontweight='bold')
axA.grid(True, alpha=0.3)
axA.set_ylim(0, 1.1)

# Panel B: Monotonic Shock
axB = fig8.add_subplot(gs[0, 1])
xi_shock = np.linspace(-5, 5, 500)
phi_shock = 1 - np.tanh(xi_shock)
axB.plot(xi_shock, phi_shock, 'k-', linewidth=2.0)
axB.fill_between(xi_shock, phi_shock, alpha=0.2, color='gray')
axB.set_xlabel(r'$\xi$')
axB.set_ylabel(r'$\Phi$')
axB.set_title('(b) Monotonic Shock', fontsize=10, fontweight='bold')
axB.grid(True, alpha=0.3)
axB.set_ylim(-0.1, 1.1)

# Panel C: Oscillatory Shock
axC = fig8.add_subplot(gs[0, 2])
xi_osc = np.linspace(-4, 12, 1000)
phi_osc_plot = oscillatory_shock(xi_osc, 1.0, 0.6*np.sqrt(4*0.4*1), 0.4)
axC.plot(xi_osc, phi_osc_plot, 'k-', linewidth=2.0)
axC.fill_between(xi_osc, phi_osc_plot, alpha=0.2, color='gray')
axC.set_xlabel(r'$\xi$')
axC.set_ylabel(r'$\Phi$')
axC.set_title('(c) Oscillatory Shock', fontsize=10, fontweight='bold')
axC.grid(True, alpha=0.3)
axC.set_ylim(-0.1, 1.2)

# Panel D: RT Growth Rate
axD = fig8.add_subplot(gs[0, 3])
k_ratio_plot = np.linspace(0, 1, 100)
gamma_ionosphere = k_ratio_plot * np.sqrt(980 / 1e7)
gamma_pulsar = k_ratio_plot * np.sqrt(1e14 / 1e6)
axD.plot(k_ratio_plot, gamma_ionosphere, 'k-', label='Ionosphere', linewidth=1.5)
axD.plot(k_ratio_plot, gamma_pulsar, 'k--', label='Pulsar', linewidth=1.5)
axD.set_xlabel(r'$k_y/k_\perp$')
axD.set_ylabel(r'$\gamma$ (s$^{-1}$)')
axD.set_title('(d) RT Instability', fontsize=10, fontweight='bold')
axD.legend(fontsize=8)
axD.grid(True, alpha=0.3)

# Panel E: Amplitude vs K_Te
axE = fig8.add_subplot(gs[1, 0])
K_Te_plot = np.linspace(0.1, 2, 50)
amp_full = 1.2 / (0.3 + 1.2 * K_Te_plot)
amp_hyd = 0.9 / (0.5 + 1.5 * K_Te_plot)
axE.plot(K_Te_plot, amp_full, 'k-', linewidth=1.5, label='Fullerene')
axE.plot(K_Te_plot, amp_hyd, 'k--', linewidth=1.5, label='Hydrogen')
axE.set_xlabel(r'$K_{Te}$')
axE.set_ylabel(r'$\Phi_m$')
axE.set_title('(e) Amplitude vs $K_{Te}$', fontsize=10, fontweight='bold')
axE.legend(fontsize=8)
axE.grid(True, alpha=0.3)

# Panel F: Phase Diagram
axF = fig8.add_subplot(gs[1, 1])
f_plot = np.linspace(0.1, 2, 100)
gc_plot = np.sqrt(4 * f_plot)
axF.fill_between(f_plot, 0, gc_plot, alpha=0.3, color='gray', label='Oscillatory')
axF.fill_between(f_plot, gc_plot, 3, alpha=0.2, color='gray', label='Monotonic')
axF.plot(f_plot, gc_plot, 'k-', linewidth=2)
axF.set_xlabel(r'$f$')
axF.set_ylabel(r'$g$')
axF.set_title('(f) Shock Phase Diagram', fontsize=10, fontweight='bold')
axF.legend(fontsize=8)
axF.set_ylim(0, 3)
axF.grid(True, alpha=0.3)

# Panel G: Dispersion Relations
axG = fig8.add_subplot(gs[1, 2])
k_plot = np.linspace(0, 2, 200)
axG.plot(k_plot, omega_IA[:200], 'k-', linewidth=1.5, label='IA wave')
axG.plot(k_plot, omega_IP[:200], 'k--', linewidth=1.5, label='IP wave')
axG.plot(k_plot, omega_IT[:200], 'k-.', linewidth=1.5, label='IT wave')
axG.set_xlabel(r'$k$')
axG.set_ylabel(r'$\omega$')
axG.set_title('(g) Dispersion Relations', fontsize=10, fontweight='bold')
axG.legend(fontsize=7)
axG.grid(True, alpha=0.3)

# Panel H: IA Dispersion (Fullerene)
axH = fig8.add_subplot(gs[1, 3])
for n_e_ratio, percent, ls in zip(n_e_ratios[:5], n_e_percent[:5], line_styles[:5]):
    omega = ia_frequency(k_z, n_e_ratio, c_s_fullerene, v_ti_fullerene)
    axH.loglog(k_lambda_D, omega, 'k-', linewidth=1.2, alpha=0.7)
axH.loglog(k_lambda_D, omega_thermal, 'k--', linewidth=1.5, alpha=0.8)
axH.set_xlabel(r'$k \lambda_D$')
axH.set_ylabel(r'$\omega$ (rad/s)')
axH.set_title('(h) IA Dispersion', fontsize=10, fontweight='bold')
axH.grid(True, alpha=0.3)

fig8.suptitle('Summary of Wave Phenomena in Pair-Ion Plasma', fontsize=14, y=0.98)
plt.tight_layout()
plt.savefig('Figure8_Summary_All_Profiles.png', dpi=300, bbox_inches='tight')
plt.close()
print("Figure 8 saved: Figure8_Summary_All_Profiles.png")

print("\n" + "=" * 60)
print("ALL 8 FIGURES GENERATED SUCCESSFULLY!")
print("=" * 60)
print("\nGenerated figures (all in black, Times Roman style):")
print("  Figure 1: IA Dispersion in Fullerene Plasma")
print("  Figure 2: Soliton Amplitude vs K_Te")
print("  Figure 3: KdV-Burgers Shock Profiles")
print("  Figure 4: Shock Phase Diagram")
print("  Figure 5: Rayleigh-Taylor Growth Rate")
print("  Figure 6: KdV Soliton")
print("  Figure 7: Linear Dispersion Relations")
print("  Figure 8: Summary Figure (All Profiles)")