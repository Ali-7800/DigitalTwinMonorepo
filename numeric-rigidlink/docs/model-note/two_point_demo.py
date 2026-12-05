"""Two-point hinge demonstration. Run with Python, NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# SI units. Illustrative values for a single hinge, independent of the CMA fit.
LENGTH = 0.10
LEVER = 0.01
K = 0.30                 # equilibrium stiffness, N m/rad
BRANCH_K = np.array([0.14, 0.22])
TAU = np.array([0.3, 2.0])
YIELD = np.deg2rad(13)
FLOW_RATE = 0.09         # 1/s, linear overstress
FOLD = np.deg2rad(27)
STOP_K = 1.2
STATIC_GAIN = 0.16       # static torque / applied torque at positive tension
SLIDING_RATIO = 0.85
DT = 0.01
PEAK_FORCE = 23.0
CYCLE_TIME = 8.0
FINAL_REST = 25.0
NAMES = ['Elastic', '+ Two Maxwell branches', '+ Plastic flow', '+ Fold resistance', '+ Breakaway']
OUT = Path(__file__).resolve().parent


def simulate(stage, dt=DT):
    time = np.arange(round((CYCLE_TIME+FINAL_REST)/dt)+1)*dt
    phase = np.minimum(time/CYCLE_TIME, 1.)
    force = PEAK_FORCE*np.sin(np.pi*phase)**2
    force[time >= CYCLE_TIME] = 0.
    angle = np.zeros_like(time)
    plastic = np.zeros_like(time)
    z = np.zeros(2)
    previous_slip = 0
    kb = BRANCH_K if stage >= 1 else np.zeros(2)
    decay = np.exp(-dt/TAU)
    gain = -np.expm1(-dt/TAU)/(dt/TAU)
    tangent = K + kb @ gain
    for i in range(1, len(time)):
        old = angle[i-1]
        e = old - plastic[i-1]
        dp = 0.
        if stage >= 2:
            dp = -np.expm1(-FLOW_RATE*dt)*np.sign(e)*max(abs(e)-YIELD, 0)
        plastic[i] = plastic[i-1] + dp
        # Trial internal moment at the previous angle after memory relaxation.
        internal = K*(e-dp) + kb @ (decay*z-gain*dp)
        stop = STOP_K if stage >= 3 else 0.
        residual = LEVER*force[i] - internal - stop*max(old-FOLD, 0)
        threshold = STATIC_GAIN*LEVER*force[i] if stage >= 4 else 0.
        if previous_slip*residual > 0:
            threshold *= SLIDING_RATIO
        effective = np.sign(residual)*max(abs(residual)-threshold, 0)
        previous_slip = np.sign(effective)
        # Invert the continuous piecewise-linear restoring law, including
        # crossings into or out of the positive-angle fold stop.
        rhs = tangent*old + stop*max(old-FOLD, 0) + effective
        angle[i] = rhs/tangent
        if angle[i] > FOLD:
            angle[i] = (rhs+stop*FOLD)/(tangent+stop)
        z = decay*z + gain*(angle[i]-old-dp)
    return time, force, angle, plastic


def main():
    fig, axes = plt.subplots(3, 2, figsize=(9, 10), layout='constrained')
    teal, rust = '#007773', '#ac4821'
    titles = ['Elastic spring', 'Two Maxwell branches', 'Plastic flow',
              'Fold resistance', 'Breakaway']
    previous = None
    for stage, (name, ax) in enumerate(zip(titles, axes.flat[1:])):
        t, f, q, _ = simulate(stage)
        deg = np.rad2deg(q)
        loading = t <= CYCLE_TIME/2
        unloading = (t >= CYCLE_TIME/2) & (t <= CYCLE_TIME)
        cycle = t <= CYCLE_TIME
        if previous is not None:
            ax.plot(f[cycle], previous[cycle], '--', lw=1.4, color='.65')
        ax.plot(f[loading], deg[loading], color=teal, lw=2.4)
        ax.plot(f[unloading], deg[unloading], color=rust, lw=2.2,
                linestyle='--' if stage == 0 else '-')
        for when, color in [(1.9, teal), (5.9, rust)]:
            i = np.searchsorted(t, when)
            ax.annotate('', (f[i+5], deg[i+5]), (f[i-5], deg[i-5]),
                        arrowprops=dict(arrowstyle='-|>', color=color, mutation_scale=14))
        ax.scatter(0, deg[-1], marker='D', color='#252525', s=24, zorder=4)
        flat = unloading & (np.abs(np.gradient(deg, t)) < 1e-7)
        captions = ['Loading and unloading coincide.',
                    'Memory separates the two paths.',
                    f'Permanent set after rest: {deg[-1]:.1f}°.',
                    f'Peak bend: {previous.max() if previous is not None else 0:.0f}° → {deg.max():.0f}°.',
                    f'Hinge sticks for {flat.sum()*DT:.1f} s during unloading.']
        ax.set_title(name, loc='left', weight='bold')
        ax.text(.03,.95,captions[stage], transform=ax.transAxes, va='top', fontsize=9)
        ax.set(xlim=(-1,25), ylim=(-2,51), xlabel='Tendon tension (N)', ylabel='Hinge angle (°)')
        previous = deg
    ax = axes.flat[0]
    ax.plot(t[loading], f[loading], color=teal, lw=2.5)
    ax.plot(t[unloading], f[unloading], color=rust, lw=2.5)
    ax.set(xlim=(0,8), ylim=(0,26), xlabel='Time (s)', ylabel='Tendon tension (N)')
    ax.set_title('One smooth pull and release', loc='left', weight='bold')
    ax.text(.05,.87,'Load',color=teal,transform=ax.transAxes)
    ax.text(.78,.87,'Unload',color=rust,transform=ax.transAxes)
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.17)
    fig.suptitle('How one hinge develops hysteresis', fontsize=19, weight='bold')
    fig.supxlabel('Gray dashed: preceding model     ◆  Angle after 25 s at zero force', fontsize=10)
    fig.savefig(OUT/'two-point-effects.png', dpi=160)
    fig.savefig(OUT/'two-point-effects.pdf')


if __name__ == '__main__':
    main()
