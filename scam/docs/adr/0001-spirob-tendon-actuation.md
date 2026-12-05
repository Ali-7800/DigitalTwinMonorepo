# ADR 0001: Provisional tendon actuation for the tapered SpiRob

- **Status:** Proposed
- **Date:** 2026-08-19
- **Owners:** SpiRob proprioception study
- **Scope:** Simulation actuation and the numerical-paper pipeline

## Context

The physical SpiRob is a tapered, cable-driven soft arm. A tendon is pulled from
the base, passes through the body, and is attached at the tip. The present
repository needs an actuation model before the exact hardware transmission,
guide geometry, motor control mode, friction, and cable compliance have been
measured.

The supplied rod allocation code represents the straight reference arm with
nonuniform element lengths and radii derived from a discretized logarithmic
spiral. For candidate angles

\[
\theta_k=k\Delta\theta,\qquad \Delta\theta=30^\circ,\qquad k=0,\ldots,24,
\]

the inner and central spiral radii are

\[
\rho(\theta)=a\exp(b\theta),\qquad
\rho_c(\theta)=\tfrac12\left[\rho(\theta)+\rho(\theta+2\pi)\right],
\]

with current defaults \(a=0.016700421\) and \(b=0.092864105\). Chord lengths
of the central spiral and distances between corresponding central/inner chord
vectors are reversed to obtain base-to-tip rest lengths and raw radii. The
radii are then scaled so that the first selected element has the requested base
radius. The resulting Cosserat rod is straight at rest but has the nonuniform
length, area, inertia, stiffness, and mass implied by this taper.

Two implementation details in the supplied allocator need later alignment: it
constructs 24 candidates regardless of `n_elements`, and its `taper_angle_in_deg`
and `theta_max` arguments are currently unused.

## Decision

Version 1 will model each tendon as a **massless, inextensible, frictionless,
taut polyline** routed through guide points fixed to material stations of the
rod and anchored at the tip. The base actuator commands a nonnegative scalar
tension. After a smooth startup ramp, that tension is constant in time and,
because friction is neglected, constant along the cable.

```mermaid
flowchart LR
    M[Base motor / load cell] -->|pull; commanded tension T_i| G0((base guide))
    G0 --- G1((body guide))
    G1 --- G2((body guide))
    G2 --- A((tip anchor))
    A -->|tip force and offset moment| R[Tapered Cosserat rod]
    G1 -->|direction-change force| R
    G2 -->|direction-change force| R
```

```text
side view (one tendon; dimensions not to scale)

  fixed base                                                free tip
  ||  motor pulls  <--- T                                   anchor
  ||      o-----------o--------------o------------------------●
  ||      ^ base      ^ guide        ^ guide                  ^
  ||      |           |              |                        |
  ||======|===========|==============|========================|  tapered arm
          r_i(s) is fixed in each local material cross-section
```

Let rod material station \(j\) have centerline position \(\mathbf{x}_j\),
director matrix \(\mathbf{R}_j\), and tendon offset \(\mathbf{r}_{i,j}\) in
the local material frame. Tendon guide positions are

\[
\mathbf{g}_{i,j}=\mathbf{x}_j+\mathbf{R}_j\mathbf{r}_{i,j}.
\]

For consecutive guides, define

\[
\boldsymbol{\ell}_{i,j}=\mathbf{g}_{i,j+1}-\mathbf{g}_{i,j},\qquad
\widehat{\boldsymbol{\ell}}_{i,j}=
\frac{\boldsymbol{\ell}_{i,j}}{\|\boldsymbol{\ell}_{i,j}\|},
\]

and cable length

\[
L_i(\mathbf{q})=\sum_j \|\boldsymbol{\ell}_{i,j}\|.
\]

The generalized tendon load is defined by virtual work,

\[
\mathbf{Q}_i(\mathbf{q},t)=-T_i(t)\frac{\partial L_i}{\partial\mathbf{q}}.
\]

An equivalent nodal construction applies the direction-change force

\[
\mathbf{f}_{i,j}=T_i
\left(\widehat{\boldsymbol{\ell}}_{i,j}-
      \widehat{\boldsymbol{\ell}}_{i,j-1}\right)
\]

at each interior guide, with the corresponding moment
\(\boldsymbol{\tau}_{i,j}=(\mathbf{R}_j\mathbf{r}_{i,j})\times
\mathbf{f}_{i,j}\). At the tip, the anchor receives
\(-T_i\widehat{\boldsymbol{\ell}}_{i,J-1}\) and its offset moment. The equal
and opposite base reaction is absorbed by the base clamp and is not added to a
free degree of freedom.

To avoid an impulsive initial load,

\[
T_i(t)=T_{i,\mathrm{cmd}}\,
\begin{cases}
3\eta^2-2\eta^3, & \eta=t/t_{\mathrm{ramp}}<1,\\
1, & \eta\ge 1,
\end{cases}
\qquad T_{i,\mathrm{cmd}}\ge0.
\]

Each cable may have its own material-frame offset and tip anchor. The model does
not commit to one, two, or three tendons; cable count and offsets belong in a
hardware-specific configuration.

## Why this decision

This construction matches the known physical facts—base pulling and tip
attachment—without reducing the tendon to an arbitrary tip wrench. It also
captures distributed forces wherever the routed cable changes direction. The
virtual-work form provides a concise reference against which an implementation
can be tested, and constant tension corresponds directly to a proximal load-cell
measurement.

## Consequences

- Simulated tendon load is physically interpretable and can be exposed as the S4
  sensor channel in the paper pipeline.
- A centered cable with no direction change produces primarily an axial tip load;
  bending requires an offset route/anchor or guide-induced direction changes.
- The guide layout materially changes the deformation and must be calibrated
  before quantitative sim-to-real claims.
- The model assumes the cable remains taut. It cannot represent slack, hysteresis,
  frictional tension loss, sheath effects, or motor backlash.
- Constant-tension actuation is not the same as constant cable displacement. The
  recorded hardware command mode must be stated in every dataset manifest.

## Verification

The implementation will be accepted when it passes the following tests:

1. Rigid translation and rotation of the entire arm leave cable length and
   internal generalized work invariant.
2. Finite-difference derivatives of cable length agree with the assembled forces
   and moments through \(\delta W=-T_i\,\delta L_i\).
3. With a straight centered route, interior guide forces cancel and only endpoint
   axial forces remain.
4. With an offset route, the tip moment equals
   \(\mathbf{r}_{i,J}\times\mathbf{f}_{i,J}\).
5. The total tendon force plus the clamped-base reaction is zero for a static
   cable.
6. The ramp is continuous, monotone, and reaches the commanded tension exactly.

## Alignment questions for the next hardware discussion

1. Is the motor controlled in tension, displacement, velocity, or position?
2. How many cables are installed, and what are their guide-hole and tip-anchor
   offsets in each cross-section?
3. Does the load cell measure each cable independently, and where is it located
   relative to frictional guides or spools?
4. Are cables routed through open holes, low-friction liners, sheaths, or pulleys?
5. What slack, preload, backlash, and cable stiffness are observed?
6. Is the base fully clamped, and is the first free guide coincident with the
   clamp frame?
7. Should the simulator reproduce the printed hexagonal body or retain the
   circular equivalent-section approximation in the supplied allocator?

## Deferred alternatives

- **Displacement-controlled elastic tendon:**
  \(T_i=k_i[L_i-L_{i,\mathrm{cmd}}]_+ + c_i[\dot L_i-\dot
  L_{i,\mathrm{cmd}}]_+\).
- **Frictional routing:** segment-dependent tension using measured capstan or
  guide-loss parameters.
- **Lumped tip wrench:** useful only as a diagnostic baseline because it omits
  distributed guide forces.
- **Full tendon/solid contact:** reserved for cases where cable-body interaction,
  slack, or migration dominates the measured response.

