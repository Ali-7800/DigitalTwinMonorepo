# CSV contracts

`spirob/data.py` is the source of truth for ordered column names. A `CsvSchema`
validates both header order and row width. Raw experimental records and
normalized simulation records have separate schemas; unit conversion is explicit.

## Raw experimental CSV

`ExperimentRow` has exactly the source CSV's 26 columns, in this order:

```csv
run_id,run_status,cycle,elapsed_s,cycle_elapsed_s,ros_stamp_ns,source_frame,body,x_m,y_m,z_m,qx,qy,qz,qw,active_tendon,control_elapsed_s,active_target,target_unit,active_load_kgf,tendon_1_load_kgf,tendon_2_load_kgf,tendon_3_load_kgf,tendon_4_load_kgf,tendon_5_load_kgf,tendon_6_load_kgf
```

`cycle` and `ros_stamp_ns` are integers. The ROS timestamp never passes through a
floating-point conversion. Identifiers/labels are strings. Other values are
finite floats in the units indicated by their source names. `active_target`
uses `target_unit`. The raw record keeps loads in **kgf**, without clipping,
normalization, row deduplication, or quaternion changes.

`read_experiment_rows()` / `write_experiment_rows()` roundtrip these records.
The historical projection readers (`parse_experiment`, `read_cycle`) retain
their required-column subsets and their original filtering/validation behavior.
They explicitly multiply kgf by 9.80665 to produce normalized N-valued inputs.
This keeps existing input compatibility while providing an exact full-row
schema for new code.

## Normalized cycles

`Cycle` holds a synchronized series, not one raw CSV row. Experimental replay
uses `elapsed_s` and the measured six-channel loads; the Newton cycle-input
reader uses `cycle_elapsed_s` and its historical `arm_base` row selection.
Those time bases and row selections are intentionally preserved.

The output `CYCLE_SCHEMA` is one row per cycle sample:

```csv
cycle,time_s,tendon_1_N,tendon_2_N,tendon_3_N,tendon_4_N,tendon_5_N,tendon_6_N,tip_x_m,tip_y_m,tip_z_m,tip_qx,tip_qy,tip_qz,tip_qw
```

Quaternions use XYZW order. Replay time is relative to the beginning of the run.
Adjacent cycles may share an endpoint; material history is not reset there.

## Newton trajectory CSV

`simulation_schema(tendons, links)` generates exactly the historical layout:

1. `time_s,tip_x_m,tip_y_m,tip_z_m`.
2. `tension_1_N` through `tension_N_N`.
3. `command_1_N` through `command_N_N`.
4. For each zero-based link `00` through `links-1`, fields
   `link_00_x_m,link_00_y_m,link_00_z_m,link_00_qx,link_00_qy,link_00_qz,link_00_qw`.

There are 156 columns for six tendons and 20 links. Diagnostic state columns are
written to separate files, so existing trajectory readers continue to work.

## Joint and branch states

`JOINT_STATE_SCHEMA` has one row per frame and one-based moving joint:

- `time_s,joint`.
- `rotation_x_rad` through `rotation_z_rad`: total local joint rotation.
- `elastic_x_rad` through `elastic_z_rad`: recoverable rotational strain.
- `plastic_reference_qx,qy,qz,qw` with the `plastic_reference_` prefix on each.
- `plastic_x_rad` through `plastic_z_rad`: logarithm of the plastic reference.
- `curvature_x_rad_m` through `curvature_z_rad_m`: recoverable rotation divided
  by mean adjacent measured link length.
- `surface_bending_strain`: effective radius times recoverable bend curvature,
  dimensionless. The video displays this value as a percentage.
- `equilibrium_moment_x_Nm` through `equilibrium_moment_z_Nm`: recoverable
  material moment, including enabled softening/nonlinear elastic response.
- `memory_moment_x_Nm` through `memory_moment_z_Nm`.
- `softening_fraction`: equilibrium bending-stiffness loss.

`BRANCH_STATE_SCHEMA` uses `time_s,joint,branch,moment_x_Nm,moment_y_Nm,moment_z_Nm`.
Branches and joints are one-based in CSV. Array indices in NPZ are zero-based.
The NPZ additionally stores branch internal rotations, yield thresholds,
hardening back-angle, accumulated plastic flow, softening history, stop memory,
all link orientations/endpoints, and supplied tendon loads. Its exact keys are
visible with `numpy.load(path).files`.

Newton rotations use D6 generalized coordinates. The overdamped formulation
uses the SO(3) rotation logarithm. Their corresponding plasticity laws are
distinct. Memory is the stored constitutive state; recording never integrates
another material step. In the overdamped formulation preload-dependent spring
forces, dry friction, stops, contact, gravity, and damping are external to the
reported equilibrium material moment. Yield/friction-history fields that do
not exist in the selected law are zero, and zero-strength branches exert no
moment.

## Force cleaning

The Newton runner rejects measured loads outside its allowed range. Historical
fit/replay workflows clip to [0, 50] N and count or describe that cleanup in the
saved output. The refactor preserves these distinct behaviors; raw schema
reading never clips or converts source values.
