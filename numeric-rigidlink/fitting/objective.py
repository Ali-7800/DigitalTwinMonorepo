"""Case 12 signed pose objective with a fixed cycle-1 horizontal registration."""

import numpy as np
from rotations import rotate

# Scales are engineering reference errors for this pilot.
SCALES = np.array([0.13, 20.0, 40.0, 30.0])  # relative gap, mm, degrees, mm
WEIGHTS = {1: [0.0, 0.07, 0.05, 0.03], 6: [0.35, 0.20, 0.20, 0.10]}


POSE_CYCLE_WEIGHTS = {1: 0.15, 6: 0.85}
RELEASE_SCALES = np.array([5.0, 10.0])  # mm and degrees for changes in pose
POSE_SCALES = np.array([20.0, 40.0])  # mm, degrees


def orientation_error_deg(target, model):
    # trace(target.T @ model) gives the same shortest angle as 2 acos(|q1.q2|).
    cosine = (np.sum(target * model, axis=(-2, -1)) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def matrices(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return np.stack([rotate(q, e) for e in np.eye(3)], axis=-1)


def angles(axis, direction):
    angle = np.degrees(np.unwrap(np.arctan2(axis[:, :2] @ direction, -axis[:, 2])))
    return angle - angle[0]


class RegisteredFitness:
    def __init__(self, cycles, baseline, tendon):
        self.time = np.concatenate([c.time for c in cycles]) - cycles[0].time[0]
        self.ids = np.concatenate([np.full(len(c.time), c.number) for c in cycles])
        self.force = np.concatenate([c.tensions[:, tendon - 1] for c in cycles])
        pos = np.concatenate([c.position for c in cycles])
        pos = (pos - pos[0]) * 1000
        x, _ = self.traces(baseline)
        xy = x[self.ids == 1, :2]
        u, _, vt = np.linalg.svd(pos[self.ids == 1, :2].T @ xy)
        reg = np.eye(3)
        reg[:2, :2] = (u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt).T
        self.pos = pos @ reg.T
        direction = xy[np.argmax(np.linalg.norm(xy, axis=1))]
        self.direction = direction / np.linalg.norm(direction)
        q = matrices(np.concatenate([c.quaternion for c in cycles]))
        self.orientation = reg @ q @ q[0].T @ reg.T
        self.angle = angles(-self.orientation[:, :, 2], self.direction)

    def pose(self, model):
        t = np.concatenate([c.time for c in model])

        def aligned(field):
            values = np.concatenate([getattr(c, field) for c in model])
            if field == "quaternion":
                values[1:] *= np.cumprod(
                    np.where((values[1:] * values[:-1]).sum(1) < 0, -1, 1)
                )[:, None]
            return np.column_stack([np.interp(self.time, t, v) for v in values.T])

        x = aligned("position")
        return (x - x[0]) * 1000, matrices(aligned("quaternion"))

    def traces(self, model):
        x, rotation = self.pose(model)
        return x, -rotation[:, :, 2]

    def terms(self, model):
        x, axis = self.traces(model)
        angle = angles(axis, self.direction)
        contributions = []
        for cycle, weights in WEIGHTS.items():
            sel = self.ids == cycle
            f = self.force[sel]
            up = np.arange(len(f)) <= f.argmax()
            error = x[sel] - self.pos[sel]

            def phase_mse(v):
                return (v[up].mean() + v[~up].mean()) / 2

            gap = 0.0
            if cycle == 6:
                widths = []
                disp = np.column_stack(
                    [np.linalg.norm(v[sel], axis=1) for v in (self.pos, x)]
                )
                for center in range(3, 22, 2):
                    m = abs(f - center) < 0.5
                    if (m & up).any() and (m & ~up).any():
                        widths.append(disp[m & ~up].mean(0) - disp[m & up].mean(0))
                a, b = np.array(widths).T
                gap = np.mean((a - b) ** 2) / np.mean(a**2)
            end = error[self.time[sel] >= self.time[sel][-1] - 0.5].mean(0)
            contributions.append(
                weights
                * np.array(
                    [
                        gap,
                        phase_mse((error**2).sum(1)),
                        phase_mse((angle[sel] - self.angle[sel]) ** 2),
                        end @ end,
                    ]
                )
                / SCALES**2
            )
        return np.array(contributions)


class ForcePoseFitness(RegisteredFitness):
    """Equal weight per matched force bin and per loading/unloading branch."""

    def terms(self, model):
        x, rotation = self.pose(model)
        pos_sq = np.sum((x - self.pos) ** 2, axis=1)
        rot_sq = orientation_error_deg(self.orientation, rotation) ** 2
        errors = np.column_stack((pos_sq, rot_sq)) / POSE_SCALES**2
        terms = []
        for cycle, weight in getattr(self, "cycle_weights", POSE_CYCLE_WEIGHTS).items():
            sel = self.ids == cycle
            f = self.force[sel]
            loading = np.arange(len(f)) <= f.argmax()
            matched = []
            rotation_down = []
            rotation_up = []
            for center in range(3, 22, 2):
                near = np.abs(f - center) < 0.5
                up, down = near & loading, near & ~loading
                if up.any() and down.any():
                    e = errors[sel]
                    matched.append((e[up].mean(0) + e[down].mean(0)) / 2)
                    if cycle == 1 and getattr(self, "mask_unloading_rotation", False):
                        rotation_up.append(e[up, 1].mean())
                        valid = down & ((f < 5) | (f > 20))
                        if valid.any():
                            rotation_down.append(e[valid, 1].mean())
            if not matched:
                raise ValueError("No paired force bins")
            branch_errors = np.mean(matched, axis=0)
            if rotation_up:
                if not rotation_down:
                    raise ValueError(
                        "No cycle 1 unloading rotation samples outside the mask"
                    )
                branch_errors[1] = (np.mean(rotation_up) + np.mean(rotation_down)) / 2
            terms.append(weight * 0.5 * branch_errors)
        pose_terms = np.array(terms)
        gap_weight = getattr(self, "gap_weight", 0.0)
        if not gap_weight:
            return pose_terms
        widths = []
        sel = self.ids == 6
        f = self.force[sel]
        loading = np.arange(len(f)) <= f.argmax()
        disp = np.column_stack([np.linalg.norm(v[sel], axis=1) for v in (self.pos, x)])
        for center in range(3, 22, 2):
            near = np.abs(f - center) < 0.5
            if (near & loading).any() and (near & ~loading).any():
                widths.append(
                    disp[near & ~loading].mean(0) - disp[near & loading].mean(0)
                )
        measured, predicted = np.array(widths).T
        gap = np.mean((measured - predicted) ** 2) / np.mean(measured**2)
        base = np.r_[
            (1 - gap_weight) * pose_terms.ravel(), gap_weight * gap / SCALES[0] ** 2
        ]
        release_weight = getattr(self, "release_weight", 0.0)
        if not release_weight:
            return base
        motion_error = 0.0
        for cycle, weight in self.cycle_weights.items():
            indices = np.flatnonzero(self.ids == cycle)
            unloading = indices[self.force[indices].argmax() + 1 :]
            anchors = []
            for force in (20.0, 10.0, 5.0):
                near = unloading[np.abs(self.force[unloading] - force) < 0.5]
                if not len(near):
                    raise ValueError(
                        "Missing unloading force bin for relative pose loss"
                    )
                anchors.append(near[len(near) // 2])

            def changes(pos, rot):
                rotations = rot[anchors]
                return np.diff(pos[anchors], axis=0), rotations[1:] @ rotations[
                    :-1
                ].transpose(0, 2, 1)

            measured_dx, measured_dr = changes(self.pos, self.orientation)
            model_dx, model_dr = changes(x, rotation)
            pos_sq = np.sum((model_dx - measured_dx) ** 2, axis=1)
            angle_sq = orientation_error_deg(measured_dr, model_dr) ** 2
            motion_error += weight * np.mean(
                np.column_stack((pos_sq, angle_sq)) / RELEASE_SCALES**2
            )
        terms = np.r_[(1 - release_weight) * base, release_weight * motion_error]
        weight = getattr(self, "shakedown_weight", 0.0)
        if weight:
            ends = [np.flatnonzero(self.ids == cycle)[-1] for cycle in (1, 6)]
            bend = angles(-rotation[:, :, 2], self.direction)
            error = np.diff(bend[ends]) - np.diff(self.angle[ends])
            terms = np.r_[(1 - weight) * terms, weight * (error / 10.0) ** 2]
        return terms


def trajectory_score(parameters, candidate, *, predict, trials, substeps):
    errors = []
    for index, (command, times, tips, duration) in enumerate(trials, 1):
        label = f"{candidate} | trial {index}/{len(trials)}"
        print(f"{label} starting ({duration:.2f} simulated seconds)", flush=True)
        t, pos = predict(parameters, command, duration, substeps, label)
        valid = (t >= times[0]) & (t <= times[-1])
        reference = np.column_stack(
            [np.interp(t[valid], times, axis) for axis in tips.T]
        )
        observed = np.linalg.norm(reference - reference[0], axis=1)
        predicted = np.linalg.norm(pos[valid] - pos[valid][0], axis=1)
        rmse = np.sqrt(np.mean((predicted - observed) ** 2))
        errors.append(rmse if np.isfinite(rmse) else 1e6)
    score = float(np.sqrt(np.mean(np.square(errors))))
    print(f"{candidate} complete | RMSE {score:.6g} m", flush=True)
    return score


def displacement_loss(rows, scales):
    errors = []
    for row in rows:
        peak = int(np.argmax(row[:, 1]))
        error = ((row[:, 4:6] - row[:, 2:4]) / scales) ** 2
        phase_scores = [
            np.mean(phase, axis=0) @ [0.8, 0.2]
            for phase in (error[: peak + 1], error[peak + 1 :])
            if len(phase)
        ]
        errors.append(np.mean(phase_scores))
    return (
        float(np.sqrt(0.5 * errors[0] + 0.5 * np.mean(errors[1:])))
        if len(errors) > 1
        else float(np.sqrt(errors[0]))
    )


# Case 12 diagnostic objective. Force bins use the measured active tendon.
GAP_FORCE_N = np.arange(3.0, 22.0, 2.0)
GAP_HALF_WIDTH_N = 0.5
CYCLE6_WEIGHTS = dict(gap=0.50, last_pose=0.45, first_pose=0.05)


def cycle6_loss(rows, scales):
    row = rows[-1]
    force = row[:, 1]
    before_peak = np.arange(len(force)) <= force.argmax()
    gaps = []
    for center in GAP_FORCE_N:
        selected = np.abs(force - center) < GAP_HALF_WIDTH_N
        loading, unloading = selected & before_peak, selected & ~before_peak
        if loading.any() and unloading.any():
            displacement = row[:, [2, 4]]
            gaps.append(
                displacement[unloading].mean(axis=0)
                - displacement[loading].mean(axis=0)
            )
    if not gaps:
        raise ValueError("No matched-force loading and unloading bins on cycle 6")
    measured, fitted = np.asarray(gaps).T
    gap_error = np.mean((measured - fitted) ** 2) / max(np.mean(measured**2), 1e-9)
    return float(
        np.sqrt(
            CYCLE6_WEIGHTS["gap"] * gap_error
            + CYCLE6_WEIGHTS["last_pose"] * displacement_loss(rows[-1:], scales) ** 2
            + CYCLE6_WEIGHTS["first_pose"] * displacement_loss(rows[:1], scales) ** 2
        )
    )
