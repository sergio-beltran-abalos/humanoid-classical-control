"""
Hierarchical kinematic control (stack of tasks) solved with HQP (ProxQP).

Adapted from the Task and Controlador classes of notebook 06b-5 (Laikago) and from class
06 (redundant robots, sections 4.3 and 5.3). Changes for the humanoid:
- The feet are flat: the support task fixes position AND orientation (6D per foot).
- The CoM task can control x, y, z (to squat) or only x, y.

For all tasks: e = x - x_d,  de* = xdot_d - K e,  and dq is found so that J dq ≈ de*.
"""
import numpy as np
import pinocchio as pin
import proxsuite

from .config import SOLE_FRAMES


class Task:
    """
    types:
      "soporte"     fixed stance feet, 6D per foot         J: (6r x nv)
      "com"         CoM along the given axes (e.g. "xyz")  J: (len(ejes) x nv)
      "orientacion" orientation of a frame                 J: (3 x nv)
      "pie"         6D pose of a foot in the air           J: (6 x nv)
      "posicion"    3D position of a frame (e.g. swing foot) J: (3 x nv)
      "postura"     joint angles                           J: (na x nv)
                    (or only the given `articulaciones`: J (k x nv), e.g. to lock arms
                    and waist while carrying a box)
      "posiciones"  3D position of several frames at the same level (e.g. both palms, so
                    that no hand has priority)             J: (3k x nv)
      "orientaciones" orientation of several frames at the same level J: (3k x nv)
      "momento"     centroidal angular momentum L = A_L dq -> 0, weighted with w and
                    stacked at the same level with the posture of the joints
                    `articulaciones` (arms and waist):
                        [w A_L; S_arms] dq = [0; -K (q_arms - q_ref)]
                    L = 0 alone is not enough: angular momentum is not integrable and
                    the arms would drift to their limits; the posture brings them back.
                                                           J: (3 + k x nv)
    """

    def __init__(self, nombre, tipo, gain, frame=None, ejes="xyz", frames=None, peso=1.0,
                 articulaciones=None):
        self.peso = peso                                     # "momento" task
        self.articulaciones = (np.asarray(articulaciones, int) if articulaciones is not None
                               else np.zeros(0, int))
        self.nombre = nombre
        self.tipo = tipo
        self.gain = gain
        self.frame = frame
        self.frames = list(frames) if frames is not None else None   # multiple tasks
        self.ejes = [{"x": 0, "y": 1, "z": 2}[e] for e in ejes]
        self.pies = []
        self.target = None
        self.target_dot = None

    # -------------------------------------------------------- references
    def set_reference(self, target, target_dot=None):
        """
        target: vector (com, postura), matrix R (orientacion) or (pos, R) (pie).
        target_dot: desired task velocity (zero by default).
        """
        if self.tipo == "pie":
            self.target = (np.asarray(target[0], float).copy(),
                           np.asarray(target[1], float).copy())
            n = 6
        else:
            self.target = np.asarray(target, dtype=float).copy()
            if self.tipo == "orientacion":
                n = 3
            elif self.tipo == "orientaciones":
                n = 3 * len(self.frames)
            else:
                n = self.target.size
        self.target_dot = np.zeros(n) if target_dot is None else np.asarray(target_dot, float)
        return self

    def set_support(self, pies, poses_pies):
        """Stance feet and their fixed desired pose: poses_pies = {"L": (pos, R), ...}."""
        self.pies = list(pies)
        self.target = {pie: (np.asarray(poses_pies[pie][0]).copy(),
                             np.asarray(poses_pies[pie][1]).copy()) for pie in self.pies}
        self.target_dot = np.zeros(6 * len(self.pies))
        return self

    # -------------------------------------------------------- error and Jacobian
    @staticmethod
    def _error_pose(pos, R, pos_d, R_d):
        return np.r_[pos - pos_d, pin.log3(R @ R_d.T)]

    def error(self, kin):
        if self.tipo == "soporte":
            return np.concatenate([self._error_pose(*kin.pose(SOLE_FRAMES[pie]),
                                                    *self.target[pie]) for pie in self.pies])
        if self.tipo == "com":
            return kin.com()[0][self.ejes] - self.target
        if self.tipo == "orientacion":
            return pin.log3(kin.pose(self.frame)[1] @ self.target.T)
        if self.tipo == "pie":
            return self._error_pose(*kin.pose(self.frame), *self.target)
        if self.tipo == "posicion":
            return kin.pose(self.frame)[0] - self.target
        if self.tipo == "postura":
            if self.articulaciones.size:
                return kin.qa[self.articulaciones] - self.target
            return kin.qa - self.target
        if self.tipo == "posiciones":
            return np.concatenate([kin.pose(f)[0] for f in self.frames]) - self.target.ravel()
        if self.tipo == "orientaciones":
            return np.concatenate([pin.log3(kin.pose(f)[1] @ Rd.T)
                                   for f, Rd in zip(self.frames, self.target)])
        if self.tipo == "momento":       # momentum rows: no position error
            return np.r_[np.zeros(3), kin.qa[self.articulaciones] - self.target]
        raise ValueError("Unknown task type: " + self.tipo)

    def jacobian(self, kin):
        if self.tipo == "momento":
            na = len(kin.qa)
            S = np.zeros((len(self.articulaciones), kin.nv))
            S[np.arange(len(self.articulaciones)), kin.nv - na + self.articulaciones] = 1.0
            return np.vstack([self.peso * kin.momento_angular(), S])
        if self.tipo == "soporte":
            return np.vstack([kin.jacobian(SOLE_FRAMES[pie]) for pie in self.pies])
        if self.tipo == "com":
            return kin.com()[1][self.ejes, :]
        if self.tipo == "orientacion":
            return kin.jacobian(self.frame)[3:6, :]
        if self.tipo == "pie":
            return kin.jacobian(self.frame)
        if self.tipo == "posicion":
            return kin.jacobian(self.frame)[:3, :]
        if self.tipo == "postura":
            na = len(kin.qa)
            if self.articulaciones.size:
                S = np.zeros((len(self.articulaciones), kin.nv))
                S[np.arange(len(self.articulaciones)), kin.nv - na + self.articulaciones] = 1.0
                return S
            return np.hstack([np.zeros((na, kin.nv - na)), np.eye(na)])
        if self.tipo == "posiciones":
            return np.vstack([kin.jacobian(f)[:3, :] for f in self.frames])
        if self.tipo == "orientaciones":
            return np.vstack([kin.jacobian(f)[3:6, :] for f in self.frames])
        raise ValueError("Unknown task type: " + self.tipo)

    def desired_velocity(self, kin):
        if self.tipo == "momento":
            return -self.gain * self.error(kin)        # [0 (L = 0); -K e_postura]
        return self.target_dot - self.gain * self.error(kin)


class Controlador:
    """
    Stack of tasks sorted by priority (the first is the most important).
    Level i solves, with z = [w_i; dq]:
        min 1/2 ||w_i||^2 + eps/2 ||dq||^2
        s.t. J_i dq + w_i = de_i*,   J_j dq = de_j* - w_j*  (j < i),   bounds on dq
    """

    def __init__(self, nv, dt=0.01, reg_dq=1e-8, tol=1e-9, big=1e6):
        self.nv, self.dt = nv, dt
        self.reg_dq, self.tol, self.big = reg_dq, tol, big
        self.tasks = []
        self.q_min = self.q_max = self.dq_max = None
        self.report = {}

    def add_task(self, task, index=None):
        if any(t.nombre == task.nombre for t in self.tasks):
            raise ValueError("Task already exists: " + task.nombre)
        self.tasks.insert(len(self.tasks) if index is None else index, task)

    def remove_task(self, nombre):
        self.tasks = [t for t in self.tasks if t.nombre != nombre]

    def add_limits(self, q_min, q_max, dq_max=None, margen=0.02):
        """Joint bounds (with a small safety margin) and speed bounds."""
        self.q_min = np.asarray(q_min, float) + margen
        self.q_max = np.asarray(q_max, float) - margen
        self.dq_max = None if dq_max is None else np.asarray(dq_max, float)

    def task_names(self):
        return [t.nombre for t in self.tasks]

    def get_control(self, kin):
        if not self.tasks:
            return np.zeros(self.nv)
        if self.q_min is None:
            raise RuntimeError("Set the limits first with add_limits()")

        qa = kin.qa
        na = len(qa)
        nb = self.nv - na                                  # 6 of the floating base
        dq_lo = (self.q_min - qa) / self.dt
        dq_hi = (self.q_max - qa) / self.dt
        if self.dq_max is not None:
            dq_lo = np.maximum(dq_lo, -self.dq_max)
            dq_hi = np.minimum(dq_hi, self.dq_max)
        dq_hi = np.maximum(dq_hi, dq_lo)                   # in case qa leaves the margin
        l_dq = np.r_[np.full(nb, -self.big), dq_lo]
        u_dq = np.r_[np.full(nb, self.big), dq_hi]

        A_locked = np.zeros((0, self.nv))
        b_locked = np.zeros(0)
        self.report = {}
        dq = np.zeros(self.nv)

        for level, task in enumerate(self.tasks, start=1):
            J = task.jacobian(kin)
            de = task.desired_velocity(kin)
            m = J.shape[0]
            nz = m + self.nv

            H = np.zeros((nz, nz))
            H[:m, :m] = np.eye(m)
            H[m:, m:] = self.reg_dq * np.eye(self.nv)
            g = np.zeros(nz)
            Aeq = np.vstack([np.hstack([np.eye(m), J]),
                             np.hstack([np.zeros((A_locked.shape[0], m)), A_locked])])
            beq = np.r_[de, b_locked]
            l_box = np.r_[np.full(m, -self.big), l_dq]
            u_box = np.r_[np.full(m, self.big), u_dq]

            # If the solver reports the problem as infeasible (it happens with almost dependent
            # rows of the locked tasks, although in theory the previous dq is always feasible)
            # it is solved again with a looser tolerance.
            for tol in (self.tol, 1e-6):
                qp = proxsuite.proxqp.dense.QP(nz, Aeq.shape[0], 0, True)
                qp.settings.eps_abs = tol
                qp.settings.eps_rel = 0.0
                qp.settings.verbose = False
                if tol != self.tol:          # retry: without the infeasibility detector
                    qp.settings.eps_primal_inf = 1e-14
                    qp.settings.max_iter = 10000
                qp.init(H, g, Aeq, beq, None, None, None, l_box, u_box)
                qp.solve()
                status = str(qp.results.info.status)
                if "SOLVED" in status.upper():
                    break

            if "SOLVED" not in status.upper():
                if level == 1:
                    raise RuntimeError(f"HQP level {level} ({task.nombre}): {status}")
                # Numerical failure at a lower level: the solution of the higher levels
                # (the most important ones) is kept and the loop ends.
                self.fallos = getattr(self, "fallos", 0) + 1
                self.fallos_por_tarea = getattr(self, "fallos_por_tarea", {})
                clave = f"{task.nombre} ({status.split('.')[-1]})"
                self.fallos_por_tarea[clave] = self.fallos_por_tarea.get(clave, 0) + 1
                self.report[task.nombre] = {
                    "nivel": level, "error": task.error(kin), "J": J, "de": de,
                    "w": de - J @ dq, "norma_w": float(np.linalg.norm(de - J @ dq)),
                    "iteraciones": int(qp.results.info.iter), "status": status}
                break
            sol = np.asarray(qp.results.x).copy()
            w_star, dq = sol[:m], sol[m:]
            # The solver meets the bounds only up to its tolerance; dq is projected inside
            # them so that the next lock J dq is exactly feasible.
            dq = np.clip(dq, l_dq, u_dq)
            w_star = de - J @ dq

            # Lock what was achieved: J dq = de - w*. J @ dq is used (equal in theory)
            # because dq already meets the bounds; the next level is then always feasible
            # even if the solver has a small numerical error.
            A_locked = np.vstack([A_locked, J])
            b_locked = np.r_[b_locked, J @ dq]
            self.report[task.nombre] = {
                "nivel": level, "error": task.error(kin), "J": J, "de": de,
                "w": w_star, "norma_w": float(np.linalg.norm(w_star)),
                "iteraciones": int(qp.results.info.iter), "status": status}

        # Tasks that were not solved (because of an earlier numerical failure)
        for task in self.tasks:
            if task.nombre not in self.report:
                J, de = task.jacobian(kin), task.desired_velocity(kin)
                self.report[task.nombre] = {
                    "nivel": None, "error": task.error(kin), "J": J, "de": de,
                    "w": de - J @ dq, "norma_w": float(np.linalg.norm(de - J @ dq)),
                    "iteraciones": 0, "status": "OMITIDA"}

        for res in self.report.values():
            res["lock_error"] = float(np.linalg.norm(res["J"] @ dq - (res["de"] - res["w"])))
        return dq


def interpolate_vec(x0, x1, s, duration):
    """Quintic interpolation (zero velocity and acceleration at both ends)."""
    s = float(np.clip(s, 0.0, 1.0))
    h = 10 * s**3 - 15 * s**4 + 6 * s**5
    dh = 30 * s**2 - 60 * s**3 + 30 * s**4
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    return x0 + h * (x1 - x0), (dh / duration) * (x1 - x0)
