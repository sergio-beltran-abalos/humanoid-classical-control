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

    def __init__(
        self, nombre, tipo, gain, frame=None, ejes="xyz", frames=None, peso=1.0, articulaciones=None
    ):
        self.peso = peso  # "momento" task
        self.articulaciones = (
            np.asarray(articulaciones, int) if articulaciones is not None else np.zeros(0, int)
        )
        self.nombre = nombre
        self.tipo = tipo
        self.gain = gain
        self.frame = frame
        self.frames = list(frames) if frames is not None else None  # multiple tasks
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
            self.target = (np.asarray(target[0], float).copy(), np.asarray(target[1], float).copy())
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
        self.target = {
            pie: (np.asarray(poses_pies[pie][0]).copy(), np.asarray(poses_pies[pie][1]).copy())
            for pie in self.pies
        }
        self.target_dot = np.zeros(6 * len(self.pies))
        return self

    # -------------------------------------------------------- error and Jacobian
    @staticmethod
    def _error_pose(pos, R, pos_d, R_d):
        return np.r_[pos - pos_d, pin.log3(R @ R_d.T)]

    def error(self, kin):
        if self.tipo == "soporte":
            return np.concatenate(
                [
                    self._error_pose(*kin.pose(SOLE_FRAMES[pie]), *self.target[pie])
                    for pie in self.pies
                ]
            )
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
            return np.concatenate(
                [pin.log3(kin.pose(f)[1] @ Rd.T) for f, Rd in zip(self.frames, self.target)]
            )
        if self.tipo == "momento":  # momentum rows: no position error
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
            return -self.gain * self.error(kin)  # [0 (L = 0); -K e_postura]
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
        self.indices_fijos = np.zeros(0, dtype=int)

    def add_task(self, task, index=None):
        if any(t.nombre == task.nombre for t in self.tasks):
            raise ValueError("Task already exists: " + task.nombre)
        self.tasks.insert(len(self.tasks) if index is None else index, task)

    def remove_task(self, nombre):
        self.tasks = [t for t in self.tasks if t.nombre != nombre]

    def add_limits(self, q_min, q_max, dq_max=None, margen=0.02):
        """Joint bounds (with a small safety margin) and speed bounds."""
        if not np.isfinite(self.dt) or self.dt <= 0 or margen < 0:
            raise ValueError("dt must be positive and the margin non-negative")
        self.q_min = np.asarray(q_min, float) + margen
        self.q_max = np.asarray(q_max, float) - margen
        self.dq_max = None if dq_max is None else np.asarray(dq_max, float)
        if (
            self.q_min.shape != self.q_max.shape
            or not np.all(np.isfinite(self.q_min))
            or not np.all(np.isfinite(self.q_max))
            or np.any(self.q_min >= self.q_max)
        ):
            raise ValueError("Invalid joint limits")
        if self.dq_max is not None and (
            self.dq_max.shape != self.q_min.shape
            or not np.all(np.isfinite(self.dq_max))
            or np.any(self.dq_max <= 0)
        ):
            raise ValueError("dq_max must be finite, positive and have one value per joint")

    def task_names(self):
        return [t.nombre for t in self.tasks]

    def get_control(self, kin, qa_referencia=None):
        if not self.tasks:
            return np.zeros(self.nv)
        if self.q_min is None:
            raise RuntimeError("Set the limits first with add_limits()")

        qa = np.asarray(kin.qa, float)
        if qa.shape != self.q_min.shape or not np.all(np.isfinite(qa)):
            raise ValueError("Invalid joint state")
        na = len(qa)
        nb = self.nv - na  # 6 of the floating base
        dq_lo = (self.q_min - qa) / self.dt
        dq_hi = (self.q_max - qa) / self.dt
        if self.dq_max is not None:
            # If the joint is already outside the limit, it returns inwards without exceeding its
            # maximum speed; it can take several steps.
            dq_lo = np.clip(dq_lo, -self.dq_max, self.dq_max)
            dq_hi = np.clip(dq_hi, -self.dq_max, self.dq_max)
        if qa_referencia is not None:
            # Both the measured angle and the reference sent to the servo are protected.
            qr = np.asarray(qa_referencia, float)
            if qr.shape != qa.shape or not np.all(np.isfinite(qr)):
                raise ValueError('Invalid integrated reference')
            dq_lo = np.maximum(dq_lo, (self.q_min - qr) / self.dt)
            dq_hi = np.minimum(dq_hi, (self.q_max - qr) / self.dt)
            if np.any(dq_lo > dq_hi + 1e-12):
                raise RuntimeError('State and reference do not allow a common recovery')
        self.recuperando_limites = bool(np.any(qa < self.q_min) or np.any(qa > self.q_max))
        l_dq = np.r_[np.full(nb, -self.big), dq_lo]
        u_dq = np.r_[np.full(nb, self.big), dq_hi]
        if np.any(l_dq[self.indices_fijos] > 1e-8) or np.any(u_dq[self.indices_fijos] < -1e-8):
            raise ValueError('A fixed velocity cannot recover the joint limits')

        # dq = dq_previous + Z y, with Z a basis of the null space of the previous tasks (SVD;
        # Escande et al., 2014). With y = 0, what is already solved is kept.
        libres_iniciales = np.ones(self.nv, dtype=bool)
        libres_iniciales[self.indices_fijos] = False
        Z = np.eye(self.nv)[:, libres_iniciales]
        self.report = {}
        dq = np.zeros(self.nv)

        for level, task in enumerate(self.tasks, start=1):
            J = task.jacobian(kin)
            de = task.desired_velocity(kin)
            if (
                J.ndim != 2
                or J.shape[1] != self.nv
                or de.shape != (J.shape[0],)
                or not np.all(np.isfinite(J))
                or not np.all(np.isfinite(de))
            ):
                raise ValueError('Invalid task/Jacobian: ' + task.nombre)
            JZ = J @ Z
            libres = Z.shape[1]
            iteraciones = 0
            status = 'SOLVED_SIN_GRADOS_LIBRES'
            candidato = dq.copy()
            if libres:
                H = JZ.T @ JZ + self.reg_dq * np.eye(libres)
                g = JZ.T @ (J @ dq - de) + self.reg_dq * (Z.T @ dq)
                moviles = np.linalg.norm(Z, axis=1) > 1e-12
                # Tolerance of 1e-9 rad/s; the zero rows of Z are dropped.
                inferior = (np.minimum(l_dq - dq, -1e-9) if level > 1 else l_dq - dq)[moviles]
                superior = (np.maximum(u_dq - dq, 1e-9) if level > 1 else u_dq - dq)[moviles]
                for tol in (self.tol, 1e-7):
                    qp = proxsuite.proxqp.dense.QP(libres, 0, int(moviles.sum()))
                    qp.settings.eps_abs = tol
                    qp.settings.eps_rel = 0.0
                    qp.settings.max_iter = 10000
                    # ProxQP can report a feasible problem as infeasible; the solution is checked.
                    qp.settings.eps_primal_inf = 1e-14
                    qp.init(H, g, None, None, Z[moviles], inferior, superior)
                    qp.solve()
                    status = str(qp.results.info.status)
                    iteraciones = int(qp.results.info.iter)
                    y = np.asarray(qp.results.x).copy()
                    candidato = dq + Z @ y
                    viol = max(0.0, np.max(l_dq - candidato), np.max(candidato - u_dq))
                    if 'SOLVED' in status and np.all(np.isfinite(candidato)) and viol <= 5e-7:
                        break
                else:
                    # If ProxQP fails, another solver is used for the same QP and the KKT conditions are checked.
                    from scipy.optimize import minimize, LinearConstraint, nnls

                    C = Z[moviles]
                    alt = minimize(
                        lambda y: 0.5 * y @ H @ y + g @ y,
                        np.zeros(libres),
                        jac=lambda y: H @ y + g,
                        method='SLSQP',
                        constraints=[LinearConstraint(C, inferior, superior)],
                        options=dict(ftol=1e-10, maxiter=300),
                    )
                    y = alt.x
                    v = C @ y
                    candidato = dq + Z @ y
                    ok = np.all(np.isfinite(y))
                    if ok:
                        su = superior - v
                        sl = v - inferior
                        arriba = su < 1e-7
                        abajo = sl < 1e-7
                        N = np.vstack([C[arriba], -C[abajo]])
                        grad = H @ y + g
                        lam = nnls(N.T, -grad, maxiter=10000)[0] if len(N) else np.zeros(0)
                        dual = np.max(np.abs(grad + N.T @ lam))
                        comp = np.max(np.abs(lam * np.r_[su[arriba], sl[abajo]]), initial=0.0)
                        primal = max(0.0, np.max(inferior - v), np.max(v - superior))
                        ok = (
                            primal <= 5e-7
                            and dual <= 1e-6 * (1 + np.max(abs(g)))
                            and comp <= 1e-6 * (1 + abs(0.5 * y @ H @ y + g @ y))
                        )
                    if ok:
                        status = 'SOLVED_SLSQP_KKT'
                        iteraciones += int(alt.nit)
                        self.respaldos_numericos = getattr(self, 'respaldos_numericos', 0) + 1
                    else:
                        status += '; COTAS_O_ESTADO_INVALIDO'
            if (
                'SOLVED' not in status.upper()
                or 'INVALIDO' in status
                or not np.all(np.isfinite(candidato))
            ):
                if level == 1:
                    raise RuntimeError(f"HQP level {level} ({task.nombre}): {status}")
                # Numerical failure at a lower level: the solution of the higher levels
                # (the most important ones) is kept and the loop ends.
                self.fallos = getattr(self, "fallos", 0) + 1
                if not hasattr(self, 'primer_fallo'):
                    self.primer_fallo = dict(
                        H=H,
                        g=g,
                        C=Z[moviles],
                        lo=inferior,
                        hi=superior,
                        dq_anterior=dq.copy(),
                        tarea=np.array(task.nombre),
                        estado=np.array(status),
                    )
                self.fallos_por_tarea = getattr(self, "fallos_por_tarea", {})
                clave = f"{task.nombre} ({status.split('.')[-1]})"
                self.fallos_por_tarea[clave] = self.fallos_por_tarea.get(clave, 0) + 1
                self.report[task.nombre] = {
                    "nivel": level,
                    "error": task.error(kin),
                    "J": J,
                    "de": de,
                    "w": de - J @ dq,
                    "norma_w": float(np.linalg.norm(de - J @ dq)),
                    "iteraciones": iteraciones,
                    "status": status,
                }
                break
            dq = candidato
            w_star = de - J @ dq
            if libres:
                _, s, Vt = np.linalg.svd(JZ, full_matrices=True)
                rango = int(np.sum(s > max(1e-10, (s[0] if len(s) else 0.0) * 1e-10)))
                Z = Z @ Vt[rango:].T
            self.report[task.nombre] = {
                "nivel": level,
                "error": task.error(kin),
                "J": J,
                "de": de,
                "w": w_star,
                "norma_w": float(np.linalg.norm(w_star)),
                "iteraciones": iteraciones,
                "status": status,
                "grados_libres_restantes": Z.shape[1],
            }

        # Tasks that were not solved (because of an earlier numerical failure)
        for task in self.tasks:
            if task.nombre not in self.report:
                J, de = task.jacobian(kin), task.desired_velocity(kin)
                self.report[task.nombre] = {
                    "nivel": None,
                    "error": task.error(kin),
                    "J": J,
                    "de": de,
                    "w": de - J @ dq,
                    "norma_w": float(np.linalg.norm(de - J @ dq)),
                    "iteraciones": 0,
                    "status": "OMITIDA",
                }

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
