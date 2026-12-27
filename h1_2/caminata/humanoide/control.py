"""
Control cinemático jerárquico (stack of tasks) resuelto con HQP (ProxQP).

Adaptado de las clases Task y Controlador del notebook 06b-5 (Laikago), y de la
clase 06 (Control de robots redundantes, sección 4.3 y 5.3). Cambios para el humanoide:
- Los pies son planos: la tarea de soporte fija posición Y orientación (6D por pie).
- La tarea del CoM puede controlar x, y, z (para agacharse) o solo x, y.

Para todas las tareas: e = x - x_d,  de* = xdot_d - K e,  y se busca J dq ≈ de*.
"""
import numpy as np
import pinocchio as pin
import proxsuite

from .config import SOLE_FRAMES


class Task:
    """
    tipos:
      "soporte"     pies de apoyo fijos, 6D por pie        J: (6r x nv)
      "com"         CoM en los ejes indicados (ej. "xyz")  J: (len(ejes) x nv)
      "orientacion" orientación de un marco                J: (3 x nv)
      "pie"         pose 6D de un pie en el aire           J: (6 x nv)
      "posicion"    posición 3D de un marco (ej. pie libre) J: (3 x nv)
      "postura"     ángulos articulares                    J: (na x nv)
                    (o solo las `articulaciones` indicadas: J (k x nv), ej. bloquear
                    brazos y cintura mientras se lleva una caja)
      "posiciones"  posición 3D de varios marcos en el mismo nivel (ej. las dos
                    palmas, para que ninguna mano tenga prioridad)  J: (3k x nv)
      "orientaciones" orientación de varios marcos en el mismo nivel J: (3k x nv)
      "momento"     momento angular centroidal L = A_L dq -> 0, ponderado con peso w y
                    apilado en el mismo nivel con la postura de las articulaciones
                    `articulaciones` (brazos y cintura):
                        [w A_L; S_brazos] dq = [0; -K (q_brazos - q_ref)]
                    Solo L = 0 no basta: el momento angular no es integrable y los brazos
                    se irían a sus límites; la postura los hace volver.
                                                           J: (3 + k x nv)
    """

    def __init__(self, nombre, tipo, gain, frame=None, ejes="xyz", frames=None, peso=1.0,
                 articulaciones=None):
        self.peso = peso                                     # tarea "momento"
        self.articulaciones = (np.asarray(articulaciones, int) if articulaciones is not None
                               else np.zeros(0, int))
        self.nombre = nombre
        self.tipo = tipo
        self.gain = gain
        self.frame = frame
        self.frames = list(frames) if frames is not None else None   # tareas múltiples
        self.ejes = [{"x": 0, "y": 1, "z": 2}[e] for e in ejes]
        self.pies = []
        self.target = None
        self.target_dot = None

    # -------------------------------------------------------- referencias
    def set_reference(self, target, target_dot=None):
        """
        target: vector (com, postura), matriz R (orientacion) o (pos, R) (pie).
        target_dot: velocidad deseada de la tarea (por defecto cero).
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
        """Pies de apoyo y su pose fija deseada: poses_pies = {"L": (pos, R), ...}."""
        self.pies = list(pies)
        self.target = {pie: (np.asarray(poses_pies[pie][0]).copy(),
                             np.asarray(poses_pies[pie][1]).copy()) for pie in self.pies}
        self.target_dot = np.zeros(6 * len(self.pies))
        return self

    # -------------------------------------------------------- error y jacobiano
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
        if self.tipo == "momento":       # filas del momento: sin error de posición
            return np.r_[np.zeros(3), kin.qa[self.articulaciones] - self.target]
        raise ValueError("Tipo de tarea desconocido: " + self.tipo)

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
        raise ValueError("Tipo de tarea desconocido: " + self.tipo)

    def desired_velocity(self, kin):
        if self.tipo == "momento":
            return -self.gain * self.error(kin)        # [0 (L = 0); -K e_postura]
        return self.target_dot - self.gain * self.error(kin)


class Controlador:
    """
    Pila de tareas ordenada por prioridad (la primera es la más importante).
    En el nivel i se resuelve, con z = [w_i; dq]:
        min 1/2 ||w_i||^2 + eps/2 ||dq||^2
        s.a. J_i dq + w_i = de_i*,   J_j dq = de_j* - w_j*  (j < i),   cotas de dq
    """

    def __init__(self, nv, dt=0.01, reg_dq=1e-8, tol=1e-9, big=1e6):
        self.nv, self.dt = nv, dt
        self.reg_dq, self.tol, self.big = reg_dq, tol, big
        self.tasks = []
        self.q_min = self.q_max = self.dq_max = None
        self.report = {}

    def add_task(self, task, index=None):
        if any(t.nombre == task.nombre for t in self.tasks):
            raise ValueError("Ya existe la tarea: " + task.nombre)
        self.tasks.insert(len(self.tasks) if index is None else index, task)

    def remove_task(self, nombre):
        self.tasks = [t for t in self.tasks if t.nombre != nombre]

    def add_limits(self, q_min, q_max, dq_max=None, margen=0.02):
        """Cotas articulares (con un pequeño margen de seguridad) y de rapidez."""
        self.q_min = np.asarray(q_min, float) + margen
        self.q_max = np.asarray(q_max, float) - margen
        self.dq_max = None if dq_max is None else np.asarray(dq_max, float)

    def task_names(self):
        return [t.nombre for t in self.tasks]

    def get_control(self, kin):
        if not self.tasks:
            return np.zeros(self.nv)
        if self.q_min is None:
            raise RuntimeError("Primero configura los límites con add_limits()")

        qa = kin.qa
        na = len(qa)
        nb = self.nv - na                                  # 6 de la base flotante
        dq_lo = (self.q_min - qa) / self.dt
        dq_hi = (self.q_max - qa) / self.dt
        if self.dq_max is not None:
            dq_lo = np.maximum(dq_lo, -self.dq_max)
            dq_hi = np.minimum(dq_hi, self.dq_max)
        dq_hi = np.maximum(dq_hi, dq_lo)                   # por si qa sale del margen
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

            # Si el solver declara el problema infactible (pasa por filas casi dependientes
            # de las tareas bloqueadas, aunque en teoría el dq anterior siempre es factible)
            # se reintenta con una tolerancia más holgada.
            for tol in (self.tol, 1e-6):
                qp = proxsuite.proxqp.dense.QP(nz, Aeq.shape[0], 0, True)
                qp.settings.eps_abs = tol
                qp.settings.eps_rel = 0.0
                qp.settings.verbose = False
                if tol != self.tol:          # reintento: sin el detector de infactibilidad
                    qp.settings.eps_primal_inf = 1e-14
                    qp.settings.max_iter = 10000
                qp.init(H, g, Aeq, beq, None, None, None, l_box, u_box)
                qp.solve()
                status = str(qp.results.info.status)
                if "SOLVED" in status.upper():
                    break

            if "SOLVED" not in status.upper():
                if level == 1:
                    raise RuntimeError(f"HQP nivel {level} ({task.nombre}): {status}")
                # Falla numérica en un nivel inferior: se conserva la solución de los
                # niveles superiores (que son los más importantes) y se termina.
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
            # El solver cumple las cotas solo hasta su tolerancia; se proyecta dq dentro de
            # ellas para que el bloqueo J dq siguiente sea exactamente factible.
            dq = np.clip(dq, l_dq, u_dq)
            w_star = de - J @ dq

            # Bloquear lo alcanzado: J dq = de - w*. Se usa J @ dq (igual en teoría)
            # porque dq ya cumple las cotas; así el siguiente nivel siempre es factible
            # aunque el solver tenga un pequeño error numérico.
            A_locked = np.vstack([A_locked, J])
            b_locked = np.r_[b_locked, J @ dq]
            self.report[task.nombre] = {
                "nivel": level, "error": task.error(kin), "J": J, "de": de,
                "w": w_star, "norma_w": float(np.linalg.norm(w_star)),
                "iteraciones": int(qp.results.info.iter), "status": status}

        # Tareas que no se llegaron a resolver (por una falla numérica previa)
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
    """Interpolación quíntica (velocidad y aceleración nulas en los extremos)."""
    s = float(np.clip(s, 0.0, 1.0))
    h = 10 * s**3 - 15 * s**4 + 6 * s**5
    dh = 30 * s**2 - 60 * s**3 + 30 * s**4
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    return x0 + h * (x1 - x0), (dh / duration) * (x1 - x0)
