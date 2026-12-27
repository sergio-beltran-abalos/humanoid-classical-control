"""
iLQR (sílabo 6.7.4: "otros métodos: iLQR, DDP") para la patada.

Usa exactamente el mismo modelo discreto (dinámica de cuerpo completo con el pie de apoyo
como contacto rígido) y el mismo costo que la transcripción directa de trayectorias.py.
La diferencia está en el método:

  - Transcripción directa: optimiza estados y torques a la vez; la dinámica y las
    restricciones (CoP, fricción, torques, golpe) son restricciones duras del NLP (IPOPT).
  - iLQR: solo los torques son incógnitas. La trayectoria se obtiene simulando la dinámica
    (shooting) y se mejora con una pasada hacia atrás tipo Riccati:
        Q_x  = l_x + A^T V_x            Q_u  = l_u + B^T V_x
        Q_xx = l_xx + A^T V_xx A        Q_uu = l_uu + B^T V_xx B (+ reg I)
        Q_ux = l_ux + B^T V_xx A
        k = -Q_uu^-1 Q_u,   K = -Q_uu^-1 Q_ux
    y una pasada hacia adelante  u_k = u_k_nom + alfa k_k + K_k (x_k - x_k_nom).
    Las restricciones solo pueden entrar como penalizaciones en el costo, y a cambio las
    ganancias K_k salen del mismo cálculo.
"""
import time

import casadi as ca
import numpy as np

from .config import FOOT_X, FOOT_Y
from .trayectorias import G, error_rot, torques_estaticos


def _pen(g, rho):
    """Penalización cuadrática de una restricción g <= 0 (en unidades normalizadas)."""
    return rho * ca.sumsqr(ca.fmax(0, g))


def ilqr(mod, q0, p_contacto, direccion, v_golpe, T=1.2, N=60, t_golpe=0.66,
         margen=(0.02, 0.01), mu=0.6, w_tau=1.0, w_post=0.5, w_acc=1e-3, rho=1e3,
         iters=150, tol=1e-6, verbose=False, U0=None, cada=1):
    dt = T / N
    k_golpe = int(round(t_golpe / dt))
    nq, nv, nu = mod.nq, mod.nv, mod.nu
    nx = 2 * nv
    direccion = np.asarray(direccion, float) / np.linalg.norm(direccion)
    F = mod.dinamica_discreta(dt)
    ps0, Rs0, pl0, Rl0, _ = [np.array(x) for x in mod.f_poses(q0)]
    qj0 = q0[7:]
    mg = mod.masa * G
    x_lo, x_hi = FOOT_X[0] + margen[0], FOOT_X[1] - margen[0]
    y_lo, y_hi = FOOT_Y[0] + margen[1], FOOT_Y[1] - margen[1]
    lado = np.sign(pl0[1] - ps0[1])

    # ------------------------------------------------ costo y derivadas simbólicas
    dq, dv, du = ca.MX.sym("dq", nv), ca.MX.sym("dv", nv), ca.MX.sym("du", nu)
    qn, vn, un = ca.MX.sym("qn", nq), ca.MX.sym("vn", nv), ca.MX.sym("un", nu)
    qn1, vn1 = ca.MX.sym("qn1", nq), ca.MX.sym("vn1", nv)
    q, v, u = mod.f_int(qn, dq), vn + dv, un + du
    q1, v1, lam = F(q, v, u)
    a = (v1 - v) / dt
    fx, fy, fz, mx, my, mz = [lam[i] for i in range(6)]

    # Mismo costo que la transcripción directa
    l_base = dt * (w_tau * ca.sumsqr(u / mod.tau_max) + w_acc * ca.sumsqr(a[6:])
                   + w_post * ca.sumsqr(q[7:] - qj0))
    # Restricciones -> penalizaciones (fuerzas / mg, longitudes en cm, ángulos x10)
    g_c = ca.vertcat((0.2 * mg - fz) / mg,
                     (ca.fabs(fx) - mu * fz) / mg, (ca.fabs(fy) - mu * fz) / mg,
                     100 * (x_lo * fz + my) / mg, 100 * (-my - x_hi * fz) / mg,
                     100 * (y_lo * fz - mx) / mg, 100 * (mx - y_hi * fz) / mg,
                     100 * (ca.fabs(mz) - 0.02 * fz) / mg,
                     ca.fabs(u) / mod.tau_max - 1)
    _, _, pl, Rl, _ = mod.f_poses(q)
    talon, dedos = mod.f_bordes(q)
    g_s = ca.vertcat(10 * (mod.q_min - q[7:]), 10 * (q[7:] - mod.q_max),
                     ca.fabs(v[6:]) / 10 - 1,
                     100 * (0.012 - pl[2]), 100 * (0.006 - talon[2]), 100 * (0.006 - dedos[2]),
                     100 * (0.10 - lado * (pl[1] - ps0[1])))
    l_pen = _pen(g_c, rho) + _pen(g_s, rho)
    l_run = l_base + l_pen + 0.5 * dt * (Rl[2, 1] ** 2 + Rl[1, 0] ** 2)
    punta, v_punta = mod.f_punta(q, v)
    lat = v_punta - ca.dot(v_punta, direccion) * direccion
    l_golpe = (rho * 10 * ca.sumsqr(100 * (punta - p_contacto))
               + _pen(v_golpe - ca.dot(v_punta, direccion), rho * 100)
               + _pen(ca.fabs(lat) - 0.15, rho * 100))
    l_fin = rho * 10 * (ca.sumsqr(v) + ca.sumsqr(100 * (pl - pl0))
                        + ca.sumsqr(100 * error_rot(Rl, Rl0)))

    x = ca.vertcat(dq, dv)
    xu = ca.vertcat(x, du)
    x1 = ca.vertcat(mod.f_dif(qn1, q1), v1 - vn1)
    ent = [dq, dv, du, qn, vn, un, qn1, vn1]

    def derivadas(l, nombre):
        H, g = ca.hessian(l, xu)
        return ca.Function(nombre, ent, [g, H, ca.jacobian(x1, x), ca.jacobian(x1, du)])
    d_run = derivadas(l_run, "d_run")
    d_golpe = derivadas(l_run + l_golpe, "d_golpe")
    Hf, gf = ca.hessian(l_fin, x)
    d_fin = ca.Function("d_fin", [dq, dv, qn, vn], [gf, Hf])
    c_run = ca.Function("c_run", [dq, dv, du, qn, vn, un], [l_run, l_base])
    c_golpe = ca.Function("c_golpe", [dq, dv, du, qn, vn, un], [l_run + l_golpe, l_base])
    c_fin = ca.Function("c_fin", [dq, dv, qn, vn], [l_fin])
    zx, zu = np.zeros(nv), np.zeros(nu)

    def costo_tray(Qs, Vs, Us):
        J = Jb = 0.0
        for k in range(N):
            f = c_golpe if k == k_golpe else c_run
            c, cb = f(zx, zx, zu, Qs[:, k], Vs[:, k], Us[:, k])
            J += float(c)
            Jb += float(cb)
        J += float(c_fin(zx, zx, Qs[:, N], Vs[:, N]))
        return J, Jb

    def rollout(Qn, Vn, Un, kff, Kfb, alfa):
        Qs, Vs, Us = np.zeros((nq, N + 1)), np.zeros((nv, N + 1)), np.zeros((nu, N))
        Qs[:, 0] = q0
        for k in range(N):
            dxk = np.r_[np.array(mod.f_dif(Qn[:, k], Qs[:, k])).ravel(), Vs[:, k] - Vn[:, k]]
            Us[:, k] = Un[:, k] + alfa * kff[k] + Kfb[k] @ dxk
            q1_, v1_, _ = F(Qs[:, k], Vs[:, k], Us[:, k])
            Qs[:, k + 1] = np.array(q1_).ravel()
            Vs[:, k + 1] = np.array(v1_).ravel()
            if not np.all(np.isfinite(Vs[:, k + 1])) or np.abs(Vs[:, k + 1]).max() > 100:
                return None
        return Qs, Vs, Us

    # Misma estimación inicial que la transcripción: postura quieta + torques de gravedad
    _, tau0 = torques_estaticos(mod, q0)
    Un = np.repeat(tau0[:, None], N, axis=1) if U0 is None else U0.copy()
    kff = np.zeros((N, nu))
    Kfb = np.zeros((N, nu, nx))
    Qn, Vn, Un = rollout(np.repeat(q0[:, None], N + 1, axis=1), np.zeros((nv, N + 1)), Un,
                         kff, Kfb, 0.0)
    J, Jb = costo_tray(Qn, Vn, Un)
    reg = 1e-3
    historia = [J]
    t0 = time.time()
    for it in range(iters):
        # ------------------------------------------------ pasada hacia atrás
        gfx, Hfx = d_fin(zx, zx, Qn[:, N], Vn[:, N])
        Vx, Vxx = np.array(gfx).ravel(), np.array(Hfx)
        ok = True
        kn, Kn = np.zeros_like(kff), np.zeros_like(Kfb)
        for k in range(N - 1, -1, -1):
            f = d_golpe if k == k_golpe else d_run
            g, H, A, B = f(zx, zx, zu, Qn[:, k], Vn[:, k], Un[:, k], Qn[:, k + 1], Vn[:, k + 1])
            g, H, A, B = np.array(g).ravel(), np.array(H), np.array(A), np.array(B)
            lx, lu = g[:nx], g[nx:]
            lxx, luu, lux = H[:nx, :nx], H[nx:, nx:], H[nx:, :nx]
            Qx = lx + A.T @ Vx
            Qu = lu + B.T @ Vx
            Qxx = lxx + A.T @ Vxx @ A
            Quu = luu + B.T @ Vxx @ B + reg * np.eye(nu)
            Qux = lux + B.T @ Vxx @ A
            try:
                np.linalg.cholesky(Quu)
            except np.linalg.LinAlgError:
                ok = False
                break
            kn[k] = -np.linalg.solve(Quu, Qu)
            Kn[k] = -np.linalg.solve(Quu, Qux)
            Vx = Qx + Kn[k].T @ Quu @ kn[k] + Kn[k].T @ Qu + Qux.T @ kn[k]
            Vxx = Qxx + Kn[k].T @ Quu @ Kn[k] + Kn[k].T @ Qux + Qux.T @ Kn[k]
            Vxx = 0.5 * (Vxx + Vxx.T)
        if not ok:
            reg *= 10
            if reg > 1e8:
                break
            continue
        # ------------------------------------------------ pasada hacia adelante
        mejor = None
        for alfa in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
            r = rollout(Qn, Vn, Un, kn, Kn, alfa)
            if r is None:
                continue
            Jn = costo_tray(*r)
            if Jn[0] < J:
                mejor = (r, Jn, alfa)
                break
        if mejor is None:
            reg *= 10
            if reg > 1e8:
                break
            continue
        (Qn, Vn, Un), (Jnuevo, Jb), alfa = mejor
        kff, Kfb = kn, Kn
        mejora = J - Jnuevo
        J = Jnuevo
        reg = max(reg / 3, 1e-6)
        historia.append(J)
        if verbose and (it % cada == 0):
            print(f"  iLQR it {it:3d}: J = {J:.5f} (costo base {Jb:.4f}) alfa = {alfa}, "
                  f"reg = {reg:.0e}, {time.time() - t0:.0f} s", flush=True)
        if mejora < tol * max(1.0, abs(J)):
            break
    t_sol = time.time() - t0
    Ls = np.zeros((6, N))
    for k in range(N):
        Ls[:, k] = np.array(F(Qn[:, k], Vn[:, k], Un[:, k])[2]).ravel()
    return dict(ok=True, estado="iLQR", iter=len(historia) - 1, t_sol=t_sol, Q=Qn, V=Vn, U=Un,
                L=Ls, K=Kfb, costo=Jb, costo_total=J, historia=np.array(historia), dt=dt,
                N=N, T=T, k_golpe=k_golpe, t=np.linspace(0, T, N + 1))
