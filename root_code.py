# ruff: noqa
import math

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from numba import njit
from scipy.optimize import minimize

# ============================================================
# 1. Numba kernels (Bloch + adjoint, B0 & B1 ばらつき込み)
# ============================================================


@njit(fastmath=True)
def initial_dephased_states_nb(offsets, T_dephase):
    """
    t=-T_dephase で M=(0,0,1)->(1,0,0) の理想90°パルスがかかったと仮定し、
    その後 ΔB0_j で T_dephase 歳差した t=0 の磁化を返す。
    （ここでは B1 不均一は 90° パルスには効かないと仮定）
    """
    Ns = offsets.shape[0]
    M0 = np.zeros((Ns, 3), dtype=np.float64)
    for j in range(Ns):
        phase = offsets[j] * T_dephase
        c = math.cos(phase)
        s = math.sin(phase)
        M0[j, 0] = c
        M0[j, 1] = s
    return M0


@njit(fastmath=True)
def forward_bloch_refocus_nb(r_pulse, theta_pulse, offsets_all, b1_all, dt, T_dephase):
    """
    Numba 版 Bloch 前進計算（refocus パルス）。
    offsets_all: (Ns,) ΔB0
    b1_all:      (Ns,) B1 スケール（例: 0.9 ~ 1.1）

    シナリオ:
      - t=0 で initial_dephased_states_nb(offsets_all, T_dephase)
      - t ∈ [0, T_pulse]       : RF on
      - t ∈ [T_pulse, T_pulse+T_dephase] : B1=0, ΔB0 のみ
    """
    N_pulse = r_pulse.shape[0]
    Ns = offsets_all.shape[0]

    # パルス後の free-precession ステップ数
    N_free = int(T_dephase / dt + 0.5)
    Nt_total = N_pulse + N_free

    # ベースの RF 波形（B1 スケールはここではまだ掛けない）
    B1x_base = np.zeros(Nt_total, dtype=np.float64)
    B1y_base = np.zeros(Nt_total, dtype=np.float64)
    for m in range(N_pulse):
        c = math.cos(theta_pulse[m])
        s = math.sin(theta_pulse[m])
        amp = r_pulse[m]
        B1x_base[m] = amp * c
        B1y_base[m] = amp * s

    # 初期磁化（デフェーズ済み）
    M0 = initial_dephased_states_nb(offsets_all, T_dephase)

    # 磁化軌跡 (Ns, Nt_total+1, 3)
    M = np.zeros((Ns, Nt_total + 1, 3), dtype=np.float64)
    for j in range(Ns):
        M[j, 0, 0] = M0[j, 0]
        M[j, 0, 1] = M0[j, 1]
        M[j, 0, 2] = M0[j, 2]

    # Bloch 方程式 (Euler)
    for m in range(Nt_total):
        bx_base = B1x_base[m]
        by_base = B1y_base[m]
        for j in range(Ns):
            scale = b1_all[j]
            bx = scale * bx_base
            by = scale * by_base
            bz = offsets_all[j]

            mx = M[j, m, 0]
            my = M[j, m, 1]
            mz = M[j, m, 2]

            # B × M
            cx = by * mz - bz * my
            cy = bz * mx - bx * mz
            cz = bx * my - by * mx

            M[j, m + 1, 0] = mx + dt * cx
            M[j, m + 1, 1] = my + dt * cy
            M[j, m + 1, 2] = mz + dt * cz

    return M, B1x_base, B1y_base, N_pulse, N_free


@njit(fastmath=True)
def objective_grad_nb(x, offsets_all, b1_all, dt, T_dephase, lam_rf, target):
    """
    目的関数 J と勾配 dJ/dx を同時計算する Numba 関数。
    x = [r_pulse, theta_pulse] （長さ 2*N_pulse）
    offsets_all: B0 オフセットの全組み合わせ
    b1_all     : B1 スケールの全組み合わせ
    """
    N_pulse = x.shape[0] // 2
    Ns = offsets_all.shape[0]

    r = x[:N_pulse]
    theta = x[N_pulse:]

    # ---- 前進計算 ----
    M, B1x_base, B1y_base, N_pulse_chk, N_free = forward_bloch_refocus_nb(
        r, theta, offsets_all, b1_all, dt, T_dephase
    )
    Nt_total = B1x_base.shape[0]
    M_final = M[:, Nt_total, :]

    # ---- 目的関数 ----
    tx = target[0]
    ty = target[1]
    tz = target[2]
    J_state = 0.0
    for j in range(Ns):
        ex = M_final[j, 0] - tx
        ey = M_final[j, 1] - ty
        ez = M_final[j, 2] - tz
        J_state += 0.5 * (ex * ex + ey * ey + ez * ez)

    J_rf = 0.0
    for m in range(N_pulse):
        J_rf += r[m] * r[m]
    J_rf *= lam_rf * dt

    J = J_state + J_rf

    # ---- 随伴 ----
    Lambda = np.zeros_like(M)
    for j in range(Ns):
        Lambda[j, Nt_total, 0] = M_final[j, 0] - tx
        Lambda[j, Nt_total, 1] = M_final[j, 1] - ty
        Lambda[j, Nt_total, 2] = M_final[j, 2] - tz

    gB1x = np.zeros(Nt_total, dtype=np.float64)
    gB1y = np.zeros(Nt_total, dtype=np.float64)

    for m in range(Nt_total - 1, -1, -1):
        bx_base = B1x_base[m]
        by_base = B1y_base[m]
        for j in range(Ns):
            scale = b1_all[j]
            bx = scale * bx_base
            by = scale * by_base
            bz = offsets_all[j]

            lamx_next = Lambda[j, m + 1, 0]
            lamy_next = Lambda[j, m + 1, 1]
            lamz_next = Lambda[j, m + 1, 2]

            # B × λ_next
            cbx = by * lamz_next - bz * lamy_next
            cby = bz * lamx_next - bx * lamz_next
            cbz = bx * lamy_next - by * lamx_next

            lamx = lamx_next - dt * cbx
            lamy = lamy_next - dt * cby
            lamz = lamz_next - dt * cbz

            Lambda[j, m, 0] = lamx
            Lambda[j, m, 1] = lamy
            Lambda[j, m, 2] = lamz

            # 勾配（base B1x/B1y に対して）
            mx = M[j, m, 0]
            my = M[j, m, 1]
            mz = M[j, m, 2]

            # ex=(1,0,0) のとき ex×M = (0, -mz, my)
            cx_ex_x = 0.0
            cy_ex_x = -mz
            cz_ex_x = my

            # ey=(0,1,0) のとき ey×M = (mz, 0, -mx)
            cx_ey_x = mz
            cy_ey_x = 0.0
            cz_ey_x = -mx

            # chain rule: dJ/dB1x_base = Σ scale * dJ/dB_x^(j)
            gB1x[m] += (
                scale
                * dt
                * (lamx_next * cx_ex_x + lamy_next * cy_ex_x + lamz_next * cz_ex_x)
            )
            gB1y[m] += (
                scale
                * dt
                * (lamx_next * cx_ey_x + lamy_next * cy_ey_x + lamz_next * cz_ey_x)
            )

    # ---- r, θ へのチェインルール ----
    grad_r = np.zeros(N_pulse, dtype=np.float64)
    grad_theta = np.zeros(N_pulse, dtype=np.float64)

    for m in range(N_pulse):
        gmBx = gB1x[m]
        gmBy = gB1y[m]
        c = math.cos(theta[m])
        s = math.sin(theta[m])
        rm = r[m]
        grad_r[m] = gmBx * c + gmBy * s + 2.0 * lam_rf * dt * rm
        grad_theta[m] = -gmBx * rm * s + gmBy * rm * c

    grad = np.empty(2 * N_pulse, dtype=np.float64)
    grad[:N_pulse] = grad_r
    grad[N_pulse:] = grad_theta

    return J, grad


# ============================================================
# 2. 高レベルのラッパと可視化
# ============================================================


def build_offsets_and_b1(offsets_min, offsets_max, n_offsets, b1_min, b1_max, n_b1):
    offsets = np.linspace(offsets_min, offsets_max, n_offsets)
    b1_scales = np.linspace(b1_min, b1_max, n_b1)
    offsets_all = np.repeat(offsets, n_b1)
    b1_all = np.tile(b1_scales, n_offsets)
    return offsets, b1_scales, offsets_all, b1_all


def build_initial_guess(nt_pulse, r_value, r_add, theta_value):
    r0 = np.ones(nt_pulse) * r_value
    theta0 = np.full(nt_pulse, theta_value)
    x0 = np.concatenate([r0 + r_add, theta0])
    return r0, theta0, x0


def build_bounds(nt_pulse, r_bounds, theta_bounds):
    return [r_bounds] * nt_pulse + [theta_bounds] * nt_pulse


def compute_final_state(r, theta, offsets_all, b1_all, dt, t_dephase):
    M, B1x_base, B1y_base, N_pulse, N_free = forward_bloch_refocus_nb(
        r, theta, offsets_all, b1_all, dt, t_dephase
    )
    Nt_total = B1x_base.shape[0]
    M_final = M[:, Nt_total, :]
    return M, M_final, Nt_total, N_pulse, N_free


def print_metrics(label, M_final, r, J, target, dt):
    err = M_final - target[None, :]
    mse = np.mean(np.sum(err**2, axis=1))
    power = dt * np.sum(r**2)
    print(f"{label}: J={J:.3e}, MSE={mse:.3e}, RF power={power:.3e}")
    return mse, power


def plot_rf(t_pulse, x0, r_opt, theta_opt, nt_pulse):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(t_pulse, x0[:nt_pulse], label="initial")
    axes[0].plot(t_pulse, r_opt, "--", label="optimized")
    axes[0].set_ylabel("r(t)")
    axes[0].set_title("Refocusing RF amplitude (B0 & B1 robust)")
    axes[0].legend()

    axes[1].plot(t_pulse, x0[nt_pulse:], label="initial")
    axes[1].plot(t_pulse, theta_opt, "--", label="optimized")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("theta(t)")
    axes[1].set_title("Refocusing RF phase")
    axes[1].legend()
    plt.tight_layout()
    plt.show()


def plot_final_components(offsets_all, b1_scales, n_b1, M_final_opt):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    ns_total = offsets_all.size
    for idx_b1, scale in enumerate(b1_scales):
        idxs = np.arange(idx_b1, ns_total, n_b1)
        offs = offsets_all[idxs]
        axes[0].plot(offs, M_final_opt[idxs, 0], label=f"B1={scale:.2f}")
        axes[1].plot(offs, M_final_opt[idxs, 1])
        axes[2].plot(offs, M_final_opt[idxs, 2])

    axes[0].set_xlabel("B0")
    axes[0].set_ylabel("M_x(TE)")
    axes[0].set_title("Final M_x vs B0")
    axes[0].legend()

    axes[1].set_xlabel("B0")
    axes[1].set_title("Final M_y vs B0")

    axes[2].set_xlabel("B0")
    axes[2].set_title("Final M_z vs B0")

    plt.tight_layout()
    plt.show()


def plot_trajectories(M_opt, ns_total):
    fig = plt.figure(figsize=(6, 6))
    ax3 = fig.add_subplot(111, projection="3d")
    ns_plot = min(400, ns_total)
    for j in range(ns_plot):
        traj = M_opt[j, :, :]
        ax3.plot(traj[:, 0], traj[:, 1], traj[:, 2])
    ax3.set_xlabel("M_x")
    ax3.set_ylabel("M_y")
    ax3.set_zlabel("M_z")
    ax3.set_title("Refocusing trajectories (subset, robust to B0 & B1)")
    ax3.set_box_aspect([1, 1, 1])

    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax3.plot_wireframe(x, y, z_sphere, color="gray", alpha=0.2)

    ax3.plot([-1, 1], [0, 0], [0, 0], "k-", alpha=0.3)
    ax3.plot([0, 0], [-1, 1], [0, 0], "k-", alpha=0.3)
    ax3.plot([0, 0], [0, 0], [-1, 1], "k-", alpha=0.3)

    plt.show()


def run_refocus_optimization():
    # ----- ????????????????????+ B1 ???????-----
    nt_pulse = 2000
    dt = 0.0005
    t_dephase = 0.5  # 90????efocus ?????????????????

    n_offsets = 10
    offsets_min = -1.3
    offsets_max = 1.3

    # B1 ???????????10%?????????????????? OK??
    n_b1 = 10
    b1_min = 0.9
    b1_max = 1.1

    offsets, b1_scales, offsets_all, b1_all = build_offsets_and_b1(
        offsets_min, offsets_max, n_offsets, b1_min, b1_max, n_b1
    )
    ns_total = offsets_all.size

    lam_rf = 8e-10
    target = np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    # ???????????????????????
    r_value = 1.5
    r_add = 12.0
    theta_value = 0.0
    _, _, x0 = build_initial_guess(nt_pulse, r_value, r_add, theta_value)

    r_bounds = (-120.0, 120.0)
    theta_bounds = (-np.pi, np.pi)
    bounds = build_bounds(nt_pulse, r_bounds, theta_bounds)

    # SciPy ??????????????umba ???????????????
    def fun_with_grad(x):
        J, grad = objective_grad_nb(
            x, offsets_all, b1_all, dt, t_dephase, lam_rf, target
        )
        return J, grad

    # 1 ?????????????? Numba ?????????
    J_init, _ = objective_grad_nb(
        x0, offsets_all, b1_all, dt, t_dephase, lam_rf, target
    )
    print("Initial J (before optimization):", J_init)

    # ----- ??????-----
    res = minimize(
        fun_with_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-12, "disp": True},
    )
    print("Optimization success:", res.success)
    print("Message:", res.message)

    x_opt = res.x
    r_opt = x_opt[:nt_pulse]
    theta_opt = x_opt[nt_pulse:]

    J_opt, _ = objective_grad_nb(
        x_opt, offsets_all, b1_all, dt, t_dephase, lam_rf, target
    )

    # ????????????
    _, M_final_init, _, _, _ = compute_final_state(
        x0[:nt_pulse], x0[nt_pulse:], offsets_all, b1_all, dt, t_dephase
    )
    M_opt, M_final_opt, _, _, _ = compute_final_state(
        r_opt, theta_opt, offsets_all, b1_all, dt, t_dephase
    )

    print_metrics("Initial", M_final_init, x0[:nt_pulse], J_init, target, dt)
    print_metrics("Optimized", M_final_opt, r_opt, J_opt, target, dt)

    # ================= ????? =================
    t_pulse = np.arange(nt_pulse) * dt
    plot_rf(t_pulse, x0, r_opt, theta_opt, nt_pulse)
    plot_final_components(offsets_all, b1_scales, n_b1, M_final_opt)
    plot_trajectories(M_opt, ns_total)


if __name__ == "__main__":
    run_refocus_optimization()
