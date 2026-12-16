"""Bir boyutlu ısı denklemi için Crank-Nicolson programı.

    u_t = alpha u_xx,  0 < x < L,  0 < t <= T

Dirichlet sınır koşulları zamanla değişebilir. İç düğümlerdeki
üç köşegenli sistem Thomas algoritması ile çözülür.
"""

from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class DiffusionProblem:
    length: float
    total_time: float
    alpha: float
    nx: int
    nt: int
    init_cond: Callable[[np.ndarray], np.ndarray]
    left_bc: Callable[[float], float]
    right_bc: Callable[[float], float]
    exact_sol: Callable[[np.ndarray, float], np.ndarray] | None = None


def solve_tridiagonal(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Thomas algoritması ile A * x = rhs (üç köşegenli sistem) çözer."""
    n = len(rhs)
    if n == 1:
        return np.array([rhs[0] / diag[0]], dtype=float)

    c_star = np.zeros(n - 1, dtype=float)
    d_star = np.zeros(n, dtype=float)

    c_star[0] = upper[0] / diag[0]
    d_star[0] = rhs[0] / diag[0]

    for i in range(1, n - 1):
        denom = diag[i] - lower[i - 1] * c_star[i - 1]
        c_star[i] = upper[i] / denom
        d_star[i] = (rhs[i] - lower[i - 1] * d_star[i - 1]) / denom

    denom = diag[n - 1] - lower[n - 2] * c_star[n - 2]
    d_star[n - 1] = (rhs[n - 1] - lower[n - 2] * d_star[n - 2]) / denom

    x = np.zeros(n, dtype=float)
    x[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]

    return x


class CrankNicolsonSolver:
    def __init__(self, problem: DiffusionProblem):
        self.p = problem
        self.x = np.linspace(0.0, self.p.length, self.p.nx + 1)
        self.t = np.linspace(0.0, self.p.total_time, self.p.nt + 1)
        self.dx = self.x[1] - self.x[0]
        self.dt = self.t[1] - self.t[0]
        self.r = self.p.alpha * self.dt / (2.0 * self.dx**2)

    def _build_system_diagonals(self, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """İç düğümler (i = 1..m) için A matrisinin alt, ana ve üst köşegenleri."""
        lower = np.full(m - 1, -self.r, dtype=float)
        diag = np.full(m, 1.0 + 2.0 * self.r, dtype=float)
        upper = np.full(m - 1, -self.r, dtype=float)
        return lower, diag, upper

    def solve(self) -> np.ndarray:
        u = np.zeros((self.p.nt + 1, self.p.nx + 1), dtype=float)
        u[0, :] = self.p.init_cond(self.x)

        m = self.p.nx - 1
        lower, diag, upper = self._build_system_diagonals(m)

        for n in range(self.p.nt):
            t_next = self.t[n + 1]
            u_left_next = self.p.left_bc(t_next)
            u_right_next = self.p.right_bc(t_next)

            u[n + 1, 0] = u_left_next
            u[n + 1, -1] = u_right_next

            # Sağ taraf: r*u_{i-1}^n + (1 - 2r)*u_i^n + r*u_{i+1}^n
            # Dilimler eski sınır değerlerini de içerir.
            interior = u[n, 1:-1]
            rhs = (
                self.r * u[n, :-2]
                + (1.0 - 2.0 * self.r) * interior
                + self.r * u[n, 2:]
            )

            # Soldan sağa taşınan yeni zaman sınır katkıları.
            rhs[0] += self.r * u_left_next
            rhs[-1] += self.r * u_right_next

            u[n + 1, 1:-1] = solve_tridiagonal(lower, diag, upper, rhs)

        return u


def sample_problem() -> DiffusionProblem:
    """u(x,t) = exp(-pi^2 t) sin(pi x) + x  tam çözümlü örnek.

    alpha = 1, sol sınır 0, sağ sınır 1. Doğrusal terim sınır
    katkısının doğru kurulduğunu da denetler.
    """
    length = 1.0
    alpha = 1.0

    def init_cond(x: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) + x

    def left_bc(_t: float) -> float:
        return 0.0

    def right_bc(_t: float) -> float:
        return 1.0

    def exact_sol(x: np.ndarray, t: float) -> np.ndarray:
        return np.exp(-(np.pi**2) * t) * np.sin(np.pi * x) + x

    return DiffusionProblem(
        length=length,
        total_time=0.2,
        alpha=alpha,
        nx=40,
        nt=80,
        init_cond=init_cond,
        left_bc=left_bc,
        right_bc=right_bc,
        exact_sol=exact_sol,
    )


def print_report(solver: CrankNicolsonSolver, u: np.ndarray) -> float:
    p = solver.p
    exact = p.exact_sol(solver.x, p.total_time)
    numerical = u[-1]
    error = numerical - exact
    max_error = float(np.max(np.abs(error)))

    print("Crank-Nicolson — bir boyutlu isi denklemi")
    print(f"L = {p.length:g}    T = {p.total_time:g}    alpha = {p.alpha:g}")
    print(f"nx = {p.nx}    nt = {p.nt}")
    print(f"dx = {solver.dx:.6e}    dt = {solver.dt:.6e}    r = {solver.r:.6e}")
    print()
    print(f"{'x':>10} {'sayisal':>14} {'tam':>14} {'hata':>14}")
    step = max(p.nx // 10, 1)
    indices = list(range(0, p.nx + 1, step))
    if indices[-1] != p.nx:
        indices.append(p.nx)
    for i in indices:
        print(
            f"{solver.x[i]:10.4f} {numerical[i]:14.6e} "
            f"{exact[i]:14.6e} {error[i]:14.6e}"
        )
    print()
    print(f"t = {p.total_time:g} aninda en buyuk mutlak hata: {max_error:.6e}")
    return max_error


def plot_solution(solver: CrankNicolsonSolver, u: np.ndarray, path: str) -> None:
    p = solver.p
    levels = [0, p.nt // 4, p.nt // 2, p.nt]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for n in levels:
        label = f"t = {solver.t[n]:.3f}"
        axes[0].plot(solver.x, u[n], label=label)
        if p.exact_sol is not None:
            axes[0].plot(
                solver.x,
                p.exact_sol(solver.x, solver.t[n]),
                linestyle="--",
                color="black",
                linewidth=0.8,
                alpha=0.45,
            )

    axes[0].set_title("Sayisal cozum")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if p.exact_sol is not None:
        error = np.abs(u[-1] - p.exact_sol(solver.x, p.total_time))
        axes[1].plot(solver.x, error, color="tab:red")
        axes[1].set_title(f"Mutlak hata, t = {p.total_time:g}")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("|u - u_tam|")
        axes[1].grid(True, alpha=0.3)
        axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Grafik kaydedildi: {path}")
    plt.show()


def main() -> None:
    problem = sample_problem()
    solver = CrankNicolsonSolver(problem)
    u = solver.solve()
    print_report(solver, u)
    plot_solution(solver, u, "cozum.png")


if __name__ == "__main__":
    main()
