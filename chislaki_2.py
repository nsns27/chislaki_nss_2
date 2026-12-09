from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import mpmath as mp
import numpy as np
import matplotlib.pyplot as plt


A0, B0 = (-2.0, 2.0)
C0 = 0.37
R0 = 0.4
PHI = (1.0 + math.sqrt(5.0)) / 2.0
RHO = 1.0 / PHI
MAX_GRID_EVAL = 100000
OUT = Path('results')
OUT.mkdir(exist_ok=True)


def f1(x: float) -> float:
    return float(x)


def f2(x: float) -> float:
    return float(-x)


def f3(x: float) -> float:
    return (x - C0) ** 2


def f4(x: float) -> float:
    return abs(x - C0)


def f5(x: float) -> float:
    return (x - C0) ** 4


def f6(x: float) -> float:
    return max(abs(x - C0) - R0, 0.0) ** 2


def f0(x: float) -> float:
    return 1.0


def f_boundary(x: float) -> float:
    return (x - 2.0) ** 2


def g(x: float) -> float:
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


FUNCTIONS = {
    'f1': f1,
    'f2': f2,
    'f3': f3,
    'f4': f4,
    'f5': f5,
    'f6': f6
}

TRUE_DATA = {
    'f1': {'fstar': -2.0, 'Xstar': (-2.0,)},
    'f2': {'fstar': -2.0, 'Xstar': (2.0,)},
    'f3': {'fstar': 0.0, 'Xstar': (C0,)},
    'f4': {'fstar': 0.0, 'Xstar': (C0,)},
    'f5': {'fstar': 0.0, 'Xstar': (C0,)},
    'f6': {'fstar': 0.0, 'Xstar': (C0 - R0, C0 + R0)}
}


@dataclass
class Result:
    x: float
    f: float
    interval: tuple[float, float]
    n_iter: int
    n_f: int
    stop_reason: str
    history_a: list[float] = field(default_factory=list)
    history_b: list[float] = field(default_factory=list)
    history_c: list[float] = field(default_factory=list)
    history_d: list[float] = field(default_factory=list)
    step_types: list[str] = field(default_factory=list)
    theoretical_n: Optional[int] = None


class FunctionOracle:

    def __init__(self, func: Callable[[float], float], budget: Optional[int] = None):
        self.func = func
        self.budget = budget
        self.cache: dict[float, float] = {}
        self.n_f = 0

    @staticmethod
    def key(x: float) -> float:
        return float(x)

    def has(self, x: float) -> bool:
        return self.key(x) in self.cache

    def missing_count(self, *xs: float) -> int:
        return len({self.key(x) for x in xs if self.key(x) not in self.cache})

    def can_internal(self, *xs: float) -> bool:
        if self.budget is None:
            return True
        return self.n_f + self.missing_count(*xs) <= self.budget - 1

    def eval(self, x: float, *, final: bool = False) -> Optional[float]:
        x = self.key(x)

        if x in self.cache:
            return self.cache[x]

        if self.budget is not None:
            limit = self.budget if final else self.budget - 1

            if self.n_f >= limit:
                return None

        value = float(self.func(x))
        self.cache[x] = value
        self.n_f += 1

        return value

    def endpoints(self, a: float, b: float) -> bool:
        if self.budget is not None and self.budget < 2:
            return False

        self.eval(a)
        self.eval(b)

        return True


def _finish(
    oracle: FunctionOracle,
    a: float,
    b: float,
    n_iter: int,
    stop: str,
    ha,
    hb,
    hc,
    hd,
    steps
) -> Result:
    x_hat = (a + b) / 2.0
    value = oracle.eval(x_hat, final=True)

    if value is None:
        value = float('nan')
        stop = 'budget_no_final_evaluation'

    return Result(
        x_hat,
        value,
        (a, b),
        n_iter,
        oracle.n_f,
        stop,
        list(ha),
        list(hb),
        list(hc),
        list(hd),
        list(steps)
    )


def distance_to_minimum(x: float, fname: str) -> float:
    if fname == 'f6':
        left, right = (C0 - R0, C0 + R0)
        return max(left - x, 0.0, x - right)

    return min(
        abs(x - x_star)
        for x_star in TRUE_DATA[fname]['Xstar']
    )


def grid_search(
    func: Callable[[float], float],
    a: float,
    b: float,
    eps_x: Optional[float] = None,
    budget: Optional[int] = None,
    max_eval: int = MAX_GRID_EVAL
) -> Result:
    if not a < b:
        raise ValueError('Требуется a < b')

    oracle = FunctionOracle(func, budget=budget)
    oracle.endpoints(a, b)
    length = b - a

    if budget is not None:
        if budget < 3:
            return _finish(
                oracle, a, b, 0, 'budget_too_small',
                [a], [b], [], [], []
            )

        n_nodes = max(2, budget - 1)
        theoretical_n = n_nodes
        stop = 'budget'

    elif eps_x is not None:
        if eps_x <= 0:
            raise ValueError('eps_x должен быть положительным')

        n_nodes = max(2, int(math.ceil(length / eps_x)) + 1)
        theoretical_n = n_nodes

        if n_nodes > max_eval:
            return Result(
                (a + b) / 2.0,
                float('nan'),
                (a, b),
                0,
                oracle.n_f,
                'limit_exceeded',
                [a],
                [b],
                [],
                [],
                [],
                theoretical_n
            )

        stop = 'eps'

    else:
        n_nodes = 100
        theoretical_n = n_nodes
        stop = 'default'

    xs = np.linspace(a, b, n_nodes)
    fs = []

    for x in xs:
        value = oracle.eval(float(x), final=False)

        if value is None:
            stop = 'budget'
            break

        fs.append(value)

    if len(fs) != len(xs):
        return _finish(
            oracle, a, b, 0, stop,
            [a], [b], [], [], []
        )

    idx = 0

    for i in range(1, len(fs)):
        if fs[i] < fs[idx]:
            idx = i

    if idx == 0:
        left, right = (float(xs[0]), float(xs[1]))

    elif idx == len(xs) - 1:
        left, right = (float(xs[-2]), float(xs[-1]))

    else:
        left, right = (
            float(xs[idx - 1]),
            float(xs[idx + 1])
        )

    return _finish(
        oracle,
        left,
        right,
        1,
        stop,
        [a, left],
        [b, right],
        [],
        [],
        ['grid']
    )


def dichotomy(
    func: Callable[[float], float],
    a: float,
    b: float,
    eps_x: float,
    delta: Optional[float] = None,
    budget: Optional[int] = None
) -> Result:
    if not a < b or eps_x <= 0:
        raise ValueError('Нужны a < b и eps_x > 0')

    oracle = FunctionOracle(func, budget)
    oracle.endpoints(a, b)

    if delta is None:
        delta = max(
            eps_x / 2.0,
            10.0 * np.finfo(float).eps * max(1.0, abs(a), abs(b))
        )

    if delta <= 0:
        raise ValueError('delta должен быть положительным')

    ha, hb, hc, hd, steps = ([a], [b], [], [], [])
    n_iter, stop = (0, 'eps')

    while b - a > 2.0 * eps_x:
        mid = (a + b) / 2.0
        separation = min(delta, (b - a) / 2.0)

        c = mid - separation / 2.0
        d = mid + separation / 2.0

        if not a <= c < d <= b:
            stop = 'rounding'
            break

        if not oracle.can_internal(c, d):
            stop = 'budget'
            break

        fc, fd = (oracle.eval(c), oracle.eval(d))

        if fc is None or fd is None:
            stop = 'budget'
            break

        hc.append(c)
        hd.append(d)

        if fc <= fd:
            b = d
            steps.append('left')
        else:
            a = c
            steps.append('right')

        ha.append(a)
        hb.append(b)

        n_iter += 1

        if n_iter > 10000:
            stop = 'max_iter'
            break

    return _finish(
        oracle, a, b, n_iter, stop,
        ha, hb, hc, hd, steps
    )


def golden_section(
    func: Callable[[float], float],
    a: float,
    b: float,
    eps_x: float,
    budget: Optional[int] = None
) -> Result:
    if not a < b or eps_x <= 0:
        raise ValueError('Нужны a < b и eps_x > 0')

    oracle = FunctionOracle(func, budget)
    oracle.endpoints(a, b)

    c = b - RHO * (b - a)
    d = a + RHO * (b - a)

    if not oracle.can_internal(c, d):
        return _finish(
            oracle, a, b, 0, 'budget',
            [a], [b], [], [], []
        )

    fc, fd = (oracle.eval(c), oracle.eval(d))

    if fc is None or fd is None:
        return _finish(
            oracle, a, b, 0, 'budget',
            [a], [b], [], [], []
        )

    ha, hb, hc, hd, steps = ([a], [b], [c], [d], [])
    n_iter, stop = (0, 'eps')

    while b - a > 2.0 * eps_x:
        if fc <= fd:
            new_b = d
            new_d, new_fd = (c, fc)
            new_c = new_b - RHO * (new_b - a)

            if not oracle.can_internal(new_c):
                stop = 'budget'
                break

            new_fc = oracle.eval(new_c)

            if new_fc is None:
                stop = 'budget'
                break

            b, d, fd, c, fc = (
                new_b,
                new_d,
                new_fd,
                new_c,
                new_fc
            )

            steps.append('left')

        else:
            new_a = c
            new_c, new_fc = (d, fd)
            new_d = new_a + RHO * (b - new_a)

            if not oracle.can_internal(new_d):
                stop = 'budget'
                break

            new_fd = oracle.eval(new_d)

            if new_fd is None:
                stop = 'budget'
                break

            a, c, fc, d, fd = (
                new_a,
                new_c,
                new_fc,
                new_d,
                new_fd
            )

            steps.append('right')

        ha.append(a)
        hb.append(b)
        hc.append(c)
        hd.append(d)

        n_iter += 1

        if n_iter > 10000:
            stop = 'max_iter'
            break

        if c == a or d == b or c == d:
            stop = 'rounding'
            break

    return _finish(
        oracle, a, b, n_iter, stop,
        ha, hb, hc, hd, steps
    )


def fibonacci_numbers(n: int) -> list[int]:
    if n < 0:
        raise ValueError('n должен быть неотрицательным')

    values = [0] * (n + 1)

    if n >= 1:
        values[1] = 1

    for i in range(2, n + 1):
        values[i] = values[i - 1] + values[i - 2]

    return values


def find_fib_m(length: float, eps_x: float) -> int:
    if eps_x <= 0:
        raise ValueError('eps_x должен быть положительным')

    target = length / (2.0 * eps_x)
    m = 3

    while fibonacci_numbers(m)[m] < target:
        m += 1

        if m > 500:
            raise ValueError(
                'Слишком высокая требуемая точность для float-реализации'
            )

    return m


def fibonacci_search(
    func: Callable[[float], float],
    a: float,
    b: float,
    eps_x: float,
    budget: Optional[int] = None
) -> Result:
    if not a < b or eps_x <= 0:
        raise ValueError('Нужны a < b и eps_x > 0')

    oracle = FunctionOracle(func, budget)
    oracle.endpoints(a, b)

    ha, hb, hc, hd, steps = ([a], [b], [], [], [])
    n_iter, stop = (0, 'eps')

    if b - a <= 2.0 * eps_x:
        return _finish(
            oracle, a, b, 0, stop,
            ha, hb, hc, hd, steps
        )

    m = find_fib_m(b - a, eps_x)
    F = fibonacci_numbers(m)

    c = a + F[m - 2] / F[m] * (b - a)
    d = a + F[m - 1] / F[m] * (b - a)

    if not oracle.can_internal(c, d):
        return _finish(
            oracle, a, b, 0, 'budget',
            ha, hb, hc, hd, steps
        )

    fc, fd = (oracle.eval(c), oracle.eval(d))

    if fc is None or fd is None:
        return _finish(
            oracle, a, b, 0, 'budget',
            ha, hb, hc, hd, steps
        )

    hc.append(c)
    hd.append(d)

    for j in range(m, 3, -1):
        if b - a <= 2.0 * eps_x:
            break

        if fc <= fd:
            b, d, fd = (d, c, fc)

            ratio = F[j - 3] / F[j - 1]
            c = a + ratio * (b - a)

            if not a < c < b:
                stop = 'rounding'
                break

            if not oracle.can_internal(c):
                stop = 'budget'
                break

            fc = oracle.eval(c)

            if fc is None:
                stop = 'budget'
                break

            steps.append('left')

        else:
            a, c, fc = (c, d, fd)

            ratio = F[j - 2] / F[j - 1]
            d = a + ratio * (b - a)

            if not a < d < b:
                stop = 'rounding'
                break

            if not oracle.can_internal(d):
                stop = 'budget'
                break

            fd = oracle.eval(d)

            if fd is None:
                stop = 'budget'
                break

            steps.append('right')

        ha.append(a)
        hb.append(b)
        hc.append(c)
        hd.append(d)

        n_iter += 1

    if stop == 'eps' and b - a > 2.0 * eps_x:
        remaining = b - a
        max_delta = max(0.0, 4.0 * eps_x - remaining)
        delta = min(eps_x / 2.0, max_delta)

        if delta <= 0.0:
            delta = max(
                np.spacing((a + b) / 2.0) * 2.0,
                1e-15 * remaining
            )

        mid = (a + b) / 2.0
        c_last, d_last = (
            mid - delta / 2.0,
            mid + delta / 2.0
        )

        if not a <= c_last < d_last <= b:
            stop = 'rounding'

        elif not oracle.can_internal(c_last, d_last):
            stop = 'budget'

        else:
            fc_last, fd_last = (
                oracle.eval(c_last),
                oracle.eval(d_last)
            )

            if fc_last is None or fd_last is None:
                stop = 'budget'

            else:
                hc.append(c_last)
                hd.append(d_last)

                if fc_last <= fd_last:
                    b = d_last
                    steps.append('final_left')
                else:
                    a = c_last
                    steps.append('final_right')

                ha.append(a)
                hb.append(b)

                n_iter += 1

    rounding_slack = 10.0 * np.spacing(max(1.0, abs(a), abs(b)))

    if b - a <= 2.0 * eps_x + rounding_slack:
        stop = 'eps'
    elif stop == 'eps':
        stop = 'rounding'

    return _finish(
        oracle, a, b, n_iter, stop,
        ha, hb, hc, hd, steps
    )


def brent(
    func: Callable[[float], float],
    a: float,
    b: float,
    eps_x: float,
    budget: Optional[int] = None
) -> Result:
    if not a < b or eps_x <= 0:
        raise ValueError('Нужны a < b и eps_x > 0')

    oracle = FunctionOracle(func, budget)
    oracle.endpoints(a, b)

    x = w = v = a + 0.5 * (b - a)
    fx = fw = fv = oracle.eval(x)

    if fx is None:
        return _finish(
            oracle, a, b, 0, 'budget',
            [a], [b], [], [], []
        )

    d = 0.0
    e = 0.0

    ha, hb, hc, hd, steps = ([a], [b], [], [], [])
    n_iter, stop = (0, 'brent_tolerance')
    zeps = np.finfo(float).eps * 0.001

    while True:
        midpoint = 0.5 * (a + b)
        tol1 = eps_x * 0.5 + zeps
        tol2 = 2.0 * tol1

        if abs(x - midpoint) <= tol2 - 0.5 * (b - a):
            stop = 'brent_tolerance'
            break

        parabolic_ok = False

        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)

            if q > 0.0:
                p = -p

            q = abs(q)
            old_e = e
            e = d

            if (
                q > 0.0
                and abs(p) < abs(0.5 * q * old_e)
                and p > q * (a - x)
                and p < q * (b - x)
            ):
                d = p / q
                u = x + d

                if u - a < tol2 or b - u < tol2:
                    d = tol1 if x < midpoint else -tol1

                parabolic_ok = True

        if not parabolic_ok:
            e = b - x if x < midpoint else a - x
            d = RHO * e
            steps.append('golden')
        else:
            steps.append('parabolic')

        if abs(d) >= tol1:
            u = x + d
        else:
            u = x + (tol1 if d > 0.0 else -tol1)

        u = min(max(u, a + zeps), b - zeps)

        if u == x or u <= a or u >= b:
            stop = 'rounding'
            break

        if not oracle.can_internal(u):
            stop = 'budget'
            steps.pop()
            break

        fu = oracle.eval(u)

        if fu is None:
            stop = 'budget'
            steps.pop()
            break

        hc.append(u)
        hd.append(x)

        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x

            v, w, x = (w, x, u)
            fv, fw, fx = (fw, fx, fu)

        else:
            if u < x:
                a = u
            else:
                b = u

            if fu <= fw or w == x:
                v, w = (w, u)
                fv, fw = (fw, fu)

            elif fu <= fv or v == x or v == w:
                v, fv = (u, fu)

        ha.append(a)
        hb.append(b)

        n_iter += 1

        if n_iter > 10000:
            stop = 'max_iter'
            break

    return Result(
        float(x),
        float(fx),
        (float(a), float(b)),
        n_iter,
        oracle.n_f,
        stop,
        ha,
        hb,
        hc,
        hd,
        steps
    )


def write_csv(filename: str, rows: list[dict]) -> None:
    path = OUT / filename

    if not rows:
        return

    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f'CSV сохранён: {path}')


def print_result(label: str, res: Result) -> None:
    length = res.interval[1] - res.interval[0]

    print(
        f'{label:12s} x={res.x:.10g} f={res.f:.4e} '
        f'L={length:.3e} Nf={res.n_f:5d} '
        f'iter={res.n_iter:4d} stop={res.stop_reason}'
    )


def task3() -> None:
    eps = 1e-08

    methods = {
        'dichotomy': lambda: dichotomy(f3, A0, B0, eps),
        'golden': lambda: golden_section(f3, A0, B0, eps),
        'fibonacci': lambda: fibonacci_search(f3, A0, B0, eps)
    }

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    rows = []

    for col, (name, runner) in enumerate(methods.items()):
        res = runner()

        lengths = [
            bb - aa
            for aa, bb in zip(res.history_a, res.history_b)
        ]

        ratios = [
            lengths[i + 1] / lengths[i]
            for i in range(len(lengths) - 1)
            if lengths[i] > 0
        ]

        axes[0, col].semilogy(
            range(len(lengths)),
            lengths,
            'o-',
            markersize=3
        )

        axes[0, col].set_title(f'{name}: длина интервала')
        axes[0, col].set_xlabel('Итерация k')
        axes[0, col].set_ylabel('$L_k=b_k-a_k$')
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].plot(
            range(len(ratios)),
            ratios,
            'o-',
            markersize=3,
            label='$r_k$'
        )

        axes[1, col].axhline(
            0.5,
            color='red',
            linestyle='--',
            label='1/2'
        )

        axes[1, col].axhline(
            RHO,
            color='green',
            linestyle='--',
            label='$\\rho$'
        )

        axes[1, col].set_title(f'{name}: коэффициент сокращения')
        axes[1, col].set_xlabel('Итерация k')
        axes[1, col].set_ylabel('$r_k=L_{k+1}/L_k$')
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend(fontsize=8)

        rows.append({
            'method': name,
            'final_L': lengths[-1],
            'Nf': res.n_f,
            'mean_ratio': float(np.mean(ratios)) if ratios else float('nan'),
            'stop': res.stop_reason
        })

        print_result(name, res)

    fig.suptitle(
        'Изменение интервала для $f(x)=(x-0.37)^2$ на [-2, 2]'
    )

    fig.tight_layout()
    fig.savefig(OUT / 'task3_interval.png', dpi=180)
    plt.close(fig)

    write_csv('task3_interval.csv', rows)


def task4_accuracy() -> None:
    eps_values = [0.01, 0.0001, 1e-06]
    rows = []

    methods = {
        'grid': lambda fn, eps: grid_search(fn, A0, B0, eps_x=eps),
        'dichotomy': lambda fn, eps: dichotomy(fn, A0, B0, eps_x=eps),
        'golden': lambda fn, eps: golden_section(fn, A0, B0, eps_x=eps),
        'fibonacci': lambda fn, eps: fibonacci_search(fn, A0, B0, eps_x=eps)
    }

    for eps in eps_values:
        print(f'\n=== Заданная точность eps_x={eps:g} ===')

        for fname, fn in FUNCTIONS.items():
            for method_name, runner in methods.items():
                res = runner(fn, eps)

                length = res.interval[1] - res.interval[0]
                ex = distance_to_minimum(res.x, fname)
                ef = res.f - TRUE_DATA[fname]['fstar']

                row = {
                    'function': fname,
                    'method': method_name,
                    'eps_x': eps,
                    'x_hat': res.x,
                    'Nf': res.n_f,
                    'L': length,
                    'Ex': ex,
                    'Ef': ef,
                    'stop_reason': res.stop_reason,
                    'theoretical_n': res.theoretical_n or ''
                }

                rows.append(row)

                print(
                    f'{fname:3s} {method_name:10s} '
                    f'Nf={res.n_f:7d} L={length:.3e} '
                    f'Ex={ex:.3e} Ef={ef:.3e} '
                    f'stop={res.stop_reason}'
                )

    write_csv('task4_accuracy.csv', rows)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, method in zip(axes, methods):
        for fname in FUNCTIONS:
            selected = [
                r for r in rows
                if r['method'] == method and r['function'] == fname
            ]

            valid = [
                r for r in selected
                if r['stop_reason'] != 'limit_exceeded'
            ]

            if valid:
                ax.loglog(
                    [r['eps_x'] for r in valid],
                    [r['Nf'] for r in valid],
                    'o-',
                    label=fname
                )

        ax.set_title(method)
        ax.set_xlabel('Требуемая точность $\\varepsilon_x$')
        ax.set_ylabel('Число обращений $N_f$')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle('Зависимость числа обращений от требуемой точности')
    fig.tight_layout()
    fig.savefig(OUT / 'task4_Nf_accuracy.png', dpi=180)
    plt.close(fig)

    for error_key, filename, ylabel in [
        ('Ex', 'task4_Ex_cost.png', 'Ошибка по аргументу $E_x$'),
        ('Ef', 'task4_Ef_cost.png', 'Ошибка по значению $E_f$')
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))

        for method in methods:
            selected = [
                r for r in rows
                if r['method'] == method
                and r['stop_reason'] != 'limit_exceeded'
                and (r[error_key] >= 0)
            ]

            if selected:
                ax.loglog(
                    [r['Nf'] for r in selected],
                    [max(r[error_key], 1e-18) for r in selected],
                    'o',
                    label=method,
                    alpha=0.75
                )

        ax.set_xlabel('Число обращений $N_f$')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} от вычислительных затрат')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=180)
        plt.close(fig)


def task4_budget() -> None:
    rows = []

    for budget in [10, 20, 40]:
        print(f'\n=== Бюджет N={budget} ===')

        for fname, fn in [('f3', f3), ('f6', f6)]:
            methods = {
                'grid': lambda: grid_search(fn, A0, B0, budget=budget),
                'dichotomy': lambda: dichotomy(
                    fn, A0, B0, eps_x=1e-14, budget=budget
                ),
                'golden': lambda: golden_section(
                    fn, A0, B0, eps_x=1e-14, budget=budget
                ),
                'fibonacci': lambda: fibonacci_search(
                    fn, A0, B0, eps_x=1e-14, budget=budget
                )
            }

            for method_name, runner in methods.items():
                res = runner()

                length = res.interval[1] - res.interval[0]
                ex = distance_to_minimum(res.x, fname)
                ef = res.f - TRUE_DATA[fname]['fstar']

                rows.append({
                    'budget': budget,
                    'function': fname,
                    'method': method_name,
                    'Nf': res.n_f,
                    'x_hat': res.x,
                    'L': length,
                    'Ex': ex,
                    'Ef': ef,
                    'stop_reason': res.stop_reason
                })

                print(
                    f'{fname:3s} {method_name:10s} '
                    f'Nf={res.n_f:2d} L={length:.3e} '
                    f'Ex={ex:.3e} Ef={ef:.3e} '
                    f'stop={res.stop_reason}'
                )

    write_csv('task4_budget.csv', rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, fname in zip(axes, ['f3', 'f6']):
        for method in ['grid', 'dichotomy', 'golden', 'fibonacci']:
            selected = [
                r for r in rows
                if r['function'] == fname and r['method'] == method
            ]

            ax.plot(
                [r['Nf'] for r in selected],
                [max(r['Ex'], 1e-18) for r in selected],
                'o-',
                label=method
            )

        ax.set_title(fname)
        ax.set_xlabel('Фактические обращения $N_f$')
        ax.set_ylabel('Ошибка $E_x$')
        ax.set_yscale('log')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend()

    fig.suptitle(
        'Ошибка $E_x$ в зависимости от затрат при заданном бюджете'
    )

    fig.tight_layout()
    fig.savefig(OUT / 'task4_budget_Ex.png', dpi=180)
    plt.close(fig)


def task4_special() -> None:
    print('\n=== Дополнительные проверки при eps_x=1e-4 ===')

    rows = []

    for fname, fn in [('f0', f0), ('f_boundary', f_boundary)]:
        for method_name, runner in [
            ('grid', lambda: grid_search(fn, A0, B0, eps_x=0.0001)),
            ('dichotomy', lambda: dichotomy(fn, A0, B0, eps_x=0.0001)),
            ('golden', lambda: golden_section(fn, A0, B0, eps_x=0.0001)),
            ('fibonacci', lambda: fibonacci_search(fn, A0, B0, eps_x=0.0001))
        ]:
            res = runner()

            rows.append({
                'function': fname,
                'method': method_name,
                'x_hat': res.x,
                'f_hat': res.f,
                'a_final': res.interval[0],
                'b_final': res.interval[1],
                'L': res.interval[1] - res.interval[0],
                'Nf': res.n_f,
                'stop_reason': res.stop_reason
            })

            print_result(f'{fname}/{method_name}', res)

    write_csv('task4_special.csv', rows)


def first_exclusion(res: Result, global_minimum: float = 1.2):
    for i in range(1, min(len(res.history_a), len(res.history_b))):
        old_a, old_b = (
            res.history_a[i - 1],
            res.history_b[i - 1]
        )

        new_a, new_b = (
            res.history_a[i],
            res.history_b[i]
        )

        if not new_a <= global_minimum <= new_b:
            c = (
                res.history_c[i - 1]
                if i - 1 < len(res.history_c)
                else float('nan')
            )

            d = (
                res.history_d[i - 1]
                if i - 1 < len(res.history_d)
                else float('nan')
            )

            return {
                'step': i,
                'old_a': old_a,
                'old_b': old_b,
                'c': c,
                'd': d,
                'gc': g(c) if math.isfinite(c) else float('nan'),
                'gd': g(d) if math.isfinite(d) else float('nan'),
                'new_a': new_a,
                'new_b': new_b
            }

    return None


def task5() -> None:
    xs = np.linspace(-2.0, 2.0, 800)
    xs2 = np.linspace(0.5, 2.0, 500)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        xs,
        [g(float(x)) for x in xs],
        label='g(x)'
    )

    axes[0].axvline(
        1.2,
        color='red',
        linestyle='--',
        label='глобальный минимум x*=1.2'
    )

    axes[0].axvline(
        -0.8,
        color='green',
        linestyle='--',
        label='локальный минимум x=-0.8'
    )

    axes[0].set_title('g(x) на [-2, 2]')

    axes[1].plot(
        xs2,
        [g(float(x)) for x in xs2],
        label='g(x)'
    )

    axes[1].axvline(
        1.2,
        color='red',
        linestyle='--',
        label='глобальный минимум'
    )

    axes[1].set_title('g(x) на [0.5, 2]')

    for ax in axes:
        ax.set_xlabel('x')
        ax.set_ylabel('g(x)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / 'task5_g.png', dpi=180)
    plt.close(fig)

    rows = []
    history_rows = []

    methods = {
        'grid': lambda aa, bb: grid_search(g, aa, bb, eps_x=0.0001),
        'dichotomy': lambda aa, bb: dichotomy(g, aa, bb, eps_x=0.0001),
        'golden': lambda aa, bb: golden_section(g, aa, bb, eps_x=0.0001),
        'fibonacci': lambda aa, bb: fibonacci_search(g, aa, bb, eps_x=0.0001)
    }

    for interval in [(-2.0, 2.0), (0.5, 2.0)]:
        print(f'\n=== g(x), интервал {interval} ===')

        for name, runner in methods.items():
            res = runner(*interval)

            ex_global = abs(res.x - 1.2)
            ef_global = res.f
            exclusion = first_exclusion(res)

            rows.append({
                'interval': str(interval),
                'method': name,
                'x_hat': res.x,
                'f_hat': res.f,
                'L': res.interval[1] - res.interval[0],
                'Ex_global': ex_global,
                'Ef_global': ef_global,
                'Nf': res.n_f,
                'stop_reason': res.stop_reason,
                'first_exclusion_step': (
                    exclusion['step']
                    if exclusion
                    else 'not_excluded'
                )
            })

            print_result(name, res)

            if exclusion:
                print('  Первое исключение x*=1.2:', exclusion)
            else:
                print('  Глобальный минимум не исключён.')

            for i, (aa, bb) in enumerate(
                zip(res.history_a, res.history_b)
            ):
                history_rows.append({
                    'interval': str(interval),
                    'method': name,
                    'k': i,
                    'a': aa,
                    'b': bb,
                    'L': bb - aa,
                    'contains_global': aa <= 1.2 <= bb
                })

    write_csv('task5_results.csv', rows)
    write_csv('task5_histories.csv', history_rows)

    fig, ax = plt.subplots(figsize=(9, 5))

    for method in ['dichotomy', 'golden', 'fibonacci']:
        selected = [
            r for r in history_rows
            if r['interval'] == '(-2.0, 2.0)'
            and r['method'] == method
        ]

        ax.plot(
            [r['k'] for r in selected],
            [r['a'] for r in selected],
            label=f'{method}: a_k'
        )

        ax.plot(
            [r['k'] for r in selected],
            [r['b'] for r in selected],
            linestyle='--',
            label=f'{method}: b_k'
        )

    ax.axhline(
        1.2,
        color='red',
        linestyle=':',
        label='глобальный минимум 1.2'
    )

    ax.axhline(
        -0.8,
        color='green',
        linestyle=':',
        label='локальный минимум -0.8'
    )

    ax.set_xlabel('Итерация k')
    ax.set_ylabel('Граница интервала')
    ax.set_title('История интервалов для неунимодальной функции')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(OUT / 'task5_history.png', dpi=180)
    plt.close(fig)

def golden_section_mp(func, a, b, eps_x):
    """Золотое сечение с арифметикой mpmath."""
    phi = (1 + mp.sqrt(5)) / 2
    rho = 1 / phi

    n_f = 0
    func(a)
    func(b)
    n_f += 2

    c = b - rho * (b - a)
    d = a + rho * (b - a)

    fc = func(c)
    fd = func(d)
    n_f += 2

    while b - a > 2 * eps_x:
        if fc <= fd:
            b = d
            d = c
            fd = fc

            c = b - rho * (b - a)
            fc = func(c)
        else:
            a = c
            c = d
            fc = fd

            d = a + rho * (b - a)
            fd = func(d)

        n_f += 1

    x_hat = (a + b) / 2
    f_hat = func(x_hat)
    n_f += 1

    return x_hat, f_hat, a, b, n_f


def task6() -> None:
    rows = []
    eps = 1e-6


    scales = ['1e-12', '1', '1e12']
    shifts = ['0', '1e16']

    with mp.workdps(80):
        c0_mp = mp.mpf('0.37')
        a_mp = mp.mpf('-2')
        b_mp = mp.mpf('2')
        eps_mp = mp.mpf('1e-6')

        for fname in ['f3', 'f5']:
            power = 2 if fname == 'f3' else 4

            def original_mp(x):
                return (x - c0_mp) ** power

            for scale_str in scales:
                for shift_str in shifts:
                    A_mp = mp.mpf(scale_str)
                    B_mp = mp.mpf(shift_str)


                    def scaled_mp(x):
                        return A_mp * original_mp(x) + B_mp


                    A_float = float(scale_str)
                    B_float = float(shift_str)
                    original_float = f3 if fname == 'f3' else f5

                    def scaled_float(x):
                        return A_float * original_float(x) + B_float

                    res_float = golden_section(
                        scaled_float,
                        A0,
                        B0,
                        eps_x=eps
                    )


                    (
                        x_mp,
                        f_mp,
                        left_mp,
                        right_mp,
                        nf_mp
                    ) = golden_section_mp(
                        scaled_mp,
                        a_mp,
                        b_mp,
                        eps_mp
                    )

                    ex_float = abs(res_float.x - C0)
                    ef_float = original_float(res_float.x)

                    ex_mp = abs(x_mp - c0_mp)
                    ef_mp = original_mp(x_mp)

                    row = {
                        'function': fname,
                        'A': scale_str,
                        'B': shift_str,

                        'float_x': res_float.x,
                        'float_L': (
                            res_float.interval[1]
                            - res_float.interval[0]
                        ),
                        'float_Nf': res_float.n_f,
                        'float_Ex': ex_float,
                        'float_Ef_original': ef_float,
                        'float_stop': res_float.stop_reason,

                        'mpmath_x': mp.nstr(x_mp, 30),
                        'mpmath_L': mp.nstr(right_mp - left_mp, 10),
                        'mpmath_Nf': nf_mp,
                        'mpmath_Ex': mp.nstr(ex_mp, 10),
                        'mpmath_Ef_original': mp.nstr(ef_mp, 10)
                    }

                    rows.append(row)

                    print(
                        f'\n{fname}, A={scale_str}, B={shift_str}'
                    )

                    print(
                        f'  float:  x={res_float.x:.12g}, '
                        f'Ex={ex_float:.3e}, '
                        f'Nf={res_float.n_f}, '
                        f'stop={res_float.stop_reason}'
                    )

                    print(
                        f'  mpmath: x={mp.nstr(x_mp, 15)}, '
                        f'Ex={mp.nstr(ex_mp, 5)}, '
                        f'Nf={nf_mp}'
                    )

    write_csv('task6_scaling.csv', rows)

def task7() -> None:
    rows = []

    for eps in [0.0001, 1e-06]:
        print(
            f'\n=== Сравнение Брента и золотого сечения, eps={eps:g} ==='
        )

        for fname, fn in [('f3', f3), ('f4', f4), ('f5', f5)]:
            rg = golden_section(fn, A0, B0, eps_x=eps)
            rb = brent(fn, A0, B0, eps_x=eps)

            ex_g = abs(rg.x - C0)
            ex_b = abs(rb.x - C0)

            parabolic = sum(
                (t == 'parabolic' for t in rb.step_types)
            )

            golden_steps = sum(
                (t == 'golden' for t in rb.step_types)
            )

            rows.append({
                'eps_x': eps,
                'function': fname,
                'method': 'golden',
                'x_hat': rg.x,
                'L': rg.interval[1] - rg.interval[0],
                'Nf': rg.n_f,
                'Ex': ex_g,
                'stop_reason': rg.stop_reason,
                'parabolic_steps': 0,
                'golden_steps': rg.n_iter
            })

            rows.append({
                'eps_x': eps,
                'function': fname,
                'method': 'brent',
                'x_hat': rb.x,
                'L': rb.interval[1] - rb.interval[0],
                'Nf': rb.n_f,
                'Ex': ex_b,
                'stop_reason': rb.stop_reason,
                'parabolic_steps': parabolic,
                'golden_steps': golden_steps
            })

            print(
                f'{fname}: golden Nf={rg.n_f:3d} '
                f'L={rg.interval[1] - rg.interval[0]:.3e} '
                f'Ex={ex_g:.3e} stop={rg.stop_reason}'
            )

            print(
                f'       brent  Nf={rb.n_f:3d} '
                f'L={rb.interval[1] - rb.interval[0]:.3e} '
                f'Ex={ex_b:.3e} '
                f'parabolic={parabolic} golden={golden_steps} '
                f'stop={rb.stop_reason}'
            )

    write_csv('task7_brent.csv', rows)


def run_all() -> None:
    print('Лабораторная работа №2: поиск минимума без производной')
    print('Результаты сохраняются в папку:', OUT.resolve())

    task3()
    task4_accuracy()
    task4_budget()
    task4_special()
    task5()
    task6()
    task7()



if __name__ == '__main__':
    run_all()