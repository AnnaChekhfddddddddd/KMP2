# Лабораторна робота №2
# Комп'ютерне моделювання поширення інфекційного захворювання (SIR-модель)

import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable

# -------------------------------------------------------------
# 1. Дискретна SIR-модель
# -------------------------------------------------------------
def sir_model(N, S0, I0, R0, beta, gamma, T):
    """
    Дискретна SIR-модель для обмеженої популяції.

    N     - загальна чисельність популяції
    S0    - початкова кількість сприйнятливих
    I0    - початкова кількість інфікованих
    R0    - початкова кількість одужалих
    beta  - коефіцієнт передачі інфекції (1/день)
    gamma - коефіцієнт одужання (1/день)
    T     - кількість днів моделювання

    Повертає:
    t  - масив часу (0, 1, ..., T)
    S  - масив S(t)
    I  - масив I(t)
    R  - масив R(t)
    """

    if S0 + I0 + R0 != N:
        raise ValueError("Початкові значення S0 + I0 + R0 мають дорівнювати N")

    S = [S0]
    I = [I0]
    R = [R0]
    t_values = [0]

    for t in range(1, T + 1):
        S_t = S[-1]
        I_t = I[-1]
        R_t = R[-1]

        # нові зараження та одужання за один день
        new_inf = beta * S_t * I_t / N
        new_rec = gamma * I_t

        S_new = S_t - new_inf
        I_new = I_t + new_inf - new_rec
        R_new = R_t + new_rec

        S.append(S_new)
        I.append(I_new)
        R.append(R_new)
        t_values.append(t)

    return np.array(t_values), np.array(S), np.array(I), np.array(R)


# -------------------------------------------------------------
# 2. Основна програма
# -------------------------------------------------------------
def main():
    # ---------------------------------------------------------
    # 2. Параметри базового сценарію
    # ---------------------------------------------------------
    N = 1000
    I0 = 10
    R0 = 0
    S0 = N - I0 - R0

    T = 100

    beta_base = 0.3
    gamma_base = 0.1

    # ---------------------------------------------------------
    # 3. Один базовий сценарій: S(t), I(t), R(t)
    # ---------------------------------------------------------
    t_base, S_base, I_base, R_base = sir_model(N, S0, I0, R0, beta_base, gamma_base, T)

    total = S_base + I_base + R_base
    max_deviation = np.max(np.abs(total - N))
    print("Максимальне відхилення S+I+R від N у базовому сценарії:", max_deviation)

    plt.figure(figsize=(8, 5))
    plt.plot(t_base, S_base, label="S(t) — сприйнятливі")
    plt.plot(t_base, I_base, label="I(t) — інфіковані")
    plt.plot(t_base, R_base, label="R(t) — одужалі")

    plt.title(f"Динаміка S(t), I(t), R(t)\nN={N}, I0={I0}, β={beta_base}, γ={gamma_base}")
    plt.xlabel("t, день")
    plt.ylabel("Кількість осіб")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 4. Сімейство кривих I(t) при різних β
    # ---------------------------------------------------------
    betas = [0.1, 0.2, 0.3, 0.5]
    gamma_fixed = 0.1
    
    results_beta = []

    plt.figure(figsize=(8, 5))
    for beta in betas:
        t, S, I, R = sir_model(N, S0, I0, R0, beta, gamma_fixed, T)
        plt.plot(t, I, label=f"β = {beta}")

        I_max = I.max()
        t_max = t[I.argmax()]
        results_beta.append({"beta": beta, "gamma": gamma_fixed, "I_max": I_max, "t_max": t_max})

    plt.title(f"Сімейство кривих I(t) при різних β\nN={N}, I0={I0}, γ={gamma_fixed}")
    plt.xlabel("t, день")
    plt.ylabel("I(t), кількість інфікованих")
    plt.grid(True)
    plt.legend(title="Параметр β")
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 5. Сімейство кривих I(t) при різних γ
    # ---------------------------------------------------------
    gammas = [0.05, 0.1, 0.2, 0.3]
    beta_fixed = 0.3

    results_gamma = []

    plt.figure(figsize=(8, 5))
    for gamma in gammas:
        t, S, I, R = sir_model(N, S0, I0, R0, beta_fixed, gamma, T)
        plt.plot(t, I, label=f"γ = {gamma}")

        I_max = I.max()
        t_max = t[I.argmax()]
        results_gamma.append({"beta": beta_fixed, "gamma": gamma, "I_max": I_max, "t_max": t_max})

    plt.title(f"Сімейство кривих I(t) при різних γ\nN={N}, I0={I0}, β={beta_fixed}")
    plt.xlabel("t, день")
    plt.ylabel("I(t), кількість інфікованих")
    plt.grid(True)
    plt.legend(title="Параметр γ")
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 6. Діаграма I_max для β
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))

    beta_values = [r["beta"] for r in results_beta]
    Imax_values = [r["I_max"] for r in results_beta]

    plt.bar([str(b) for b in beta_values], Imax_values)
    plt.title("I_max при різних β")
    plt.xlabel("β (коефіцієнт передачі)")
    plt.ylabel("I_max, осіб")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 6b. Діаграма I_max для γ
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))

    gamma_values = [r["gamma"] for r in results_gamma]
    Imax_gamma_values = [r["I_max"] for r in results_gamma]

    plt.bar([str(g) for g in gamma_values], Imax_gamma_values)
    plt.title("I_max при різних γ")
    plt.xlabel("γ (коефіцієнт одужання)")
    plt.ylabel("I_max, осіб")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 7. Таблиця підсумків
    # ---------------------------------------------------------
    table = PrettyTable()
    table.field_names = ["№", "beta", "gamma", "I_max", "t_max"]

    all_results = results_beta + results_gamma

    for i, row in enumerate(all_results, start=1):
        table.add_row([
            i,
            row["beta"],
            row["gamma"],
            round(row["I_max"], 2),
            int(row["t_max"])
        ])

    print("\nПІДСУМКОВА ТАБЛИЦЯ СЦЕНАРІЇВ:")
    print(table)


# -------------------------------------------------------------
# Запуск
# -------------------------------------------------------------
if __name__ == "__main__":
    main()
