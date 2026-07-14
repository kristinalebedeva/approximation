import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import curve_fit


# 1. Генерация выборки
def generate_sample(n, A, a, lambda_):
    samples = []
    for i in range(len(A)):
        n_i = int(n * A[i])
        sample = norm.rvs(loc=a[i], scale=lambda_[i], size=n_i)
        samples.extend(sample)
    return np.sort(np.array(samples))


n = 200
A = [0.5, 0.5]
a = [4, 10]
lambda_ = [1, 2]  # стандартные отклонения

X = generate_sample(n, A, a, lambda_)


# 2. Формирование локальных оценок логарифма плотности
def local_estimates(x):
    n = len(x)
    xv = [(x[i] + x[i + 1]) / 2 for i in range(n - 1)]
    S = [x[i + 1] - x[i] for i in range(n - 1)]

    M_lnS = -np.sum(1 / np.arange(1, n + 1)) - 0.57722  # ψ(1) - ψ(n+1)

    ln_fv = [M_lnS - np.log(S[i]) for i in range(n - 1)]
    return np.array(xv), np.array(ln_fv)


xv, ln_fv = local_estimates(X)


# 3. Аппроксимация логарифма плотности полиномом
def polynomial(x, *coeffs):
    return sum(c * x ** i for i, c in enumerate(coeffs))


# Оптимальная степень полинома с помощью критерия Маллоуса
best_degree = 0
best_cm = float('inf')
sigma2 = np.sum(1 / np.arange(1, n + 1) ** 2)

for degree in range(1, 6):
    popt, _ = curve_fit(polynomial, xv, ln_fv, p0=[1] * (degree + 1))
    y_pred = polynomial(xv, *popt)

    residuals = ln_fv - y_pred
    cm = np.mean(residuals ** 2) - (1 - 2 * (degree + 1) / n) * sigma2

    if abs(cm) < abs(best_cm):
        best_cm = cm
        best_degree = degree
        best_popt = popt

print(f"Оптимальная степень полинома: {best_degree}")


# Аппроксимация с оптимальной степенью
def approx_pdf(x):
    return np.exp(polynomial(x, *best_popt))


# Истинная плотность
def true_pdf(x):
    return 0.5 * norm.pdf(x, 4, 1) + 0.5 * norm.pdf(x, 10, 2)


x_plot = np.linspace(0, 16, 500)
plt.figure(figsize=(12, 6))

# График логарифма плотности
plt.subplot(1, 2, 1)
plt.scatter(xv, ln_fv, color='red', s=10, label='Локальные оценки')
plt.plot(x_plot, np.log(true_pdf(x_plot)), color='blue', label='Истинный логарифм')
plt.plot(x_plot, polynomial(x_plot, *best_popt), color='green', label='Аппроксимация')
plt.xlabel('x')
plt.ylabel('log f(x)')
plt.title('Логарифм плотности вероятности')
plt.legend()

# График плотности
plt.subplot(1, 2, 2)
plt.plot(x_plot, true_pdf(x_plot), color='blue', label='Истинная плотность')
plt.plot(x_plot, approx_pdf(x_plot), color='green', label='Аппроксимированная')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Плотность вероятности')
plt.legend()

plt.tight_layout()
plt.show()
