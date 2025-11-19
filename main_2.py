import math
import numpy as np
import sympy as sp


def input_function():
    return input("f(x) = ")


def create_function(expr):
    return lambda x: eval(expr, {'x': x, 'cos': np.cos, 'sin': np.sin, 'tan': np.tan,
                                 'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt,
                                 'pi': np.pi, 'e': np.e})


def get_max_derivative(expr, order, a, b):
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)
    derivative = sp.diff(func_sym, x_sym, order)
    derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
    x_dense = np.linspace(a, b, 1000)
    return np.max(np.abs(derivative_func(x_dense)))


def trapezoid_integral(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * ((y[0] + y[-1]) / 2 + np.sum(y[1:-1]))


def simpson_integral(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:n:2]) + 2 * np.sum(y[2:n - 1:2]))


def method_1_trapezoid(f, expr, a, b, eps):
    M2 = get_max_derivative(expr, 2, a, b)
    h_opt = math.sqrt(12 * eps / ((b - a) * M2))
    #print(f"Трапеция, оптим. шаг: {h_opt}")
    n = max(2, math.ceil((b - a) / h_opt))
    h = (b - a) / n
    #print(f"Трапеция, шаг: {h}")
    therror = ((b - a) * h ** 2 / 12) * M2
    return trapezoid_integral(f, a, b, n), n, therror


def method_2_trapezoid(f, a, b, eps, k=50):
    n = 1
    T_prev = trapezoid_integral(f, a, b, n)

    for i in range(k):
        n *= 2
        T_curr = trapezoid_integral(f, a, b, n)
        if abs(T_curr - T_prev) < 3 * eps:
            therror = abs(T_curr - T_prev) / 3
            return T_curr, n, therror
        T_prev = T_curr

    therror = abs(T_curr - T_prev) / 3
    print(f"Достигнут максимум итераций ({k})")
    return T_curr, n, therror


def method_1_simpson(f, expr, a, b, eps):
    M4 = get_max_derivative(expr, 4, a, b)
    h_opt = (180 * eps / ((b - a) * M4)) ** 0.25
    # print(f"Симпсон, оптим шаг: {h_opt}")
    n = max(2, math.ceil((b - a) / h_opt))
    if n % 2 == 1: n += 1
    h = (b - a) / n
    # print(f"Трапеция, шаг: {h}")
    therror = ((b - a) * h ** 4 / 180) * M4
    return simpson_integral(f, a, b, n), n, therror


def method_2_simpson(f, a, b, eps, k=50):
    n = 2
    S_prev = simpson_integral(f, a, b, n)

    for i in range(k):
        n *= 2
        S_curr = simpson_integral(f, a, b, n)
        if abs(S_curr - S_prev) < 16 * eps:
            therror = abs(S_curr - S_prev) / 16
            return S_curr, n, therror
        S_prev = S_curr

    therror = abs(S_curr - S_prev) / 16
    print(f"Достигнут максимум итераций ({k})")
    return S_curr, n, therror


def exact_value(expr, a, b):
    try:
        x = sp.symbols('x')
        integral = sp.integrate(sp.sympify(expr), (x, a, b))
        return float(integral.evalf())
    except:
        return None

expr = input_function()
f = create_function(expr)
a = float(input("Введите a: "))
b = float(input("Введите b: "))
eps = float(eval(input("Введите ε: ")))
k = int(input("Введите k (максимальное кол-во итераций): "))

exact = exact_value(expr, a, b)
print(f"\nТочное значение: {exact:.10f}")

print("\nРезультаты:\n")

res1, n1, R1 = method_1_trapezoid(f, expr, a, b, eps)
print(f"Трапеций (оценка): {res1:.10f}, n={n1}")
print(f"  Погрешность: {R1:.2e}")

res2, n2, R2 = method_2_trapezoid(f, a, b, eps, k)
print(f"Трапеций (удвоение): {res2:.10f}, n={n2}")
print(f"  Погрешность: {R2:.2e}")

res3, n3, R3 = method_1_simpson(f, expr, a, b, eps)
print(f"Симпсон (оценка): {res3:.10f}, n={n3}")
print(f"  Погрешность: {R3:.2e}")

res4, n4, R4 = method_2_simpson(f, a, b, eps, k)
print(f"Симпсон (удвоение): {res4:.10f}, n={n4}")
print(f"  Погрешность: {R4:.2e}")

