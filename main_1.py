import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from scipy.special import roots_legendre

def input_function():
    expr = input("f(x) = ")
    return expr

def create_function(expr):
    return lambda x: eval(expr, {'x': x,
                                 'cos': np.cos,
                                 'sin': np.sin,
                                 'tan': np.tan,
                                 'exp': np.exp,
                                 'log': np.log,
                                 'log10': np.log10,
                                 'sqrt': np.sqrt,
                                 'pi': np.pi,
                                 'e': np.e})

def rectangles(a, b, n, f, expr, method='mid'):
    h = (b - a) / n
    print(f"Шаг h = {h}")
    x = np.linspace(a, b, n + 1)
    x_dense = np.linspace(a, b, 1000)
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)

    if method == 'left':
        x_points = x[:-1]
        derivative = sp.diff(func_sym, x_sym, 1)
        derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
        derivative_values = derivative_func(x_dense)
        M = np.max(np.abs(derivative_values))
        R = (b - a) / 2 * h * M
    elif method == 'right':
        x_points = x[1:]
        derivative = sp.diff(func_sym, x_sym, 1)
        derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
        derivative_values = derivative_func(x_dense)
        M = np.max(np.abs(derivative_values))
        R = (b - a) / 2 * h * M
    elif method == 'mid':
        x_points = (x[:-1] + x[1:]) / 2
        derivative = sp.diff(func_sym, x_sym, 2)
        derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
        derivative_values = derivative_func(x_dense)
        M = np.max(np.abs(derivative_values))
        R = (b - a) / 24 * h ** 2 * M
    else:
        raise ValueError("Непрвильно введен флаг method!")

    result = h * np.sum(f(x_points))
    print(f"Метод прямоугольников ({method}): {result}")

    print(f"Остаточный член метода трапеций ≈ {R}")
    print(f"Максимум |f''(x)| на [{a}, {b}] = {M}")

    return result


def trapezoid(a, b, n, f, expr):
    h = (b - a) / n
    print(f"Шаг h = {h}")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    result = h * ((y[0] + y[-1]) / 2 + np.sum(y[1:-1]))
    print(f"Результат интегрирования методом трапеций = {result}")

    x_dense = np.linspace(a, b, 1000)
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)
    derivative = sp.diff(func_sym, x_sym, 2)
    #print(derivative)
    derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
    derivative_values = derivative_func(x_dense)
    M_2 = np.max(np.abs(derivative_values))


    R = - (b - a) / 12 * h ** 2 * M_2
    print(f"Остаточный член метода трапеций ≈ {R}")
    print(f"Максимум |f''(x)| на [{a}, {b}] = {M_2}")

    return result


def simpson(a, b, n, f, expr):
    if n % 2 != 0:
        raise ValueError("n должно быть чётным числом для метода Симпсона!")

    h = (b - a) / n
    print(f"Шаг h = {h}")
    x = np.linspace(a, b, n + 1)
    y = f(x)

    result = h / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:n:2]) + 2 * np.sum(y[2:n - 1:2]))
    print(f"Результат интегрирования методом Симпсона = {result}")

    x_dense = np.linspace(a, b, 1000)
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)
    derivative = sp.diff(func_sym, x_sym, 4)
    # print(derivative)
    derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
    derivative_values = derivative_func(x_dense)
    M_4 = np.max(np.abs(derivative_values))

    R = - (b - a) / 180 * h ** 4 * M_4
    print(f"Остаточный член метода Симпсона ≈ {R}")
    print(f"Максимум |f^(IV)(x)| на [{a}, {b}] = {M_4}")

    return result


def three_eighths(a, b, n, f, expr):
    if n % 3 != 0:
        raise ValueError("n должно быть кратно 3!")

    h = (b - a) / n
    print(f"Шаг h = {h}")
    x = np.linspace(a, b, n + 1)
    y = f(x)

    result = 3 * h / 8 * (y[0] + y[-1] + 3 * np.sum(y[1:-1]) + 2 * np.sum(y[3:n:3]) - 3 * np.sum(y[3:n:3]))
    print(f"Результат интегрирования методом 3/8 = {result}")

    x_dense = np.linspace(a, b, 1000)
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)
    derivative = sp.diff(func_sym, x_sym, 4)
    # print(derivative)
    derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
    derivative_values = derivative_func(x_dense)
    M_4 = np.max(np.abs(derivative_values))

    R = - (b - a) / 180 * h ** 4 * M_4
    print(f"Остаточный член метода 3/8 ≈ {R}")
    print(f"Максимум |f^(IV)(x)| на [{a}, {b}] = {M_4}")

    return result


def gauss(a, b, n, f):
    nodes, weights = roots_legendre(n)

    trans_nodes = [(b - a) / 2 * xi + (a + b) / 2 for xi in nodes]
    trans_weights = [(b - a) / 2 * wi for wi in weights]

    result = sum(w * f(x) for w, x in zip(trans_weights, trans_nodes))
    print(f"Результат интегрирования методом Гаусса (n={n}) = {result}")
    #print(f"Узлы: {nodes}")
    #print(f"Веса: {weights}")

    return result

def gauss_old(a, b, n, f, expr):
    x_dense = np.linspace(-1, 1, 1000)
    x_sym = sp.symbols('x')
    func_sym = sp.sympify(expr)
    derivative = sp.diff(func_sym, x_sym, n*2)
    # print(derivative)
    derivative_func = sp.lambdify(x_sym, derivative, 'numpy')
    derivative_values = derivative_func(x_dense)
    M = np.max(np.abs(derivative_values))

    if n == 4:
        nodes = [-0.86113631, -0.33998104, 0.33998104, 0.86113631]
        weights = [0.34785485, 0.65214515, 0.65214515, 0.34785485]

        R = 2.88 * 10**(-7) * M
    elif n == 5:
        nodes = [-0.90617985, -0.53846931, 0, 0.53846931, 0.90617985]
        weights = [0.23692689, 0.47862867, 0.56888889, 0.47862867, 0.23692689]

        R = 0.08 * 10 ** (-8) * M
    elif n == 7:
        nodes = [-0.94910791, -0.74153119, -0.40584515, 0, 0.40584515, 0.74153119, 0.94910791]
        weights = [0.12948497, 0.27970539, 0.38183005, 0.41795918, 0.38183005, 0.27970539, 0.12948497]

        R = 2.17 * 10 ** (-15) * M
    else:
        raise ValueError("n должно быть 4, 5 или 7 для метода Гаусса!")

    trans_nodes = [(b - a) / 2 * xi + (a + b) / 2 for xi in nodes]
    trans_weights = [(b - a) / 2 * wi for wi in weights]

    result = sum(w * f(x) for w, x in zip(trans_weights, trans_nodes))
    print(f"Результат интегрирования методом Гаусса (n={n}) = {result}")

    R_n = ((b - a) / 2)**(2*n) * R
    print(f"Остаточный член метода Гаусса ≈ {R_n}")
    print(f"Максимум |f^({n*2})(x)| на [{a}, {b}] = {M}")

    return result

expr = input_function()
f = create_function(expr)

n = int(input("Введите кол-во узлов n: "))
a = float(input("Введите a: "))
b = float(input("Введите b: "))
print()

try:
    rectangles(a, b, n, f, expr, 'mid')
    print()
    trapezoid(a, b, n, f, expr)
    print()
    simpson(a, b, n, f, expr)
    print()
    three_eighths(a, b, n, f, expr)
    print()
    gauss(a, b, n, f)
    print()
except Exception as e:
        print(f"Ошибка: {e}")

x = np.linspace(a, b, n + 1)
y = f(x)

x_dense = np.linspace(a, b, 1000)
y_true = f(x_dense)

plt.figure(figsize=(9, 6))
plt.scatter(x, y, color='red', label='Узлы интегрирования', zorder=5)
plt.plot(x_dense, y_true, label=f'f(x) = {expr}', linewidth=2)
plt.xlabel('Ось x')
plt.ylabel('Ось y')
plt.title('Интегрирование функции')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

#1.1052971
#-0.354722094383