import numpy as np


# 1. SISTEMAS DE ECUACIONES LINEALES

def my_Gauss(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    Ab = np.column_stack((A, b))

    for k in range(n):
        fila = k + np.argmax(np.abs(Ab[k:, k]))
        Ab[[k, fila]] = Ab[[fila, k]]
        if abs(Ab[k, k]) < 1e-14:
            raise ValueError("Matriz singular")
        for i in range(k+1, n):
            factor = Ab[i, k] / Ab[k, k]
            Ab[i] -= factor * Ab[k]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:])) / Ab[i, i]
    return x


def _precondicionar_sistema(A, b):
    A = np.array(A, dtype=float)
    esc = np.max(np.abs(A), axis=0)
    esc[esc == 0] = 1
    return A / esc, np.array(b, dtype=float), esc


def my_Jacobi(A, b, tol=1e-9, max_iter=400):
    A, b, esc = _precondicionar_sistema(A, b)
    D = np.diag(A)
    if np.any(np.abs(D) < 1e-14):
        raise ValueError("Hay ceros en la diagonal")

    R = A - np.diag(D)
    valores = np.linalg.eigvals(np.diag(1/D) @ A)
    omega = 1 / max(np.real(valores)) if max(np.real(valores)) > 1 else 1
    x = np.zeros(len(b))

    for k in range(max_iter):
        x_nuevo = (1-omega)*x + omega*(b-R@x)/D
        if np.max(np.abs(x_nuevo-x)) < tol:
            x = x_nuevo
            break
        x = x_nuevo
    return x / esc


def my_Gauss_Seidel(A, b, tol=1e-10, max_iter=500):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    diagonal = np.abs(np.diag(A))
    resto = np.sum(np.abs(A), axis=1) - diagonal

    if np.any(diagonal <= resto):
        b, A = A.T @ b, A.T @ A

    DL = np.tril(A)
    U = np.triu(A, 1)
    x = np.zeros(len(b))

    for k in range(max_iter):
        x_nuevo = np.linalg.solve(DL, b-U@x)
        if np.max(np.abs(x_nuevo-x)) < tol:
            x = x_nuevo
            break
        x = x_nuevo
    return x

my_GaussSeidel = my_Gauss_Seidel


# 2. REGRESIÓN LINEAL

def my_regression(x, y):
    X = np.column_stack((x, np.ones(len(x))))
    m, n = np.linalg.lstsq(X, y, rcond=None)[0]
    return m, n


# 3. INTERPOLACIÓN POLINÓMICA

def my_vandermonte(x_datos, y_datos, x_eval):
    escalar = np.isscalar(x_eval)
    x_datos = np.array(x_datos, dtype=float)
    potencias = np.arange(len(x_datos)-1, -1, -1)
    V = x_datos[:, None] ** potencias
    coef = np.linalg.solve(V, y_datos)
    x_eval = np.atleast_1d(x_eval)
    resultado = x_eval[:, None] ** potencias @ coef
    return resultado[0] if escalar else resultado


def my_lagrange(x_datos, y_datos, x_eval):
    escalar = np.isscalar(x_eval)
    x_datos = np.array(x_datos, dtype=float)
    y_datos = np.array(y_datos, dtype=float)
    x_eval = np.atleast_1d(x_eval)
    resultado = np.zeros(len(x_eval))

    for i in range(len(x_datos)):
        L = np.ones(len(x_eval))
        for j in range(len(x_datos)):
            if i != j:
                L *= (x_eval-x_datos[j]) / (x_datos[i]-x_datos[j])
        resultado += y_datos[i]*L

    return resultado[0] if escalar else resultado


# 4. ECUACIONES NO LINEALES

def my_newton(f, df, x0, tol=1e-9, max_iter=100):
    x = float(x0)
    for k in range(max_iter):
        if abs(f(x)) < tol:
            break
        if df(x) == 0:
            raise ZeroDivisionError("Derivada nula")
        x -= f(x)/df(x)
    return x


def my_biseccion(f, a, b, tol=1e-9, max_iter=100):
    fa, fb = f(a), f(b)
    if fa*fb > 0:
        raise ValueError("No hay cambio de signo")

    for k in range(max_iter):
        medio = (a+b)/2
        fm = f(medio)
        if abs(fm) < tol or (b-a)/2 < tol:
            break
        if fa*fm < 0:
            b = medio
        else:
            a, fa = medio, fm
    return medio


# 5. DERIVACIÓN NUMÉRICA

def my_trespuntos(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    h = x[1]-x[0]

    if len(x) < 3 or not np.allclose(np.diff(x), h):
        raise ValueError("Se necesitan tres puntos igualmente separados")

    dy = np.zeros(len(y))
    dy[0] = (-3*y[0]+4*y[1]-y[2])/(2*h)
    dy[1:-1] = (y[2:]-y[:-2])/(2*h)
    dy[-1] = (3*y[-1]-4*y[-2]+y[-3])/(2*h)
    return dy


# 6. INTEGRACIÓN NUMÉRICA

def my_trapecio(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    return np.sum((y[:-1]+y[1:])*np.diff(x)/2)


def my_simpson(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    n = len(x)-1

    if n < 1 or not np.allclose(np.diff(x), np.diff(x)[0]):
        raise ValueError("Se necesitan puntos igualmente separados")

    h = (x[-1]-x[0])/n
    if n % 2 == 0:
        return h/3 * (y[0]+y[-1]+4*np.sum(y[1:-1:2])+2*np.sum(y[2:-1:2]))

    suma = y[0]+y[-2]+4*np.sum(y[1:-1:2])+2*np.sum(y[2:-2:2])
    return h/3*suma + h*(y[-2]+y[-1])/2