import importlib.util
from pathlib import Path


import numpy as np


# math.py tiene el mismo nombre que el módulo estándar de Python.
# Se carga con un alias para evitar conflictos con la librería estándar.
_ruta_math = Path(__file__).with_name("math.py")
_spec = importlib.util.spec_from_file_location("metodos_matematicos", _ruta_math)
ml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ml)




def resolver_problema():
    """Ejecuta los cálculos matemáticos y físicos del problema de aterrizaje."""


    # DATOS DEL PROBLEMA
    np.random.seed(42)


    matriz = np.array([
        [1.0, 1.0, 1.0],
        [3.2, 20.1, 20.1],
        [0.0, 4.5, -4.5]
    ])


    cargas = np.array([75000 * 9.81, 13600000.0, 0.0])


    x_ils = np.linspace(-10000, -500, 200)
    h_ils = 0.0524 * np.abs(x_ils) + 15 + np.random.normal(0, 8, 200)


    alturas = np.array([0, 50, 100, 200, 500, 1000], dtype=float)
    viento = np.array([2.1, 4.5, 7.2, 8.5, 12.0, 15.3])
    altura_decision = 60.0


    # Interpolación lineal del viento a 60 metros
    viento_decision = np.interp(
        altura_decision,
        alturas,
        viento
    )


    tiempo = np.linspace(0, 35, 1000)
    velocidad = 70 * np.exp(-0.04 * tiempo) - 1.2 * tiempo
    velocidad[velocidad < 0] = 0


    # 1. SISTEMAS LINEALES
    gauss = ml.my_Gauss(matriz, cargas)
    jacobi = ml.my_Jacobi(matriz, cargas)
    seidel = ml.my_Gauss_Seidel(matriz, cargas)
    numpy_solve = np.linalg.solve(matriz, cargas)
    numpy_lu = np.linalg.solve(matriz, cargas)


    # 2. REGRESIÓN LINEAL
    m_my, n_my = ml.my_regression(x_ils, h_ils)
    m_np, n_np = np.polyfit(x_ils, h_ils, 1)
    angulo = np.degrees(np.arctan(abs(m_my)))


    # 3. INTERPOLACIÓN
    h_eval = np.linspace(0, 1000, 300)
    v_vand = ml.my_vandermonte(alturas, viento, altura_decision)
    v_lagrange = ml.my_lagrange(alturas, viento, altura_decision)


    coeficientes = np.polyfit(alturas, viento, len(alturas) - 1)
    v_numpy = np.polyval(coeficientes, altura_decision)
    curva_numpy = np.polyval(coeficientes, h_eval)
    curva_vand = ml.my_vandermonte(alturas, viento, h_eval)
    curva_lagrange = ml.my_lagrange(alturas, viento, h_eval)


    # 4. ECUACIÓN NO LINEAL: velocidad igual a velocidad de rodaje
    v_taxi = 15.0


    def f(t):
        return 70 * np.exp(-0.04*t) - 1.2*t - v_taxi


    def df(t):
        return -2.8 * np.exp(-0.04*t) - 1.2


    t_newton = ml.my_newton(f, df, 10.0)
    t_biseccion = ml.my_biseccion(f, 0.0, 35.0)


    t_malla = np.linspace(0, 35, 100000)
    valores = 70 * np.exp(-0.04*t_malla) - 1.2*t_malla - v_taxi
    t_numpy = t_malla[np.argmin(np.abs(valores))]


    # 5. DERIVACIÓN
    aceleracion_my = ml.my_trespuntos(tiempo, velocidad)
    aceleracion_numpy = np.gradient(velocidad, tiempo)
    mascara = velocidad > 0
    aceleracion_max_my = np.max(np.abs(aceleracion_my[mascara]))
    aceleracion_max_numpy = np.max(np.abs(aceleracion_numpy[mascara]))


    # 6. INTEGRACIÓN: distancia recorrida durante el frenado
    distancia_trapecio = ml.my_trapecio(tiempo, velocidad)
    distancia_simpson = ml.my_simpson(tiempo, velocidad)
    if hasattr(np, "trapezoid"):
        distancia_numpy = np.trapezoid(velocidad, tiempo)
    else:
        distancia_numpy = np.trapz(velocidad, tiempo)


    return locals()




def mostrar_resultados(r):
    print("\n--- 1. SISTEMAS LINEALES ---")
    print("Gauss propio:         ", r["gauss"])
    print("Jacobi propio:        ", r["jacobi"])
    print("Gauss-Seidel propio:  ", r["seidel"])
    print("NumPy solve:          ", r["numpy_solve"])
    print("NumPy LU interno:     ", r["numpy_lu"])


    print("\n--- 2. REGRESIÓN LINEAL ---")
    print("Pendiente propia:", r["m_my"])
    print("Ordenada propia: ", r["n_my"])
    print("Pendiente NumPy: ", r["m_np"])
    print("Ordenada NumPy:  ", r["n_np"])
    print("Ángulo de la senda:", r["angulo"], "grados")


    print("\n--- 3. INTERPOLACIÓN ---")
    print("Vandermonde propio:", r["v_vand"])
    print("Lagrange propio:   ", r["v_lagrange"])
    print("Interpolación NumPy:", r["v_numpy"])


    print("\n--- 4. ECUACIÓN NO LINEAL ---")
    print("Newton:    ", r["t_newton"], "s")
    print("Bisección: ", r["t_biseccion"], "s")
    print("NumPy (malla):", r["t_numpy"], "s")


    print("\n--- 5. DERIVACIÓN ---")
    print("Desaceleración máxima propia:", r["aceleracion_max_my"], "m/s²")
    print("Desaceleración máxima NumPy: ", r["aceleracion_max_numpy"], "m/s²")


    print("\n--- 6. INTEGRACIÓN ---")
    print("Trapecio propio:", r["distancia_trapecio"], "m")
    print("Simpson propio: ", r["distancia_simpson"], "m")
    print("NumPy:          ", r["distancia_numpy"], "m")


     # ==========================================
    # 7. EVALUACIÓN FÍSICA DEL ATERRIZAJE
    # ==========================================


    print("\n--- EVALUACIÓN FÍSICA DEL ATERRIZAJE ---")


    # Comprobar el ángulo de aproximación
    if abs(r["angulo"] - 3.0) < 0.5:
        print("APROXIMACIÓN: El ángulo está próximo a los 3 grados.")
    else:
        print("APROXIMACIÓN: El ángulo se aleja de los 3 grados.")


    # Comprobar la desaceleración
    if r["aceleracion_max_my"] <= 2.94:
        print("FRENADO: La desaceleración está dentro del límite de 0.3g.")
    else:
        print("FRENADO: La desaceleración supera el límite de 0.3g.")


    # Mostrar información del frenado
    print(f"Tiempo hasta velocidad de taxi: {r['t_newton']:.2f} s")
    print(f"Distancia total de frenado: {r['distancia_trapecio']:.2f} m")


    print("\nLa seguridad de la distancia de frenado")
    print("debe comprobarse con la longitud disponible de pista.")
