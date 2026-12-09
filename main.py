from physics import resolver_problema, mostrar_resultados
from gui import mostrar_graficas




def main():
    # 1. Ejecutar los cálculos matemáticos y físicos
    resultados = resolver_problema()


    # 2. Mostrar los resultados numéricos
    mostrar_resultados(resultados)


    # 3. Representar las gráficas
    mostrar_graficas(resultados)




if __name__ == "__main__":
    main()
