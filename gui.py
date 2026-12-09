import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, TextBox




def mostrar_graficas(r):


    # ==========================================
    # 1. CREAR LA VENTANA PRINCIPAL
    # ==========================================


    fig = plt.figure(figsize=(13, 8))
    fig.canvas.manager.set_window_title("Dashboard de aterrizaje")


    # Área principal de las gráficas
    ax = fig.add_axes([0.08, 0.15, 0.58, 0.75])


    # Segundo eje para la aceleración
    ax_acc = fig.add_axes([0.08, 0.15, 0.58, 0.30])
    ax_acc.set_visible(False)


    # Panel de botones
    ax_botones = fig.add_axes([0.73, 0.65, 0.22, 0.22])


    # Panel de resultados
    ax_texto = fig.add_axes([0.72, 0.15, 0.25, 0.35])
    ax_texto.axis("off")


    # ==========================================
    # 2. CREAR LOS RADIOBUTTONS
    # ==========================================


    botones = RadioButtons(
        ax_botones,
        ("Aproximación", "Atmósfera", "Frenado")
    )


    # ==========================================
    # 3. CASILLA PARA INTRODUCIR EL ÁNGULO
    # ==========================================


    ax_angulo = fig.add_axes([0.75, 0.52, 0.19, 0.06])


    caja_angulo = TextBox(
        ax_angulo,
        "Ángulo (°): ",
        initial="3.0"
    )


    angulo_usuario = [3.0]


    # ==========================================
    # 4. MOSTRAR RESULTADOS NUMÉRICOS
    # ==========================================


    def mostrar_resultados(vista):


        ax_texto.clear()
        ax_texto.axis("off")


        if vista == "Aproximación":


            texto = (
                "RESULTADOS DE APROXIMACIÓN\n\n"
                f"Carga morro: {r['gauss'][0]:.1f} N\n"
                f"Carga principal izq.: {r['gauss'][1]:.1f} N\n"
                f"Carga principal der.: {r['gauss'][2]:.1f} N\n\n"
                f"Ángulo calculado: {r['angulo']:.2f}°\n"
                f"Ángulo introducido: {angulo_usuario[0]:.2f}°"
            )


        elif vista == "Atmósfera":


            texto = (
                "RESULTADOS ATMOSFÉRICOS\n\n"
                f"Altitud de decisión: {r['altura_decision']:.1f} m\n\n"
                f"Viento interpolado: {r['v_lagrange']:.2f} m/s"
            )


        else:


            texto = (
                "RESULTADOS DE FRENADO\n\n"
                f"Tiempo de taxi: {r['t_newton']:.2f} s\n\n"
                f"Distancia: {r['distancia_trapecio']:.2f} m\n\n"
                f"Desaceleración máxima: "
                f"{r['aceleracion_max_my']:.2f} m/s²"
            )


        ax_texto.text(
            0, 1, texto,
            va="top",
            fontsize=10
        )


    # ==========================================
    # 5. VISTA DE APROXIMACIÓN
    # ==========================================


    def aproximacion():


        ax.clear()
        ax_acc.set_visible(False)


        # Datos del ILS
        ax.scatter(
            r["x_ils"],
            r["h_ils"],
            s=12,
            label="Datos ILS"
        )


        # Recta de regresión calculada
        ax.plot(
            r["x_ils"],
            r["m_my"] * r["x_ils"] + r["n_my"],
            "r",
            label="Regresión lineal"
        )


        # Recta modificable mediante el ángulo
        pendiente = np.tan(np.radians(angulo_usuario[0]))


        recta = pendiente * np.abs(r["x_ils"]) + 15


        ax.plot(
            r["x_ils"],
            recta,
            "g--",
            label="Recta introducida"
        )


        ax.set_title("APROXIMACIÓN ILS")
        ax.set_xlabel("Distancia a pista (m)")
        ax.set_ylabel("Altitud (m)")
        ax.grid()
        ax.legend()


        mostrar_resultados("Aproximación")


    # ==========================================
    # 6. VISTA DE ATMÓSFERA
    # ==========================================


    def atmosfera():


        ax.clear()
        ax_acc.set_visible(False)


        # Perfil de viento interpolado
        ax.plot(
            r["curva_lagrange"],
            r["h_eval"],
            label="Interpolación de Lagrange"
        )


        # Mediciones originales
        ax.scatter(
            r["viento"],
            r["alturas"],
            label="Datos medidos"
        )


        # Punto rojo a 60 metros
        ax.plot(
            r["viento_decision"],
            r["altura_decision"],
            "ro",
            markersize=8,
            label="Viento a 60 m"
        )


        ax.set_title("PERFIL DE VIENTO")
        ax.set_xlabel("Velocidad del viento (m/s)")
        ax.set_ylabel("Altitud (m)")
        ax.grid()
        ax.legend()


        mostrar_resultados("Atmósfera")


    # ==========================================
    # 7. VISTA DE FRENADO
    # ==========================================


    # ==========================================


    def frenado():


        ax.clear()
        ax_acc.clear()


        # Colocar las dos gráficas
        ax.set_position([0.08, 0.56, 0.58, 0.34])
        ax_acc.set_position([0.08, 0.13, 0.58, 0.30])


        ax_acc.set_visible(True)


        # Gráfica de velocidad
        ax.plot(
            r["tiempo"],
            r["velocidad"],
            label="Velocidad"
        )


        # Área de distancia integrada
        ax.fill_between(
            r["tiempo"],
            r["velocidad"],
            0,
            alpha=0.25,
            label="Distancia integrada"
        )


        # Tiempo de taxi de Newton
        ax.axvline(
            r["t_newton"],
            color="red",
            linestyle="--",
            label="Tiempo de taxi"
        )


        ax.set_title("VELOCIDAD DURANTE EL FRENADO")
        ax.set_ylabel("Velocidad (m/s)")
        ax.grid()
        ax.legend()


        # Aceleración: mostrar solo mientras el avión se mueve
        mascara = r["velocidad"] > 0


        ax_acc.plot(
            r["tiempo"][mascara],
            r["aceleracion_my"][mascara],
            color="green",
            label="Aceleración"
        )


        # Límite de desaceleración
        ax_acc.axhline(
            -2.94,
            color="red",
            linestyle="--",
            label="Límite -0.3g"
        )


        ax_acc.set_xlabel("Tiempo (s)")
        ax_acc.set_ylabel("Aceleración (m/s²)")
        ax_acc.grid()
        ax_acc.legend()


        mostrar_resultados("Frenado")




    # ==========================================
    # 8. CAMBIAR ENTRE LAS TRES VISTAS
    # ==========================================


    def cambiar_vista(etiqueta):


        if etiqueta == "Aproximación":
            aproximacion()


        elif etiqueta == "Atmósfera":
            atmosfera()


        elif etiqueta == "Frenado":
            frenado()


        fig.canvas.draw_idle()


    # ==========================================
    # 9. ACTUALIZAR EL ÁNGULO INTRODUCIDO
    # ==========================================


    def actualizar_angulo(texto):


        try:
            valor = float(texto)


            if 0 < valor < 90:


                angulo_usuario[0] = valor


                # Si estamos en aproximación,
                # actualizar inmediatamente la recta
                if botones.value_selected == "Aproximación":
                    aproximacion()


                fig.canvas.draw_idle()


                print("Nuevo ángulo:", valor, "grados")


            else:
                print("Introduce un ángulo entre 0 y 90 grados.")


        except ValueError:
            print("Introduce un número válido.")


    # Activar los controles
    botones.on_clicked(cambiar_vista)
    caja_angulo.on_submit(actualizar_angulo)


    # Mostrar la primera vista
    aproximacion()


    plt.show()
