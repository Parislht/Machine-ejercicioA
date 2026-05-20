import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# DATASET DEL EJERCICIO A
# ============================================================

datos_viviendas = {
    "area_m2": [95, 123, 118, 96, 182, 86, 63, 193, 155, 128, 195, 115, 105, 140],
    "habitaciones": [4, 2, 2, 4, 4, 4, 2, 2, 2, 2, 5, 5, 3, 3],
    "antiguedad_anios": [13, 14, 22, 8, 19, 5, 7, 3, 29, 3, 18, 22, 10, 6],
    "distancia_km": [12.5, 8.0, 15.0, 5.5, 9.0, 3.5, 18.0, 4.0, 22.0, 6.5, 7.5, 20.0, 2.0, 14.0],
    "precio_usd": [171600, 216200, 196900, 190200, 305700, 180100, 133600, 320000, 242700, 216800, 357400, 219800, 198500, 241300],
}

df = pd.DataFrame(datos_viviendas)

# Variable objetivo binaria para la Parte 2:
# 1 = PREMIUM si precio > 200000
# 0 = ESTÁNDAR si precio <= 200000
df["y_bin"] = (df["precio_usd"] > 200000).astype(int)

columnas_entrada = ["area_m2", "habitaciones", "antiguedad_anios", "distancia_km"]


# ============================================================
# FUNCIONES DE PREPROCESAMIENTO
# ============================================================

def normalizacion(dataset):
    dataset_normalizado = dataset.copy()

    dataset_normalizado[columnas_entrada] = (
        dataset[columnas_entrada] - dataset[columnas_entrada].mean()
    ) / dataset[columnas_entrada].std(ddof=0)

    return dataset_normalizado


def matrizX(dataset_normalizado):
  
    x = dataset_normalizado[columnas_entrada].copy()
    x.insert(0, "x0", 1)

    return x


def normalizar_nueva_vivienda(nueva_vivienda):
    nueva_vivienda_normalizada = (
        nueva_vivienda - df[columnas_entrada].mean()
    ) / df[columnas_entrada].std(ddof=0)

    nueva_vivienda_normalizada.insert(0, "x0", 1)

    return nueva_vivienda_normalizada


# ============================================================
# FUNCIONES PARA REGRESIÓN LINEAL
# ============================================================

def pesos_ecuacion_normal(x, y):
    x_matriz = x.to_numpy(dtype=float)
    y_vector = y.to_numpy(dtype=float)

    xt = x_matriz.T
    resultado = np.linalg.inv(xt @ x_matriz) @ xt @ y_vector

    return pd.DataFrame({"variable": x.columns, "peso": resultado})


def predecir(x, pesos_actuales):

    return x @ pesos_actuales


def calcular_mse(y_real, y_predicho):

    errores = y_real - y_predicho
    return np.mean(errores ** 2)


def calcular_rmse(y_real, y_predicho):
  
    return np.sqrt(calcular_mse(y_real, y_predicho))


def gradiente_lineal(x, y_real, y_predicho):

    m = len(y_real)
    errores = y_predicho - y_real

    return (2 / m) * (x.T @ errores)


def gradient_descent_lineal(x, y, pesos_iniciales, learning_rate, epocas):
    x_matriz = x.to_numpy(dtype=float)
    y_vector = y.to_numpy(dtype=float)
    pesos_actuales = np.array(pesos_iniciales, dtype=float)

    historial_mse = []

    for _ in range(epocas):
        predicciones = predecir(x_matriz, pesos_actuales)
        gradientes = gradiente_lineal(x_matriz, y_vector, predicciones)

        pesos_actuales = pesos_actuales - learning_rate * gradientes

        predicciones_actualizadas = predecir(x_matriz, pesos_actuales)
        mse = calcular_mse(y_vector, predicciones_actualizadas)
        historial_mse.append(mse)

    return pd.DataFrame({"variable": x.columns, "peso": pesos_actuales}), historial_mse


def graficar_mse(historial_mse, intervalo=500, nombre_archivo="evolucion_mse.png"):
    epocas = np.arange(intervalo, len(historial_mse) + 1, intervalo)
    mse_intervalos = [historial_mse[epoca - 1] for epoca in epocas]

    plt.figure(figsize=(8, 5))
    plt.plot(epocas, mse_intervalos, marker="o")
    plt.title("Evolución del MSE")
    plt.xlabel("Épocas")
    plt.ylabel("MSE")
    plt.grid(True)
    plt.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(nombre_archivo, dpi=150)
    plt.close()

    return pd.DataFrame({"epoca": epocas, "mse": mse_intervalos})


# ============================================================
# FUNCIONES PARA REGRESIÓN LOGÍSTICA
# ============================================================

def sigmoide(z):
    
    return 1 / (1 + np.exp(-z))


def calcular_binary_cross_entropy(y_real, probabilidades):

    epsilon = 1e-15
    probabilidades = np.clip(probabilidades, epsilon, 1 - epsilon)

    return -np.mean(
        y_real * np.log(probabilidades)
        + (1 - y_real) * np.log(1 - probabilidades)
    )


def calcular_accuracy(y_real, clases_predichas):
 
    return np.mean(clases_predichas == y_real)


def calcular_matriz_confusion(y_real, clases_predichas):
    y_real = np.array(y_real)
    clases_predichas = np.array(clases_predichas)

    tn = np.sum((y_real == 0) & (clases_predichas == 0))
    fp = np.sum((y_real == 0) & (clases_predichas == 1))
    fn = np.sum((y_real == 1) & (clases_predichas == 0))
    tp = np.sum((y_real == 1) & (clases_predichas == 1))

    matriz = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Real 0 ESTÁNDAR", "Real 1 PREMIUM"],
        columns=["Predicho 0 ESTÁNDAR", "Predicho 1 PREMIUM"]
    )

    return matriz


def regresion_logistica_gd(x, y, pesos_iniciales, learning_rate, epocas):

    x_matriz = x.to_numpy(dtype=float)
    y_vector = y.to_numpy(dtype=float)
    pesos_actuales = np.array(pesos_iniciales, dtype=float)

    historial_bce = []
    m = len(y_vector)

    for _ in range(epocas):
        # Forward pass: z = Xw, p = sigmoid(z)
        probabilidades = sigmoide(predecir(x_matriz, pesos_actuales))

        # Gradiente de BCE para regresión logística
        gradientes = (1 / m) * (x_matriz.T @ (probabilidades - y_vector))

        # Actualización de pesos
        pesos_actuales = pesos_actuales - learning_rate * gradientes

        # Cálculo de la pérdida después de actualizar
        probabilidades_actualizadas = sigmoide(predecir(x_matriz, pesos_actuales))
        bce = calcular_binary_cross_entropy(y_vector, probabilidades_actualizadas)
        historial_bce.append(bce)

    # Resultados finales
    probabilidades_finales = sigmoide(predecir(x_matriz, pesos_actuales))
    clases_predichas = (probabilidades_finales >= 0.5).astype(int)
    accuracy = calcular_accuracy(y_vector, clases_predichas)

    return (
        pd.DataFrame({"variable": x.columns, "peso": pesos_actuales}),
        historial_bce,
        probabilidades_finales,
        clases_predichas,
        accuracy,
    )


def entrenar_modelo_logistico(nombre_modelo, x_modelo, y_bin, learning_rate=0.01, epocas=2000):

    pesos_iniciales = np.zeros(x_modelo.shape[1])

    pesos_modelo, historial_bce, probabilidades, clases, accuracy = regresion_logistica_gd(
        x_modelo,
        y_bin,
        pesos_iniciales,
        learning_rate,
        epocas,
    )

    return {
        "modelo": nombre_modelo,
        "pesos": pesos_modelo,
        "historial_bce": historial_bce,
        "probabilidades": probabilidades,
        "clases": clases,
        "accuracy": accuracy,
        "bce_final": historial_bce[-1],
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # PARTE 1.2 - ÍTEM 4: PREPROCESAMIENTO
    # ========================================================

    print("Dataset original:")
    print(df)

    print("\nResumen estadístico de variables de entrada:")
    print(df[columnas_entrada].describe())

    df_normalizado = normalizacion(df)

    print("\nDataset normalizado con z-score:")
    print(df_normalizado)

    x = matrizX(df_normalizado)

    print("\nMatriz X:")
    print(x)

    y = df_normalizado["precio_usd"]

    # ========================================================
    # PARTE 1.2 - ÍTEM 5: ECUACIÓN NORMAL
    # ========================================================

    resultado_pesos_normal = pesos_ecuacion_normal(x, y)

    print("\nPesos de la regresión usando ecuación normal:")
    print(resultado_pesos_normal)

    x_matriz = x.to_numpy(dtype=float)
    y_vector = y.to_numpy(dtype=float)

    pesos_normal = resultado_pesos_normal["peso"].to_numpy(dtype=float)
    predicciones_normal = predecir(x_matriz, pesos_normal)

    mse_normal = calcular_mse(y_vector, predicciones_normal)
    rmse_normal = calcular_rmse(y_vector, predicciones_normal)

    # ========================================================
    # PARTE 1.2 - ÍTEM 6: GRADIENTE DESCENDIENTE LINEAL
    # ========================================================

    pesos_iniciales_lineal = np.zeros(x.shape[1])
    learning_rate_lineal = 0.01
    epocas_lineal = 5000

    pesos_gd, historial_mse = gradient_descent_lineal(
        x,
        y,
        pesos_iniciales_lineal,
        learning_rate_lineal,
        epocas_lineal,
    )

    print("\nPesos usando Gradient Descent:")
    print(pesos_gd)

    pesos_gradient_descent = pesos_gd["peso"].to_numpy(dtype=float)
    predicciones_gradient_descent = predecir(x_matriz, pesos_gradient_descent)

    mse_gradient_descent = calcular_mse(y_vector, predicciones_gradient_descent)
    rmse_gradient_descent = calcular_rmse(y_vector, predicciones_gradient_descent)

    print("\nMSE usando ecuación normal:")
    print(mse_normal)

    print("\nRMSE usando ecuación normal:")
    print(rmse_normal)

    print("\nMSE final usando Gradient Descent:")
    print(mse_gradient_descent)

    print("\nRMSE final usando Gradient Descent:")
    print(rmse_gradient_descent)

    mse_cada_500 = graficar_mse(historial_mse)

    print("\nMSE cada 500 épocas:")
    print(mse_cada_500)

    print("\nGráfica guardada en:")
    print("evolucion_mse.png")

    # ========================================================
    # PARTE 1.2 - ÍTEM 7: INTERPRETACIÓN ECONÓMICA
    # ========================================================
    # Este ítem se responde principalmente en texto dentro del informe.
    # Aquí se imprimen los pesos necesarios para interpretar los signos.

    print("\nPesos para interpretación económica:")
    print(pesos_gd)

    # ========================================================
    # PARTE 1.2 - ÍTEM 8: PREDICCIÓN DE NUEVA VIVIENDA
    # ========================================================

    nueva_vivienda_lineal = pd.DataFrame(
        [[120, 3, 10, 7]],
        columns=columnas_entrada
    )

    nueva_vivienda_lineal_normalizada = normalizar_nueva_vivienda(nueva_vivienda_lineal)

    prediccion_precio = predecir(
        nueva_vivienda_lineal_normalizada.to_numpy(dtype=float),
        pesos_gradient_descent
    )[0]

    print("\nPredicción 120 m2, 3 habitaciones, 10 años, 7 km:")
    print(f"${prediccion_precio:,.2f}")

    # ========================================================
    # PARTE 2.1 - ÍTEM 1: VARIABLE OBJETIVO BINARIA
    # ========================================================

    print("\nDataset con y_bin como variable objetivo:")
    print(df[columnas_entrada + ["y_bin"]])

    print("\nConteo de clases y_bin:")
    print(df["y_bin"].value_counts().sort_index())

    y_bin = df_normalizado["y_bin"]

    # ========================================================
    # PARTE 2.2 - ÍTEM 2: MODELO LOGÍSTICO SOLO ÁREA
    # ========================================================

    x_area = x[["x0", "area_m2"]]

    resultado_area = entrenar_modelo_logistico(
        nombre_modelo="Solo Área",
        x_modelo=x_area,
        y_bin=y_bin,
        learning_rate=0.01,
        epocas=2000
    )

    print("\nRegresión logística usando solo Área:")
    print(resultado_area["pesos"])

    print("\nBinary Cross-Entropy final - Solo Área:")
    print(resultado_area["bce_final"])

    print("\nAccuracy usando solo Área:")
    print(f"{resultado_area['accuracy']:.4f} ({resultado_area['accuracy'] * 100:.2f}%)")

    # ========================================================
    # PARTE 2.2 - ÍTEM 3: MODELO LOGÍSTICO SOLO HABITACIONES
    # ========================================================

    x_habitaciones = x[["x0", "habitaciones"]]

    resultado_habitaciones = entrenar_modelo_logistico(
        nombre_modelo="Solo Habitaciones",
        x_modelo=x_habitaciones,
        y_bin=y_bin,
        learning_rate=0.01,
        epocas=2000
    )

    print("\nRegresión logística usando solo Habitaciones:")
    print(resultado_habitaciones["pesos"])

    print("\nBinary Cross-Entropy final - Solo Habitaciones:")
    print(resultado_habitaciones["bce_final"])

    print("\nAccuracy usando solo Habitaciones:")
    print(f"{resultado_habitaciones['accuracy']:.4f} ({resultado_habitaciones['accuracy'] * 100:.2f}%)")

    # ========================================================
    # PARTE 2.2 - ÍTEM 4: MODELO LOGÍSTICO SOLO ANTIGÜEDAD
    # ========================================================

    x_antiguedad = x[["x0", "antiguedad_anios"]]

    resultado_antiguedad = entrenar_modelo_logistico(
        nombre_modelo="Solo Antigüedad",
        x_modelo=x_antiguedad,
        y_bin=y_bin,
        learning_rate=0.01,
        epocas=2000
    )

    print("\nRegresión logística usando solo Antigüedad:")
    print(resultado_antiguedad["pesos"])

    print("\nBinary Cross-Entropy final - Solo Antigüedad:")
    print(resultado_antiguedad["bce_final"])

    print("\nAccuracy usando solo Antigüedad:")
    print(f"{resultado_antiguedad['accuracy']:.4f} ({resultado_antiguedad['accuracy'] * 100:.2f}%)")

    # ========================================================
    # PARTE 2.2 - ÍTEM 5: MODELO LOGÍSTICO SOLO DISTANCIA
    # ========================================================

    x_distancia = x[["x0", "distancia_km"]]

    resultado_distancia = entrenar_modelo_logistico(
        nombre_modelo="Solo Distancia",
        x_modelo=x_distancia,
        y_bin=y_bin,
        learning_rate=0.01,
        epocas=2000
    )

    print("\nRegresión logística usando solo Distancia:")
    print(resultado_distancia["pesos"])

    print("\nBinary Cross-Entropy final - Solo Distancia:")
    print(resultado_distancia["bce_final"])

    print("\nAccuracy usando solo Distancia:")
    print(f"{resultado_distancia['accuracy']:.4f} ({resultado_distancia['accuracy'] * 100:.2f}%)")

    # ========================================================
    # PARTE 2.3 - ÍTEM 6:
    # MODELO LOGÍSTICO COMPLETO CON 4 FEATURES
    # ========================================================

    x_completo = x[["x0", "area_m2", "habitaciones", "antiguedad_anios", "distancia_km"]]

    resultado_completo = entrenar_modelo_logistico(
        nombre_modelo="Modelo Completo",
        x_modelo=x_completo,
        y_bin=y_bin,
        learning_rate=0.01,
        epocas=3000
    )

    print("\nRegresión logística completa con 4 features:")
    print(resultado_completo["pesos"])

    print("\nBinary Cross-Entropy final - Modelo Completo:")
    print(resultado_completo["bce_final"])

    print("\nAccuracy usando modelo completo:")
    print(f"{resultado_completo['accuracy']:.4f} ({resultado_completo['accuracy'] * 100:.2f}%)")

    # ========================================================
    # PARTE 2.3 - ÍTEM 7:
    # COMPARACIÓN DE ACCURACIES DE LOS 5 MODELOS
    # ========================================================

    comparacion_accuracies = pd.DataFrame({
        "modelo": [
            "Solo Área",
            "Solo Habitaciones",
            "Solo Antigüedad",
            "Solo Distancia",
            "Modelo Completo"
        ],
        "accuracy": [
            resultado_area["accuracy"],
            resultado_habitaciones["accuracy"],
            resultado_antiguedad["accuracy"],
            resultado_distancia["accuracy"],
            resultado_completo["accuracy"]
        ],
        "accuracy_porcentaje": [
            resultado_area["accuracy"] * 100,
            resultado_habitaciones["accuracy"] * 100,
            resultado_antiguedad["accuracy"] * 100,
            resultado_distancia["accuracy"] * 100,
            resultado_completo["accuracy"] * 100
        ],
        "bce_final": [
            resultado_area["bce_final"],
            resultado_habitaciones["bce_final"],
            resultado_antiguedad["bce_final"],
            resultado_distancia["bce_final"],
            resultado_completo["bce_final"]
        ]
    })

    print("\nComparación de accuracies de los 5 modelos:")
    print(comparacion_accuracies)

    # Matriz de confusión para el modelo completo
    matriz_confusion_completa = calcular_matriz_confusion(
        y_real=y_bin.to_numpy(dtype=int),
        clases_predichas=resultado_completo["clases"]
    )

    print("\nMatriz de confusión 2x2 - Modelo Completo:")
    print(matriz_confusion_completa)

    # ========================================================
    # PARTE 2.3 - ÍTEM 8:
    # PREDICCIÓN DE CLASE PARA NUEVA PROPIEDAD
    # ========================================================

    nueva_vivienda_logistica = pd.DataFrame(
        [[175, 4, 8, 6]],
        columns=columnas_entrada
    )

    nueva_vivienda_logistica_normalizada = normalizar_nueva_vivienda(nueva_vivienda_logistica)

    pesos_logisticos_completos = resultado_completo["pesos"]["peso"].to_numpy(dtype=float)

    probabilidad_premium = sigmoide(
        predecir(
            nueva_vivienda_logistica_normalizada.to_numpy(dtype=float),
            pesos_logisticos_completos
        )
    )[0]

    clase_predicha = int(probabilidad_premium >= 0.5)

    etiqueta_clase = "PREMIUM" if clase_predicha == 1 else "ESTÁNDAR"

    print("\nPredicción logística para vivienda de 175 m2, 4 habitaciones, 8 años, 6 km:")
    print(f"P(PREMIUM) = {probabilidad_premium:.4f} ({probabilidad_premium * 100:.2f}%)")
    print(f"Clase predicha = {clase_predicha} ({etiqueta_clase})")