import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# =======================
# Configuracion inicial
# =======================

SEED = 42
np.random.seed(SEED)

print("SEED:", SEED)

# =======================
# Carga de datos
# =======================

df_train = pd.read_csv("train.csv")
df_test = pd.read_csv("test.csv")

print("\n=== DATASET ===")
print("Train shape:", df_train.shape)
print("Test shape:", df_test.shape)

print("\nDistribucion original de Churn:")
print(df_train["Churn"].value_counts())
print("\nDistribucion porcentual de Churn:")
print((df_train["Churn"].value_counts(normalize=True) * 100).round(2))

# =======================
# Limpieza inicial
# =======================

for df in [df_train, df_test]:

    # TotalCharges: espacios vacios -> NaN -> 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan))
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # No internet service -> No
    cols_internet = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    for col in cols_internet:
        df[col] = df[col].replace("No internet service", "No")

    # No phone service -> No
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

# Churn: Yes -> 1, No -> 0
df_train["Churn"] = df_train["Churn"].map({"Yes": 1, "No": 0})

print("\n=== LIMPIEZA ===")
print("Valores nulos en train despues de limpieza:")
print(df_train.isnull().sum().sum())

print("\nDistribucion de Churn despues de binarizar:")
print(df_train["Churn"].value_counts())
print("\nDistribucion porcentual de Churn despues de binarizar:")
print((df_train["Churn"].value_counts(normalize=True) * 100).round(2))

# =======================
# Feature engineering
# =======================

for df in [df_train, df_test]:

    # Cliente nuevo
    df["new_customer"] = (df["tenure"] <= 12).astype(int)

    # Fibra optica sin soporte tecnico
    df["fiber_no_support"] = (
        (df["InternetService"] == "Fiber optic") &
        (df["TechSupport"] == "No")
    ).astype(int)

    # Pago automatico
    df["is_automatic_payment"] = df["PaymentMethod"].str.contains("automatic").astype(int)

    # Conteo de servicios extra
    extra_services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["extra_services_count"] = (df[extra_services] == "Yes").sum(axis=1)

    # Costo por servicio
    df["cost_per_service"] = df["MonthlyCharges"] / (df["extra_services_count"] + 1)

print("\n=== FEATURE ENGINEERING ===")
print("Nuevas variables:")
print([
    "new_customer",
    "fiber_no_support",
    "is_automatic_payment",
    "extra_services_count",
    "cost_per_service"
])

# =======================
# Separacion de variables
# =======================

X_train = df_train.drop(columns=["customerID", "Churn"])
y_train = df_train["Churn"]

X_test = df_test.drop(columns=["customerID"])

# =======================
# One-Hot Encoding
# =======================

X_train_encoded = pd.get_dummies(X_train, drop_first=True, dtype=int)
X_test_encoded = pd.get_dummies(X_test, drop_first=True, dtype=int)

# Alinear columnas de train y test
X_train_encoded, X_test_encoded = X_train_encoded.align(
    X_test_encoded,
    join="left",
    axis=1,
    fill_value=0
)

print("\n=== ONE-HOT ENCODING ===")
print("X_train shape despues de One-Hot:", X_train_encoded.shape)
print("X_test shape despues de One-Hot:", X_test_encoded.shape)

# =======================
# Escalado Z-score
# =======================

scaler = StandardScaler()

cols_to_scale = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "extra_services_count",
    "cost_per_service"
]

X_train_encoded[cols_to_scale] = scaler.fit_transform(X_train_encoded[cols_to_scale])
X_test_encoded[cols_to_scale] = scaler.transform(X_test_encoded[cols_to_scale])

print("\n=== ESCALADO ===")
print("Variables escaladas:")
print(cols_to_scale)

# =======================
# Validacion cruzada y modelos
# =======================

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

log_reg_base = LogisticRegression(
    class_weight="balanced",
    random_state=SEED,
    max_iter=2000
)

svm_base = SVC(
    kernel="linear",
    class_weight="balanced",
    probability=True,
    random_state=SEED
)

param_grid_lr = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100]
}

param_grid_svm = {
    "C": [0.001, 0.01, 0.1, 1, 10]
}

print("\n=== CONFIGURACION DE ENTRENAMIENTO ===")
print("Validacion: StratifiedKFold, folds=5, shuffle=True")
print("Metrica de optimizacion: F1-Score")
print("Manejo de desbalance: class_weight='balanced'")
print("Modelos: Regresion Logistica y SVM Lineal")

# =======================
# GridSearchCV
# =======================

grid_lr = GridSearchCV(
    estimator=log_reg_base,
    param_grid=param_grid_lr,
    cv=skf,
    scoring="f1",
    n_jobs=-1
)

grid_lr.fit(X_train_encoded, y_train)

grid_svm = GridSearchCV(
    estimator=svm_base,
    param_grid=param_grid_svm,
    cv=skf,
    scoring="f1",
    n_jobs=-1
)

grid_svm.fit(X_train_encoded, y_train)

best_lr = grid_lr.best_estimator_
best_svm = grid_svm.best_estimator_

print("\n=== HIPERPARAMETROS ===")
print("Regresion Logistica")
print("Rango C:", param_grid_lr["C"])
print("Mejor C:", grid_lr.best_params_["C"])
print("Mejor F1 CV:", round(grid_lr.best_score_, 4))

print("\nSVM Lineal")
print("Rango C:", param_grid_svm["C"])
print("Mejor C:", grid_svm.best_params_["C"])
print("Mejor F1 CV:", round(grid_svm.best_score_, 4))

tabla_hiperparametros = pd.DataFrame([
    {
        "Modelo": "Regresion Logistica",
        "Hiperparametro": "C",
        "Rango explorado": str(param_grid_lr["C"]),
        "Valor optimo": grid_lr.best_params_["C"],
        "F1 CV": grid_lr.best_score_
    },
    {
        "Modelo": "SVM Lineal",
        "Hiperparametro": "C",
        "Rango explorado": str(param_grid_svm["C"]),
        "Valor optimo": grid_svm.best_params_["C"],
        "F1 CV": grid_svm.best_score_
    }
])

tabla_hiperparametros.to_csv("tabla_hiperparametros.csv", index=False)

# =======================
# Evaluacion de modelos
# =======================

modelos = {
    "Regresion Logistica": best_lr,
    "SVM Lineal": best_svm
}

resultados = []

print("\n=== EVALUACION DE MODELOS CON CROSS-VALIDATION ===")

for nombre, modelo in modelos.items():

    y_pred_cv = cross_val_predict(
        modelo,
        X_train_encoded,
        y_train,
        cv=skf
    )

    acc = accuracy_score(y_train, y_pred_cv)
    prec = precision_score(y_train, y_pred_cv)
    rec = recall_score(y_train, y_pred_cv)
    f1 = f1_score(y_train, y_pred_cv)
    cm = confusion_matrix(y_train, y_pred_cv)

    resultados.append({
        "Modelo": nombre,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })

    print("\nModelo:", nombre)
    print("Accuracy:", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall:", round(rec, 4))
    print("F1-Score:", round(f1, 4))
    print("Matriz de confusion:")
    print(cm)

tabla_resultados = pd.DataFrame(resultados)
tabla_resultados.to_csv("tabla_resultados_modelos.csv", index=False)

print("\nTabla comparativa:")
print(tabla_resultados.round(4))

# =======================
# Analisis de costo-beneficio
# =======================

# Probabilidades de Regresion Logistica con cross-validation
y_probs_lr = cross_val_predict(
    best_lr,
    X_train_encoded,
    y_train,
    cv=skf,
    method="predict_proba"
)[:, 1]

cost_FP = 20
cost_FN = 100
cost_TP = 20
cost_TN = 0

print("\n=== MATRIZ DE COSTOS ===")
print("FP:", cost_FP)
print("FN:", cost_FN)
print("TP:", cost_TP)
print("TN:", cost_TN)

tabla_costos = pd.DataFrame({
    "Caso": ["FP", "FN", "TP", "TN"],
    "Costo": [cost_FP, cost_FN, cost_TP, cost_TN]
})

tabla_costos.to_csv("tabla_matriz_costos.csv", index=False)

umbrales = np.arange(0.1, 0.9, 0.01)
costos_esperados = []
metricas_threshold = []

for umbral in umbrales:

    y_pred_sim = (y_probs_lr >= umbral).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_train, y_pred_sim).ravel()

    costo_total = (
        (fp * cost_FP) +
        (fn * cost_FN) +
        (tp * cost_TP) +
        (tn * cost_TN)
    )

    costos_esperados.append(costo_total)

    metricas_threshold.append({
        "Threshold": umbral,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Costo total": costo_total,
        "Accuracy": accuracy_score(y_train, y_pred_sim),
        "Precision": precision_score(y_train, y_pred_sim, zero_division=0),
        "Recall": recall_score(y_train, y_pred_sim),
        "F1-Score": f1_score(y_train, y_pred_sim)
    })

tabla_thresholds = pd.DataFrame(metricas_threshold)
tabla_thresholds.to_csv("tabla_thresholds_costos.csv", index=False)

indice_min = np.argmin(costos_esperados)
umbral_optimo = umbrales[indice_min]
costo_minimo = costos_esperados[indice_min]

y_pred_default = (y_probs_lr >= 0.5).astype(int)
tn_def, fp_def, fn_def, tp_def = confusion_matrix(y_train, y_pred_default).ravel()

costo_default = (
    (fp_def * cost_FP) +
    (fn_def * cost_FN) +
    (tp_def * cost_TP) +
    (tn_def * cost_TN)
)

y_pred_optimo = (y_probs_lr >= umbral_optimo).astype(int)
cm_default = confusion_matrix(y_train, y_pred_default)
cm_optimo = confusion_matrix(y_train, y_pred_optimo)

print("\n=== THRESHOLD Y COSTO TOTAL ===")
print("Threshold por defecto:", 0.5)
print("Costo total con threshold 0.5:", costo_default)
print("Threshold optimo:", round(umbral_optimo, 2))
print("Costo total con threshold optimo:", costo_minimo)
print("Ahorro estimado:", costo_default - costo_minimo)

print("\nMatriz de confusion con threshold 0.5:")
print(cm_default)

print("\nReporte con threshold 0.5:")
print(classification_report(
    y_train,
    y_pred_default,
    target_names=["No Churn", "Churn"]
))

print("\nMatriz de confusion con threshold optimo:")
print(cm_optimo)

print("\nReporte con threshold optimo:")
print(classification_report(
    y_train,
    y_pred_optimo,
    target_names=["No Churn", "Churn"]
))

# =======================
# Graficos requeridos
# =======================

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm_optimo,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Pred No Churn", "Pred Churn"],
    yticklabels=["Real No Churn", "Real Churn"]
)
plt.title(f"Matriz de Confusion - Threshold optimo = {umbral_optimo:.2f}")
plt.xlabel("Prediccion")
plt.ylabel("Valor real")
plt.tight_layout()
plt.savefig("matriz_confusion_lr_threshold_optimo.png", dpi=300)
plt.show()

plt.figure(figsize=(7, 4))
plt.plot(umbrales, costos_esperados, label="Costo total esperado")
plt.axvline(x=0.5, linestyle="--", label="Threshold 0.5")
plt.axvline(x=umbral_optimo, linestyle="--", label=f"Threshold optimo {umbral_optimo:.2f}")
plt.title("Costo total esperado segun threshold")
plt.xlabel("Threshold")
plt.ylabel("Costo total esperado")
plt.legend()
plt.tight_layout()
plt.savefig("costo_vs_threshold.png", dpi=300)
plt.show()

print("\n=== ARCHIVOS GENERADOS ===")
print("tabla_hiperparametros.csv")
print("tabla_resultados_modelos.csv")
print("tabla_matriz_costos.csv")
print("tabla_thresholds_costos.csv")
print("matriz_confusion_lr_threshold_optimo.png")
print("costo_vs_threshold.png")

# =======================
# Prediccion sobre test
# =======================

probs_test_kaggle = best_lr.predict_proba(X_test_encoded)[:, 1]
predicciones_finales = (probs_test_kaggle >= umbral_optimo).astype(int)

submission = pd.DataFrame({
    "customerID": df_test["customerID"],
    "Churn": predicciones_finales
})

submission.to_csv("submission_telecom_churn.csv", index=False)

print("submission_telecom_churn.csv")
print("\nProceso terminado correctamente.")