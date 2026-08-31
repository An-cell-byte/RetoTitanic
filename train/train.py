import pandas as pd

data_path = "data/Titanic-Dataset.csv"
df = pd.read_csv(data_path)


# ==========================================================
# 1. SUPERVIVENCIA SEGÚN EL REGISTRO DE CABINA
# ==========================================================

# True = cabina registrada
# False = cabina no registrada
df["TC"] = df["Cabin"].notna()

resultado = df.groupby("TC")["Survived"].agg(
    Pasajeros="size",
    Sobrevivientes="sum",
    Tasa_Supervivencia="mean"
)

resultado["No_Sobrevivientes"] = (
    resultado["Pasajeros"]
    - resultado["Sobrevivientes"]
)

resultado["Porcentaje_Supervivencia"] = (
    resultado["Tasa_Supervivencia"] * 100
).round(2)

print("\nSupervivencia según el registro de cabina:")
print(resultado)

sobrevivientes_con_cabina = resultado.loc[
    True, "Sobrevivientes"
]

no_sobrevivientes_con_cabina = resultado.loc[
    True, "No_Sobrevivientes"
]

# Obtener cantidades de pasajeros sin cabina
sobrevivientes_sin_cabina = resultado.loc[
    False, "Sobrevivientes"
]

no_sobrevivientes_sin_cabina = resultado.loc[
    False, "No_Sobrevivientes"
]

# Calcular las posibilidades de supervivencia de cada grupo
odds_con_cabina = (
    sobrevivientes_con_cabina
    / no_sobrevivientes_con_cabina
)

odds_sin_cabina = (
    sobrevivientes_sin_cabina
    / no_sobrevivientes_sin_cabina
)

# Calcular el odds ratio
odds_ratio = odds_con_cabina / odds_sin_cabina

print("\nOdds ratio:")
print(round(odds_ratio, 2))


# ==========================================================
# 3. SUPERVIVENCIA SEGÚN LA CLASE
# ==========================================================

df["Clase"] = df["Pclass"].map({
    1: "Primera clase",
    2: "Segunda clase",
    3: "Tercera clase"
})

grieta_clase = df.groupby(
    ["Clase", "TC"]
)["Survived"].agg(
    Pasajeros="size",
    Sobrevivientes="sum",
    Tasa_Supervivencia="mean"
).reset_index()

grieta_clase["Porcentaje_Supervivencia"] = (
    grieta_clase["Tasa_Supervivencia"] * 100
).round(2)

print("\nSupervivencia según la clase:")

print(
    grieta_clase[
        [
            "Clase",
            "TC",
            "Pasajeros",
            "Sobrevivientes",
            "Porcentaje_Supervivencia"
        ]
    ].to_string(index=False)
)


# ==========================================================
# 6. ANÁLISIS DEL POSIBLE CONFUSOR: CLASE
# ==========================================================

# Revisar qué tan relacionado está el registro de cabina
# con la clase del pasajero
registro_por_clase = df.groupby("Clase")["TC"].agg(
    Total_Pasajeros="size",
    Con_Cabina_Registrada="sum"
).reset_index()

registro_por_clase["Porcentaje_Con_Cabina"] = (
    registro_por_clase["Con_Cabina_Registrada"]
    / registro_por_clase["Total_Pasajeros"]
    * 100
).round(2)

print("\nPorcentaje de pasajeros con cabina registrada por clase:")

print(
    registro_por_clase[
        [
            "Clase",
            "Total_Pasajeros",
            "Con_Cabina_Registrada",
            "Porcentaje_Con_Cabina"
        ]
    ].to_string(index=False)
)


# Comparar las tasas con y sin cabina dentro de cada clase
comparacion_clase = grieta_clase.pivot(
    index="Clase",
    columns="TC",
    values="Porcentaje_Supervivencia"
).rename(columns={
    False: "Sin_Cabina",
    True: "Con_Cabina"
})

comparacion_clase["Diferencia"] = (
    comparacion_clase["Con_Cabina"]
    - comparacion_clase["Sin_Cabina"]
).round(2)

print("\nEfecto del registro de cabina dentro de cada clase:")
print(comparacion_clase.to_string())