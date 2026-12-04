import pandas as pd

df = pd.read_csv("results/e2/evaluacion.csv")
df = df[df["modelo"].str.contains("correcto_s")].drop_duplicates()

df["semilla_entreno"] = df["modelo"].str.extract(r"_s(\d+)$")[0]
df["algo"] = df["modelo"].str.split("_").str[0]          # mappo / ippo
df["es_rl"] = (df["politica"] == df["algo"] + "_0") | (df["politica"] == df["algo"] + "_1")

print("Políticas en el CSV:", sorted(df["politica"].unique()))
print("Semillas de entrenamiento:", sorted(df["semilla_entreno"].unique()), "\n")

por_semilla = (df.groupby(["escenario", "es_rl", "semilla_entreno"])
                 [["capital_final", "quiebra", "cuota_prestamos"]].mean())
resumen = por_semilla.groupby(["escenario", "es_rl"]).agg(["mean", "std"]).round(3)

pd.set_option("display.width", 200)
print(resumen)
resumen.to_csv("results/e2/resumen_3_semillas.csv")