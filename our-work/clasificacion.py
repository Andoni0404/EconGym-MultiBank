"""Clasificación de la fase de selección a partir de results/e2/evaluacion.csv.

    python clasificacion.py

Para cada algoritmo y semilla (modelos "..._correcto_s<semilla>"):
    capital_vs_fijas      capital final medio del banco RL contra las 5 reglas fijas
    quiebra_vs_fijas      tasa de quiebra del banco RL contra las reglas fijas
    capital_vs_si_mismo   capital medio cuando juega contra sí mismo
    dif_vs_ippo           capital RL - capital de nuestro IPPO en el cara a cara (si existe)
Luego media y desviación entre semillas, ordenado por capital_vs_fijas.
Incluye los de BenchMARL (sufijo "bm": mappobm, maddpgbm...). Guarda results/e2/clasificacion.csv.
"""

from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
ENTRADA = AQUI / "results" / "e2" / "evaluacion.csv"
SALIDA = AQUI / "results" / "e2" / "clasificacion.csv"
REGLAS = ["prudente", "clasica", "agresiva", "competitiva", "accion_media"]

df = pd.read_csv(ENTRADA).drop_duplicates()
df = df[df["modelo"].str.contains("correcto_s")]
df["algo"] = df["modelo"].str.split("_").str[0]
df["semilla_entreno"] = df["modelo"].str.extract(r"_s(\d+)$")[0].astype(int)
df["es_rl"] = df["politica"].isin([f"{a}_{b}" for a in df["algo"].unique() for b in range(10)]) & \
    (df["politica"].str.rsplit("_", n=1).str[0] == df["algo"])

filas = []
for (algo, s), d in df.groupby(["algo", "semilla_entreno"]):
    rl = d[d["es_rl"]]
    fijas = rl[rl["escenario"].isin([f"{algo}_vs_{r}" for r in REGLAS])]
    propio = rl[rl["escenario"] == f"{algo}_vs_{algo}"]
    cara = d[d["escenario"] == f"{algo}_vs_ippo_rival"]
    dif = (cara[cara["es_rl"]]["capital_final"].mean() - cara[~cara["es_rl"]]["capital_final"].mean()
           if len(cara) else float("nan"))
    filas.append(dict(algo=algo, semilla=s, capital_vs_fijas=fijas["capital_final"].mean(),
                      quiebra_vs_fijas=fijas["quiebra"].mean(), capital_vs_si_mismo=propio["capital_final"].mean(),
                      dif_vs_ippo=dif))

por_semilla = pd.DataFrame(filas)
tabla = (por_semilla.groupby("algo")
         .agg(semillas=("semilla", "count"),
              capital_vs_fijas=("capital_vs_fijas", "mean"), capital_vs_fijas_std=("capital_vs_fijas", "std"),
              quiebra_vs_fijas=("quiebra_vs_fijas", "mean"),
              capital_vs_si_mismo=("capital_vs_si_mismo", "mean"),
              dif_vs_ippo=("dif_vs_ippo", "mean"), dif_vs_ippo_std=("dif_vs_ippo", "std"))
         .sort_values(["capital_vs_fijas", "quiebra_vs_fijas"], ascending=[False, True])
         .round(3))

pd.set_option("display.width", 200)
print("Por semilla:\n")
print(por_semilla.sort_values(["algo", "semilla"]).round(3).to_string(index=False))
print("\nClasificación (media entre semillas):\n")
print(tabla.to_string())
tabla.to_csv(SALIDA)
print(f"\nGuardado en {SALIDA}")
