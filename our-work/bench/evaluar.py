"""Evalúa un modelo de BenchMARL con nuestro protocolo (e2_ippo.evaluar) y lo añade a results/e2/evaluacion.csv.

    python -m bench.evaluar results/bench/mappobm_n2_h100_p100k_correcto_s1
    python -m bench.evaluar --todos          # todos los entrenados que aún no estén evaluados

Mismas 10 economías, mismas reglas fijas y, si existe, el cara a cara contra nuestro IPPO de la
misma semilla (results/e2/ippo_n2_h100_p100k_correcto_s<semilla>), igual que en la selección.
"""

import argparse
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore")

import pandas as pd

from algoritmos.ippo import IPPO
from bench.adaptador import ModeloBench
from experiments.e2_ippo import RESULTADOS, evaluar, resumen

CARPETA = Path(__file__).resolve().parent.parent / "results" / "bench"


def evaluar_modelo(carpeta, a=None):
    carpeta = Path(carpeta)
    modelo = ModeloBench.cargar(carpeta / "politica.pt")
    partes = carpeta.name.split("_")                       # mappobm_n2_h100_p100k_correcto_s1
    bancos, hogares = int(partes[1][1:]), int(partes[2][1:])
    semilla = partes[-1][1:]
    args = SimpleNamespace(bancos=bancos, hogares=hogares, lam_quiebra=getattr(a, "lam_quiebra", 2.0))

    ruta_ippo = RESULTADOS / f"ippo_n{bancos}_h{hogares}_{partes[3]}_correcto_s{semilla}"
    rival = IPPO.cargar(ruta_ippo / "modelo.pt") if (ruta_ippo / "modelo.pt").exists() else None
    print(f"\nEvaluando {carpeta.name}" + (f" (cara a cara contra {ruta_ippo.name})" if rival else
                                           " (sin IPPO de esa semilla: sin cara a cara)"), flush=True)
    df = evaluar(modelo, carpeta.name, args, rival, ruta_ippo.name if rival else None)

    salida = RESULTADOS / "evaluacion.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    if salida.exists():
        viejo = pd.read_csv(salida)
        df_todo = pd.concat([viejo[viejo.modelo != carpeta.name], df])
    else:
        df_todo = df
    df_todo.to_csv(salida, index=False)
    print(resumen(df).to_string(), flush=True)
    (carpeta / "EVALUADO").write_text("ok\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("carpetas", nargs="*")
    p.add_argument("--todos", action="store_true")
    a = p.parse_args()
    carpetas = [Path(c) for c in a.carpetas]
    if a.todos:
        carpetas += [c for c in sorted(CARPETA.glob("*")) if (c / "HECHO").exists() and not (c / "EVALUADO").exists()]
    for c in carpetas:
        evaluar_modelo(c)


if __name__ == "__main__":
    main()
