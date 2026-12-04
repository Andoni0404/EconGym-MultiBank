"""E2 off-policy: N bancos que aprenden a la vez con MADDPG o IDDPG, y la MISMA evaluación que IPPO/MAPPO.

Entrenamiento (algoritmos/maddpg.py):
    --algo maddpg   crítico de cada banco con las observaciones y acciones de TODOS los bancos
    --algo iddpg    crítico de cada banco solo con SU observación y SU acción
Las transiciones van a un buffer; tras un calentamiento con acciones aleatorias, en cada paso de
las economías en paralelo se hacen `--updates` actualizaciones con lotes sacados del buffer.

Evaluación: la de experiments/e2_ippo.py tal cual (mismas 10 economías, mismas reglas, intercambio
de posiciones y, con --contra, cara a cara contra otro modelo, también IPPO o MAPPO). Los
resultados se añaden a results/e2/evaluacion.csv con el mismo formato.

Uso (desde our-work/):
    python -m experiments.e2_maddpg --algo maddpg --pasos 100000 --entornos 8 --semilla 1
    python -m experiments.e2_maddpg --algo iddpg  --pasos 100000 --entornos 8 --semilla 1
    python -m experiments.e2_maddpg --algo maddpg --pasos 100000 --semilla 1 --contra results/e2/ippo_n2_h100_p100k_correcto_s1
    python -m experiments.e2_maddpg --solo-evaluar results/e2/maddpg_n2_h100_p100k_correcto_s1 --contra results/e2/ippo_n2_h100_p100k_correcto_s1
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from torch.utils.tensorboard import SummaryWriter

from algoritmos.entornos_paralelos import EntornosParalelos
from algoritmos.maddpg import IDDPG, MADDPG, HiperMADDPG, cargar_modelo
from experiments.e2_ippo import FOTOS, RESULTADOS, config, evaluar, nombre, resumen
from multibank.env import N_ACCIONES


def entrenar(a):
    carpeta = RESULTADOS / nombre(a)
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "fotos").mkdir(exist_ok=True)
    tb = SummaryWriter(str(RESULTADOS / "tb" / nombre(a)))

    envs = EntornosParalelos(config(a), a.entornos, a.semilla)
    E, N, n_obs = a.entornos, envs.N, envs.n_obs
    h = HiperMADDPG(lr_actor=a.lr_actor, lr_critico=a.lr_critico, gamma=a.gamma, tau=a.tau, batch=a.batch,
                    ruido=a.ruido, ruido_final=a.ruido_final, calentamiento=a.calentamiento)
    algo = (MADDPG if a.algo == "maddpg" else IDDPG)(N, n_obs, N_ACCIONES, h, semilla=a.semilla)
    rng = np.random.default_rng(a.semilla)

    obs = envs.reset()
    vivo = np.ones((E, N), bool)
    nuevo_ep = np.ones(E, bool)
    ret_ep = np.zeros((E, N))
    episodios, margenes_ep = [], [[] for _ in range(E)]
    pasos, it, t0 = 0, 0, time.time()
    fotos_pendientes = [int(f * a.pasos) for f in FOTOS]
    stats = []

    while pasos < a.pasos:
        if fotos_pendientes and pasos >= fotos_pendientes[0]:
            algo.guardar(carpeta / "fotos" / f"paso_{pasos}.pt")
            fotos_pendientes.pop(0)

        algo.norm_obs.actualizar(obs.reshape(-1, n_obs)[vivo.reshape(-1)] if vivo.any() else obs.reshape(-1, n_obs))
        frac = min(1.0, max(0.0, (pasos - h.calentamiento) / max(1, a.pasos - h.calentamiento)))
        algo.ruido_actual = h.ruido + frac * (h.ruido_final - h.ruido)
        if pasos < h.calentamiento:
            acciones = rng.uniform(-1, 1, (E, N, N_ACCIONES)).astype(np.float32)
        else:
            acciones, _ = algo.actuar(obs)

        obs2, r, term, trunc, finales, infos = envs.step(acciones)
        obs_sig = obs2.copy()
        for e in range(E):
            if trunc[e]:
                obs_sig[e] = finales[e]          # bootstrap con la observación final, no con la del reset
        r_esc = algo.escalar_recompensa(r.astype(np.float32), nuevo_ep)
        algo.guardar_transicion(obs, acciones, r_esc, obs_sig, term & vivo, vivo.copy())

        ret_ep += r
        for e in range(E):
            margenes_ep[e].append(infos[e]["margen_medio"])
            if trunc[e]:
                episodios.append((ret_ep[e].copy(), (~vivo[e] | term[e]).astype(float), np.mean(margenes_ep[e])))
                ret_ep[e] = 0
                margenes_ep[e] = []
        vivo = np.where(trunc[:, None], True, vivo & ~term)
        nuevo_ep = trunc.copy()
        obs = obs2
        pasos += E
        it += 1

        if pasos >= h.calentamiento:
            for _ in range(a.updates):
                s = algo.actualizar()
                stats = s or stats

        # --- registro (cada 120 pasos de cada economía, como una iteración de IPPO)
        if it % 120 == 0 or pasos >= a.pasos:
            recientes = episodios[-50:]
            if recientes:
                rets = np.stack([x[0] for x in recientes]); quieb = np.stack([x[1] for x in recientes])
                for b in range(N):
                    tb.add_scalar(f"banco_{b}/retorno_episodio", rets[:, b].mean(), pasos)
                    tb.add_scalar(f"banco_{b}/tasa_quiebra", quieb[:, b].mean(), pasos)
                tb.add_scalar("mercado/margen_medio_empresas", np.mean([x[2] for x in recientes]), pasos)
            for s in stats:
                for k in ("perdida_q", "perdida_pi", "q_medio"):
                    tb.add_scalar(f"banco_{s['banco']}/{k}", s[k], pasos)
            tb.add_scalar("exploracion/ruido", algo.ruido_actual, pasos)
            if it % 600 == 0 or pasos >= a.pasos:
                txt = " | ".join(f"b{b}: ret {rets[:, b].mean():5.2f} quiebra {quieb[:, b].mean():.2f}"
                                 for b in range(N)) if recientes else "sin episodios aún"
                print(f"pasos {pasos:8d} ({pasos / (time.time() - t0):4.0f}/s)  {txt}  "
                      f"margen {100 * np.mean([x[2] for x in recientes]) if recientes else 0:.2f} pts  "
                      f"ruido {algo.ruido_actual:.2f}", flush=True)

    envs.cerrar()
    algo.guardar(carpeta / "modelo.pt")
    tb.close()
    print(f"\nEntrenado en {(time.time() - t0) / 60:.1f} min -> {carpeta}")
    return carpeta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["maddpg", "iddpg"], default="maddpg")
    p.add_argument("--bancos", type=int, default=2)
    p.add_argument("--pasos", type=int, default=100_000, help="pasos de entorno en total (suma de todas las economías)")
    p.add_argument("--hogares", type=int, default=100)
    p.add_argument("--entornos", type=int, default=8)
    p.add_argument("--semilla", type=int, default=1)
    p.add_argument("--lam-quiebra", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--lr-actor", type=float, default=1e-4)
    p.add_argument("--lr-critico", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--ruido", type=float, default=0.3)
    p.add_argument("--ruido-final", type=float, default=0.05)
    p.add_argument("--calentamiento", type=int, default=5_000, help="pasos de entorno con acciones aleatorias")
    p.add_argument("--updates", type=int, default=2, help="actualizaciones por cada paso de las economías en paralelo")
    p.add_argument("--solo-evaluar", type=str, default=None)
    p.add_argument("--contra", type=str, default=None, help="carpeta de otro modelo (IPPO, MAPPO, MADDPG...)")
    a = p.parse_args()
    a.modo = "correcto"                      # mismo nombre de carpeta que IPPO/MAPPO

    carpeta = Path(a.solo_evaluar) if a.solo_evaluar else entrenar(a)
    modelo = cargar_modelo(carpeta / "modelo.pt")
    a.bancos = modelo.N

    print("\nEvaluando (10 economías, intercambiando posiciones)...")
    rival = cargar_modelo(Path(a.contra) / "modelo.pt") if a.contra else None
    df = evaluar(modelo, carpeta.name, a, rival, Path(a.contra).name if a.contra else None)
    salida = RESULTADOS / "evaluacion.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    if salida.exists():
        viejo = pd.read_csv(salida)
        df = pd.concat([viejo[viejo.modelo != carpeta.name], df])
    df.to_csv(salida, index=False)

    print(f"\nResumen de {carpeta.name} (es_rl=True: el banco del modelo; False: su rival):\n")
    print(resumen(df[df.modelo == carpeta.name]).to_string())
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
