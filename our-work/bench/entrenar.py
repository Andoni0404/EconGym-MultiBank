"""Entrena en cola los algoritmos de BenchMARL en nuestro mercado y evalúa cada uno al acabar.

    python -m bench.entrenar                                  # todo: 6 algoritmos x 5 semillas
    python -m bench.entrenar --algos mappo masac --semillas 1 2 3
    python -m bench.entrenar --prueba                         # prueba rápida (2 mil pasos, sin evaluar)

Mismo protocolo que la selección: 2 bancos, 100 hogares, 100 mil pasos de entorno, gamma 0.95,
red de 64x64, una red por banco (sin compartir parámetros). Se recorre semilla a semilla
Por defecto va algoritmo a algoritmo (todas sus semillas y su evaluación antes de pasar al siguiente),
como hicimos con IPPO y MAPPO; con --orden semilla va semilla a semilla.

Se puede cortar y volver a lanzar: lo que ya tiene el fichero HECHO se salta. Cada modelo queda en
results/bench/<nombre>/ (politica.pt), los registros en results/bmlog/, y su evaluación se añade a results/e2/evaluacion.csv.
"""

import argparse
import shutil
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import torch

from benchmarl.algorithms import (IddpgConfig, IppoConfig, IsacConfig, MaddpgConfig, MappoConfig,
                                  MasacConfig)
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from bench.entorno import tarea

AQUI = Path(__file__).resolve().parent
CARPETA = AQUI.parent / "results" / "bench"
REGISTROS = AQUI.parent / "results" / "bmlog"     # registros de BenchMARL, en rutas cortas (límite de Windows)
ALGOS = {"mappo": MappoConfig, "ippo": IppoConfig, "maddpg": MaddpgConfig, "iddpg": IddpgConfig,
         "masac": MasacConfig, "isac": IsacConfig}
ON_POLICY = {"mappo", "ippo"}


def nombre(algo, bancos, hogares, pasos, semilla):
    k = f"{pasos // 1000}k" if pasos >= 1000 else str(pasos)
    return f"{algo}bm_n{bancos}_h{hogares}_p{k}_correcto_s{semilla}"


def config_algoritmo(algo):
    c = ALGOS[algo].get_from_yaml()
    if algo in ON_POLICY:                        # como nuestro IPPO/MAPPO
        c.clip_epsilon, c.entropy_coef, c.lmbda = 0.2, 0.0, 0.95
        c.critic_coef = 0.5
        c.share_param_critic = False
    elif algo in ("maddpg", "iddpg"):
        c.share_param_critic = False
    else:                                        # masac / isac: entropía automática (valores de BenchMARL)
        c.share_param_critic = False
    return c


def config_experimento(algo, pasos, envs, carpeta, prueba):
    e = ExperimentConfig.get_from_yaml()
    e.sampling_device = e.train_device = e.buffer_device = "cpu"
    e.share_policy_params = False                # una red por banco, como las nuestras
    e.parallel_collection = envs > 1             # entornos en procesos separados
    e.gamma = 0.95
    e.lr = 3e-4
    e.clip_grad_norm, e.clip_grad_val = True, 1.0
    e.soft_target_update, e.polyak_tau = True, 0.01
    e.max_n_iters, e.max_n_frames = None, pasos

    lote = 120 * envs                            # 120 pasos por entorno y actualización (como n_steps=120)
    e.on_policy_collected_frames_per_batch = lote
    e.on_policy_n_envs_per_worker = envs
    e.on_policy_minibatch_size = lote // 4       # 4 minibatches
    e.on_policy_n_minibatch_iters = 10 * 4       # 10 épocas

    e.off_policy_collected_frames_per_batch = lote
    e.off_policy_n_envs_per_worker = envs
    e.off_policy_n_optimizer_steps = lote // 4   # 0,25 actualizaciones por paso (como --updates 2 con 8 entornos)
    e.off_policy_train_batch_size = 256
    e.off_policy_memory_size = 200_000
    e.off_policy_init_random_frames = min(5_000, pasos // 4)
    e.exploration_eps_init, e.exploration_eps_end = 0.3, 0.05   # ruido de DDPG, como el nuestro
    e.exploration_anneal_frames = pasos

    e.evaluation = not prueba
    e.evaluation_interval = lote * 10
    e.evaluation_episodes = 5
    e.evaluation_deterministic_actions = True
    e.render = False
    e.loggers = ["csv"]
    e.create_json = False
    e.save_folder = str(carpeta)
    e.checkpoint_interval = 0
    e.checkpoint_at_end = True
    e.keep_checkpoints_num = 1
    e.exclude_buffer_from_checkpoint = True
    return e


def modelo_red():
    m = MlpConfig.get_from_yaml()
    m.num_cells = [64, 64]
    m.activation_class = torch.nn.Tanh
    return m


def entrenar(algo, semilla, a):
    nom = nombre(algo, a.bancos, a.hogares, a.pasos, semilla)
    carpeta = CARPETA / nom
    if (carpeta / "HECHO").exists():
        print(f"[ya está] {nom}")
        return carpeta
    registros = REGISTROS / f"{algo}_n{a.bancos}h{a.hogares}_s{semilla}"
    for c in (carpeta, registros):
        if c.exists():
            shutil.rmtree(c)                     # un intento anterior a medias
        c.mkdir(parents=True)
    print(f"\n=== {nom} ===", flush=True)
    t0 = time.time()
    exp = Experiment(task=tarea(a.bancos, a.hogares), algorithm_config=config_algoritmo(algo),
                     model_config=modelo_red(), critic_model_config=modelo_red(), seed=semilla,
                     config=config_experimento(algo, a.pasos, a.entornos, registros, a.prueba))
    exp.run()
    # la política, lista para jugar (la carga bench/adaptador.py)
    torch.save({"tipo": "BENCHMARL", "algo": algo, "N": a.bancos, "politica": exp.policy,
                "grupo": "bancos"}, carpeta / "politica.pt")
    minutos = (time.time() - t0) / 60
    (carpeta / "HECHO").write_text(f"{minutos:.1f} min\n")
    print(f"Entrenado en {minutos:.1f} min -> {carpeta}", flush=True)
    return carpeta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=list(ALGOS), choices=list(ALGOS))
    p.add_argument("--semillas", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--bancos", type=int, default=2)
    p.add_argument("--hogares", type=int, default=100)
    p.add_argument("--pasos", type=int, default=100_000)
    p.add_argument("--entornos", type=int, default=8)
    p.add_argument("--orden", choices=["algoritmo", "semilla"], default="algoritmo",
                   help="algoritmo: uno a uno con todas sus semillas (como hicimos con IPPO); semilla: todos por semilla")
    p.add_argument("--sin-evaluar", action="store_true", help="solo entrenar")
    p.add_argument("--prueba", action="store_true", help="2 mil pasos por algoritmo, para ver que todo funciona")
    a = p.parse_args()
    if a.prueba:
        a.pasos, a.sin_evaluar = 1_920, True

    from bench.evaluar import evaluar_modelo
    fallos = []
    if a.orden == "algoritmo":                   # todas las semillas de un algoritmo, luego el siguiente
        cola = [(algo, s) for algo in a.algos for s in a.semillas]
    else:                                        # semilla a semilla
        cola = [(algo, s) for s in a.semillas for algo in a.algos]
    for algo, s in cola:
            try:
                carpeta = entrenar(algo, s, a)
                if not a.sin_evaluar and not (carpeta / "EVALUADO").exists():
                    evaluar_modelo(carpeta, a)
            except Exception:                    # un fallo no para la cola
                traceback.print_exc()
                fallos.append(f"{algo} s{s}")
                print(f"!!! Falló {algo} s{s}; sigo con el siguiente", flush=True)
    print("\nCola terminada." + (f" Fallaron: {', '.join(fallos)}" if fallos else " Sin fallos."))


if __name__ == "__main__":
    main()
