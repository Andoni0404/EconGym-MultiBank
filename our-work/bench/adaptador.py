"""Un modelo de BenchMARL con la misma interfaz que nuestros IPPO/MAPPO/MADDPG.

    m = ModeloBench.cargar("results/bench/mappobm_n2_h100_p100k_correcto_s1/politica.pt")
    acc, _ = m.actuar(obs[None, None], determinista=True, banco=0)    # acc: (1, 1, 5)

Así entra tal cual en e2_ippo.evaluar, en el torneo y en las tablas.
"""

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type


class ModeloBench:
    def __init__(self, politica, N, algo, grupo="bancos"):
        self.politica, self.N, self.algo, self.grupo = politica.eval(), N, algo, grupo
        self.n_obs = 18

    @classmethod
    def cargar(cls, ruta):
        d = torch.load(ruta, map_location="cpu", weights_only=False)
        return cls(d["politica"], d["N"], d["algo"], d.get("grupo", "bancos"))

    @torch.no_grad()
    def actuar(self, obs, determinista=True, banco=None):
        """obs: (E, B, 18). Con banco=k, B=1 y es la observación del banco k (se rellena el resto)."""
        obs = np.asarray(obs, np.float32)
        E, B = obs.shape[:2]
        salida = np.zeros((E, B, 5), np.float32)
        tipo = ExplorationType.DETERMINISTIC if determinista else ExplorationType.RANDOM
        for e in range(E):
            todas = np.zeros((self.N, obs.shape[-1]), np.float32)
            if banco is not None:
                todas[banco] = obs[e, 0]
            else:
                todas[:B] = obs[e]
            td = TensorDict({self.grupo: TensorDict({"observation": torch.from_numpy(todas)},
                                                    batch_size=(self.N,))}, batch_size=())
            with set_exploration_type(tipo):
                acc = self.politica(td).get((self.grupo, "action")).numpy()
            salida[e] = acc[[banco]] if banco is not None else acc[:B]
        return np.clip(salida, -1, 1), {}
