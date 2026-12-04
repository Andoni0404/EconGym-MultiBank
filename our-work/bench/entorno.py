"""Nuestro MultiBankEnv en formato TorchRL, y la tarea para BenchMARL.

Un grupo "bancos" con N agentes. Cada banco ve sus 18 observaciones y decide 5 acciones en [-1, 1],
igual que con IPPO/MAPPO/MADDPG.

Quiebras: el episodio solo acaba por tiempo (30 años) o si quiebran todos. Un banco quebrado sigue
dentro (el entorno ya le fuerza márgenes máximos y no le deja prestar), recibe la penalización
lam_quiebra al quebrar y 0 después. Para la red es un estado absorbente con recompensa 0, que es
la misma idea que nuestro modo "correcto", pero sin quitar esos pasos del lote.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from benchmarl.environments.common import TaskClass

from multibank.env import N_ACCIONES, MultiBankEnv
from settings.config import Config

GRUPO = "bancos"
EMPRESAS_MIN = 25


def config_mercado(bancos=2, hogares=100, lam_quiebra=2.0):
    """La misma configuración que e2_ippo.config()."""
    return Config(n_hogares=hogares, n_empresas=max(hogares // 20, EMPRESAS_MIN), n_bancos=bancos,
                  lam_quiebra=lam_quiebra)


class MercadoTorchRL(EnvBase):
    def __init__(self, bancos=2, hogares=100, lam_quiebra=2.0, seed=None, device="cpu"):
        super().__init__(device=device, batch_size=torch.Size([]))
        self.env = MultiBankEnv(config_mercado(bancos, hogares, lam_quiebra))
        N, n_obs = self.env.N, self.env.n_obs
        self.N = N
        self.full_observation_spec = Composite(
            {GRUPO: Composite({
                "observation": Unbounded((N, n_obs), dtype=torch.float32),
                "info": Composite({"capital": Unbounded((N, 1)), "quiebra": Unbounded((N, 1))}, shape=(N,)),
            }, shape=(N,))})
        self.full_action_spec = Composite(
            {GRUPO: Composite({"action": Bounded(-1.0, 1.0, (N, N_ACCIONES), dtype=torch.float32)}, shape=(N,))})
        self.full_reward_spec = Composite(
            {GRUPO: Composite({"reward": Unbounded((N, 1), dtype=torch.float32)}, shape=(N,))})
        self.full_done_spec = Composite({
            "done": Categorical(2, (1,), dtype=torch.bool),
            "terminated": Categorical(2, (1,), dtype=torch.bool),
            "truncated": Categorical(2, (1,), dtype=torch.bool),
        })
        if seed is not None:
            self.set_seed(seed)

    # ---------------------------------------------------------------- TorchRL
    def _set_seed(self, seed: Optional[int]):
        self.env.rng = np.random.default_rng(seed)

    def _grupo(self, obs):
        s = self.env.sistema
        return TensorDict({
            "observation": torch.as_tensor(obs, dtype=torch.float32),
            "info": TensorDict({
                "capital": torch.as_tensor(s.K / s.K0, dtype=torch.float32).unsqueeze(-1),
                "quiebra": torch.as_tensor(s.quebrado, dtype=torch.float32).unsqueeze(-1),
            }, batch_size=(self.N,)),
        }, batch_size=(self.N,))

    def _reset(self, tensordict: Optional[TensorDictBase] = None, **kwargs) -> TensorDictBase:
        obs, _ = self.env.reset()
        falso = torch.zeros(1, dtype=torch.bool)
        return TensorDict({GRUPO: self._grupo(obs), "done": falso, "terminated": falso.clone(),
                           "truncated": falso.clone()}, batch_size=())

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        acc = tensordict.get((GRUPO, "action")).detach().cpu().numpy()
        obs, r, term_banco, trunc, _ = self.env.step(acc)
        terminado = bool(np.all(term_banco))
        truncado = bool(trunc) and not terminado
        g = self._grupo(obs)
        g.set("reward", torch.as_tensor(r, dtype=torch.float32).unsqueeze(-1))
        return TensorDict({
            GRUPO: g,
            "done": torch.tensor([terminado or truncado]),
            "terminated": torch.tensor([terminado]),
            "truncated": torch.tensor([truncado]),
        }, batch_size=())


# -------------------------------------------------------------------- tarea BenchMARL
class TareaMercado(TaskClass):
    """config: bancos, hogares, lam_quiebra, max_pasos (duración del episodio, 30)."""

    def get_env_fun(self, num_envs, continuous_actions, seed, device) -> Callable[[], EnvBase]:
        c = dict(self.config)
        return lambda: MercadoTorchRL(c.get("bancos", 2), c.get("hogares", 100), c.get("lam_quiebra", 2.0),
                                      seed=seed, device=device)

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return False

    def has_render(self, env) -> bool:
        return False

    def max_steps(self, env) -> int:
        return self.config.get("max_pasos", 30)

    def group_map(self, env) -> Dict[str, List[str]]:
        return {GRUPO: [f"banco_{i}" for i in range(env.N)]}

    def observation_spec(self, env) -> Composite:
        spec = env.observation_spec.clone()
        del spec[GRUPO]["info"]
        return spec

    def info_spec(self, env) -> Optional[Composite]:
        spec = env.observation_spec.clone()
        del spec[GRUPO]["observation"]
        return spec

    def state_spec(self, env) -> Optional[Composite]:
        return None

    def action_spec(self, env) -> Composite:
        return env.full_action_spec

    def action_mask_spec(self, env) -> Optional[Composite]:
        return None

    @staticmethod
    def env_name() -> str:
        return "multibank"

    @staticmethod
    def log_info(batch: TensorDictBase) -> Dict[str, float]:
        nxt = batch.get("next")
        hecho = nxt.get("done").squeeze(-1)
        if not hecho.any():
            return {}
        info = nxt.get((GRUPO, "info"))[hecho]
        return {"final/capital": info.get("capital").mean().item(),
                "final/quiebra": info.get("quiebra").mean().item()}


def tarea(bancos=2, hogares=100, lam_quiebra=2.0):
    return TareaMercado(name="m",                     # nombre corto: Windows no admite rutas de más de 260 caracteres
                        config=dict(bancos=bancos, hogares=hogares, lam_quiebra=lam_quiebra, max_pasos=30))
