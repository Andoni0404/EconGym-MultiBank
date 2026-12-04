"""MADDPG e IDDPG: DDPG multiagente para N bancos (off-policy, acciones continuas en [-1, 1]).

Es la versión off-policy de la comparación IPPO / MAPPO:

                      crítico con SU observación     crítico con la de TODOS
    on-policy         IPPO                           MAPPO
    off-policy        IDDPG                          MADDPG

    - Actor: determinista. Cada banco decide solo con SU observación, también al evaluar.
      Al entrenar se le suma ruido gaussiano para explorar (va bajando durante el entrenamiento).
    - Crítico Q(s, a):
        IDDPG   ve su observación y SU acción.
        MADDPG  ve las observaciones y las acciones de TODOS los bancos (Lowe et al., 2017).
              Así sabe qué hizo el rival y el entorno deja de parecerle no estacionario.
    - Off-policy: las transiciones se guardan en un buffer y se reutilizan muchas veces.
      Redes objetivo (target) con actualización suave (tau) para estabilizar.

Igual que en IPPO (modo "correcto"):
    - `done` POR BANCO: la quiebra corta el valor futuro solo de ese banco.
    - El final del episodio (30 años) es truncado: se hace bootstrap con la observación final.
    - Banco ZOMBI: tras quebrar, sus transiciones no entran en la loss (máscara `vivo`).

Uso:
    m = MADDPG(n_bancos=2, n_obs=18, n_acc=5)
    acciones, info = m.actuar(obs)             # obs: (E, N, n_obs) -> acciones (E, N, n_acc)
    m.guardar_transicion(obs, acc, r, obs_sig, terminado, vivo)
    m.actualizar()
    m.guardar(ruta) / MADDPG.cargar(ruta)      # carga MADDPG o IDDPG según lo guardado
El bucle de entrenamiento está en experiments/e2_maddpg.py.
"""

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from algoritmos.ippo import Normalizador


@dataclass
class HiperMADDPG:
    lr_actor: float = 1e-4
    lr_critico: float = 1e-3
    gamma: float = 0.95
    tau: float = 0.01
    batch: int = 256
    buffer: int = 200_000
    ruido: float = 0.3              # desviación del ruido de exploración al principio...
    ruido_final: float = 0.05       # ...y al final (baja linealmente)
    calentamiento: int = 5_000      # pasos de entorno con acciones aleatorias antes de aprender
    oculta: int = 64
    max_grad_norm: float = 1.0
    modo: str = "correcto"          # se mantiene para que el nombre de la carpeta sea igual que en IPPO


def _mlp(entrada, salida, oculta, final=None):
    capas = [nn.Linear(entrada, oculta), nn.ReLU(), nn.Linear(oculta, oculta), nn.ReLU(), nn.Linear(oculta, salida)]
    if final is not None:
        capas.append(final)
    return nn.Sequential(*capas)


class Buffer:
    """Buffer circular de transiciones conjuntas (todos los bancos a la vez)."""

    def __init__(self, capacidad, N, n_obs, n_acc):
        self.cap, self.i, self.n = capacidad, 0, 0
        self.obs = np.zeros((capacidad, N, n_obs), np.float32)
        self.obs_sig = np.zeros((capacidad, N, n_obs), np.float32)
        self.acc = np.zeros((capacidad, N, n_acc), np.float32)
        self.r = np.zeros((capacidad, N), np.float32)
        self.term = np.zeros((capacidad, N), bool)
        self.vivo = np.zeros((capacidad, N), bool)

    def anadir(self, obs, acc, r, obs_sig, term, vivo):
        for k in range(len(obs)):                      # una transición por economía
            j = self.i
            self.obs[j], self.acc[j], self.r[j] = obs[k], acc[k], r[k]
            self.obs_sig[j], self.term[j], self.vivo[j] = obs_sig[k], term[k], vivo[k]
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def muestra(self, batch, rng):
        idx = rng.integers(0, self.n, batch)
        return self.obs[idx], self.acc[idx], self.r[idx], self.obs_sig[idx], self.term[idx], self.vivo[idx]


class MADDPG:
    centralizado = True        # IDDPG lo pone a False

    def __init__(self, n_bancos, n_obs, n_acc, hiper: HiperMADDPG | None = None, semilla=0):
        self.h = hiper or HiperMADDPG()
        torch.manual_seed(semilla)
        self.rng = np.random.default_rng(semilla)
        self.N, self.n_obs, self.n_acc = n_bancos, n_obs, n_acc
        h = self.h
        entrada_q = (n_bancos if self.centralizado else 1) * (n_obs + n_acc)
        self.actores = [_mlp(n_obs, n_acc, h.oculta, nn.Tanh()) for _ in range(n_bancos)]
        self.criticos = [_mlp(entrada_q, 1, h.oculta) for _ in range(n_bancos)]
        self.actores_obj = [copy.deepcopy(a) for a in self.actores]
        self.criticos_obj = [copy.deepcopy(c) for c in self.criticos]
        self.opt_a = [torch.optim.Adam(a.parameters(), lr=h.lr_actor) for a in self.actores]
        self.opt_c = [torch.optim.Adam(c.parameters(), lr=h.lr_critico) for c in self.criticos]
        self.norm_obs = Normalizador((n_obs,))
        self.escala_r = [Normalizador(()) for _ in range(n_bancos)]
        self.ret_acum = None
        self.ruido_actual = h.ruido
        self.buffer = Buffer(h.buffer, n_bancos, n_obs, n_acc)

    # ------------------------------------------------------------------ crítico
    def entrada_critico(self, o, a, b):
        """o: (B, N, n_obs) normalizada, a: (B, N, n_acc) -> entrada del crítico del banco b."""
        if self.centralizado:
            return torch.cat([o.reshape(o.shape[0], -1), a.reshape(a.shape[0], -1)], -1)
        return torch.cat([o[:, b], a[:, b]], -1)

    # ------------------------------------------------------------------ actuar
    @torch.no_grad()
    def actuar(self, obs, determinista=False, banco=None):
        """obs (E, N, n_obs) sin normalizar -> acciones (E, N, n_acc) en [-1, 1].
        Con `banco=k` usa el actor k para todas las posiciones (para enfrentarlo a reglas)."""
        o = torch.as_tensor(self.norm_obs(obs))
        acc = torch.stack([self.actores[b if banco is None else banco](o[:, b]) for b in range(o.shape[1])], 1)
        if not determinista:
            acc = acc + self.ruido_actual * torch.randn_like(acc)
        acc = acc.clamp(-1, 1).numpy()
        return acc, dict(accion=acc)

    def escalar_recompensa(self, r, nuevo_episodio):
        """Igual que en IPPO: divide por la desviación del retorno descontado. r: (E, N)."""
        if self.ret_acum is None:
            self.ret_acum = np.zeros_like(r, np.float64)
        self.ret_acum = self.ret_acum * self.h.gamma * (~nuevo_episodio)[:, None] + r
        out = np.empty_like(r, np.float32)
        for b in range(self.N):
            self.escala_r[b].actualizar(self.ret_acum[:, b])
            out[:, b] = np.clip(r[:, b] / np.sqrt(self.escala_r[b].var + 1e-8), -10, 10)
        return out

    def guardar_transicion(self, obs, acc, r, obs_sig, term, vivo):
        self.buffer.anadir(obs, acc, r, obs_sig, term, vivo)

    # ------------------------------------------------------------------ aprender
    def actualizar(self):
        h = self.h
        if self.buffer.n < h.batch:
            return []
        obs, acc, r, obs_sig, term, vivo = self.buffer.muestra(h.batch, self.rng)
        o = torch.as_tensor(self.norm_obs(obs))
        o2 = torch.as_tensor(self.norm_obs(obs_sig))
        a = torch.as_tensor(acc)
        r, term, vivo = torch.as_tensor(r), torch.as_tensor(term), torch.as_tensor(vivo)

        with torch.no_grad():   # acciones de TODOS los bancos en el estado siguiente, con los actores objetivo
            a2 = torch.stack([self.actores_obj[k](o2[:, k]) for k in range(self.N)], 1)

        stats = []
        for b in range(self.N):
            m = vivo[:, b]
            if m.sum() < 8:
                continue
            # --- crítico: y = r + gamma * (1 - quiebra) * Q'(s', a')
            with torch.no_grad():
                q_sig = self.criticos_obj[b](self.entrada_critico(o2, a2, b)).squeeze(-1)
                y = r[:, b] + h.gamma * (~term[:, b]).float() * q_sig
            q = self.criticos[b](self.entrada_critico(o, a, b)).squeeze(-1)
            perdida_q = ((q - y).pow(2) * m).sum() / m.sum()
            self.opt_c[b].zero_grad()
            perdida_q.backward()
            nn.utils.clip_grad_norm_(self.criticos[b].parameters(), h.max_grad_norm)
            self.opt_c[b].step()

            # --- actor: sube Q cambiando solo SU acción (las de los demás, las del buffer)
            a_nueva = a.clone()
            a_nueva[:, b] = self.actores[b](o[:, b])
            q_pi = self.criticos[b](self.entrada_critico(o, a_nueva, b)).squeeze(-1)
            perdida_pi = -(q_pi * m).sum() / m.sum()
            self.opt_a[b].zero_grad()
            perdida_pi.backward()
            nn.utils.clip_grad_norm_(self.actores[b].parameters(), h.max_grad_norm)
            self.opt_a[b].step()

            stats.append(dict(banco=b, perdida_q=perdida_q.item(), perdida_pi=perdida_pi.item(), q_medio=q.mean().item()))

        with torch.no_grad():   # actualización suave de las redes objetivo
            for red, obj in zip(self.actores + self.criticos, self.actores_obj + self.criticos_obj):
                for p, p_obj in zip(red.parameters(), obj.parameters()):
                    p_obj.mul_(1 - h.tau).add_(h.tau * p)
        return stats

    # ------------------------------------------------------------------ guardar
    def guardar(self, ruta):
        torch.save(dict(tipo=type(self).__name__, N=self.N, n_obs=self.n_obs, n_acc=self.n_acc, hiper=asdict(self.h),
                        actores=[a.state_dict() for a in self.actores],
                        criticos=[c.state_dict() for c in self.criticos],
                        norm=(self.norm_obs.media, self.norm_obs.var, self.norm_obs.n)), ruta)

    @classmethod
    def cargar(cls, ruta):
        """Carga un MADDPG o un IDDPG (según lo que se guardó)."""
        d = torch.load(ruta, weights_only=False)
        cls = IDDPG if d.get("tipo") == "IDDPG" else MADDPG
        m = cls(d["N"], d["n_obs"], d["n_acc"], HiperMADDPG(**d["hiper"]))
        for red, sd in zip(m.actores, d["actores"]):
            red.load_state_dict(sd)
        for red, sd in zip(m.criticos, d["criticos"]):
            red.load_state_dict(sd)
        m.norm_obs.media, m.norm_obs.var, m.norm_obs.n = d["norm"]
        return m


class IDDPG(MADDPG):
    """DDPG independiente: el crítico de cada banco solo ve su observación y su acción."""
    centralizado = False


def cargar_modelo(ruta):
    """Carga cualquier modelo de E2 (IPPO, MAPPO, MADDPG o IDDPG) mirando el tipo guardado."""
    tipo = torch.load(ruta, weights_only=False).get("tipo")
    if tipo in ("MADDPG", "IDDPG"):
        return MADDPG.cargar(ruta)
    from algoritmos.ippo import IPPO
    return IPPO.cargar(ruta)
