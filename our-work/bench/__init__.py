"""Algoritmos de BenchMARL (Meta, sobre TorchRL) en nuestro mercado de bancos.

    entorno.py    MultiBankEnv en formato TorchRL + la tarea de BenchMARL
    entrenar.py   entrena todos los algoritmos y semillas en cola (se puede reanudar)
    adaptador.py  carga un modelo de BenchMARL con la misma interfaz que IPPO (actuar)
    evaluar.py    los evalúa con nuestro protocolo (e2_ippo.evaluar) -> results/e2/evaluacion.csv
"""
