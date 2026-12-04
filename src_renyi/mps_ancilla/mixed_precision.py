"""
mixed_precision.py
==================
Precision mixta para el entrenamiento MC: las contracciones de la ancilla (mps_overlap_aligned, usada por las parejas de
la pureza en tilted_loss/purity_lowvar y por la energia VMC) se hacen en complex64; el resultado vuelve a complex128, y
ARViT, los logs, las normas y las acumulaciones siguen en float64.  La F exacta (training.make_loss_fns) no se toca.
Medido a N=10 χ32 (data/gap_arch/precision/report.json): P rel 1e-6, coseno del gradiente 0.99999, error del gradiente
~0.4 % del ruido MC entre lotes; tiempo por paso 37.1 -> 8.9 s (4.2x) en la RTX 5060.
Uso: from src_renyi.mps_ancilla.mixed_precision import enable_mixed; enable_mixed()   (antes de construir las funciones)
"""
import jax
import jax.numpy as jnp


def overlap_c64(M1, M2, chi):
    """Como models.mps_overlap_aligned, con la contraccion en complex64 y salida complex128."""
    P = M1.shape[0]
    v0 = jnp.zeros((P, chi, chi), jnp.complex64).at[:, 0, 0].set(1.0)

    def step(v, ms):
        m1, m2 = ms
        X = jnp.einsum("pim,paij->pajm", v, m1)
        return jnp.einsum("pajm,pamn->pjn", X, jnp.conj(m2)), None

    v, _ = jax.lax.scan(jax.checkpoint(step), v0, (jnp.moveaxis(M1.astype(jnp.complex64), 1, 0),
                                                   jnp.moveaxis(M2.astype(jnp.complex64), 1, 0)))
    return v[:, 0, 0].astype(jnp.complex128)


def enable_mixed():
    from . import models, tilted_loss, vmc_energy
    for m in (models, tilted_loss, vmc_energy):
        m.mps_overlap_aligned = overlap_c64
