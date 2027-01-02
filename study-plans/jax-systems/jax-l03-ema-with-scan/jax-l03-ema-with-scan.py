import jax
import jax.numpy as jnp

def ema_scan(values: jax.Array, decay: jax.Array) -> dict:
    """
    Returns a dict with final_state of shape (D,) and corrected of shape (T, D), both float32.
    """
    x_seq = jnp.asarray(values, dtype=jnp.float32)
    beta = jnp.asarray(decay, dtype=jnp.float32)
    one_minus_beta = jnp.float32(1.0) - beta

    init_m = jnp.zeros_like(x_seq[0], dtype=jnp.float32)
    init_beta_pow = jnp.float32(1.0)

    def step(carry, x_t):
        m_prev, beta_pow_prev = carry
        m_t = beta * m_prev + one_minus_beta * x_t
        beta_pow_t = beta_pow_prev * beta
        denom = jnp.float32(1.0) - beta_pow_t
        corrected_t = m_t / denom
        return (m_t, beta_pow_t), corrected_t

    (final_state, _), corrected = jax.lax.scan(
        step,
        (init_m, init_beta_pow),
        x_seq,
    )

    return {
        "final_state": jnp.asarray(final_state, dtype=jnp.float32),
        "corrected": jnp.asarray(corrected, dtype=jnp.float32),
    }
