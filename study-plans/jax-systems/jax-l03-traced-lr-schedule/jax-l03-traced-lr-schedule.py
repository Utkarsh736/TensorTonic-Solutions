import jax
import jax.numpy as jnp

def lr_schedule(step: jax.Array, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> jax.Array:
    """
    Returns the float32 learning rate for every entry of step, with the same shape as step.
    """
    step_f32 = jnp.asarray(step, dtype=jnp.float32)
    peak = jnp.float32(peak_lr)
    floor = jnp.float32(min_lr)
    warmup = jnp.float32(warmup_steps)
    decay_span = jnp.float32(total_steps - warmup_steps)

    warmup_lr = peak * (step_f32 / warmup)

    progress = jnp.clip((step_f32 - warmup) / decay_span, 0.0, 1.0)
    cosine_decay = floor + 0.5 * (peak - floor) * (1.0 + jnp.cos(jnp.pi * progress))

    lr = jnp.where(step_f32 < warmup, warmup_lr, cosine_decay)
    return jnp.asarray(lr, dtype=jnp.float32)
