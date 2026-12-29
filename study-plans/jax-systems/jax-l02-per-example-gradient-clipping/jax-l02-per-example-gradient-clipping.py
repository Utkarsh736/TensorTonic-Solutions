import jax
import jax.numpy as jnp

def per_example_clipped_gradient(params: dict, x: jax.Array, y: jax.Array, max_norm: float) -> dict:
    """
    Returns a dict with the averaged clipped grads (keys w and b) and the float32 per-example norms.
    """
    params_f32 = {
        "w": jnp.asarray(params["w"], dtype=jnp.float32),
        "b": jnp.asarray(params["b"], dtype=jnp.float32),
    }
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    y_f32 = jnp.asarray(y, dtype=jnp.float32)
    max_norm_f32 = jnp.asarray(max_norm, dtype=jnp.float32)

    def single_loss(p: dict[str, jax.Array], xi: jax.Array, yi: jax.Array) -> jax.Array:
        pred = jnp.dot(xi, p["w"]) + p["b"]
        err = pred - yi
        return jnp.asarray(0.5, dtype=jnp.float32) * err * err

    per_example_grads = jax.vmap(jax.grad(single_loss), in_axes=(None, 0, 0))(
        params_f32, x_f32, y_f32
    )
    gw = per_example_grads["w"]  
    gb = per_example_grads["b"]  

    w_sq_sum = jnp.sum(gw * gw, axis=-1)
    norms = jnp.sqrt(w_sq_sum + gb * gb)

    scale = jnp.minimum(
        jnp.asarray(1.0, dtype=jnp.float32),
        max_norm_f32 / jnp.where(norms > 0.0, norms, jnp.asarray(1.0, dtype=jnp.float32)),
    )
    scale = jnp.where(norms > 0.0, scale, jnp.asarray(0.0, dtype=jnp.float32))

    clipped_w = gw * scale[:, None]
    clipped_b = gb * scale

    return {
        "grads": {
            "w": jnp.asarray(jnp.mean(clipped_w, axis=0), dtype=jnp.float32),
            "b": jnp.asarray(jnp.mean(clipped_b, axis=0), dtype=jnp.float32),
        },
        "norms": jnp.asarray(norms, dtype=jnp.float32),
    }
