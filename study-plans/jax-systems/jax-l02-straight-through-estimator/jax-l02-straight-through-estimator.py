import jax
import jax.numpy as jnp

def ste_fake_quantize(x, scale, qmin, qmax, cotangent):
    """
    Returns: dict with the quantized values and the straight-through grads
    """
    @jax.custom_vjp
    def quantize(t):
        return scale * jnp.clip(jnp.round(t / scale), qmin, qmax)

    def quantize_fwd(t):
        return quantize(t), t

    def quantize_bwd(t, upstream):
        ratio = t / scale
        inside = (ratio >= qmin) & (ratio <= qmax)
        return (jnp.where(inside, upstream, 0.0),)

    quantize.defvjp(quantize_fwd, quantize_bwd)

    values, pullback = jax.vjp(quantize, x)
    (grads,) = pullback(cotangent)
    return {"values": values, "grads": grads}