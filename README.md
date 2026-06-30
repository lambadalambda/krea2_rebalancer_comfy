# Krea2 Conditioning Rebalancer

Experimental ComfyUI node for scaling Krea2's 12 flattened text-encoder tap layers in a `CONDITIONING` tensor.

Use it between the Krea2 text conditioning node and the sampler/model input inside a Krea2 workflow.

Default test vector:

```text
1, 1, 1, 1, 1, 1, 1, 2.5, 5.0, 1.1, 4.0, 1.0
```

Recommended first experiment:

- `mode`: `delta_from_one`
- `multiplier`: `2.0`
- `normalize_mean`: `false`
- `expected_hidden_size`: `2560`

The node returns the modified conditioning and a string showing the final applied multipliers.
