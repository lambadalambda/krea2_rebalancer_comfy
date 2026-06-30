import logging

import torch


DEFAULT_KREA2_REBALANCE = "1, 1, 1, 1, 1, 1, 1, 2.5, 5.0, 1.1, 4.0, 1.0"


def _parse_multipliers(text):
    values = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise ValueError("layer_multipliers must contain at least one number")
    return values


def _apply_multiplier_mode(values, multiplier, mode):
    if mode == "delta_from_one":
        return [1.0 + ((v - 1.0) * multiplier) for v in values]
    if mode == "direct":
        return [v * multiplier for v in values]
    if mode == "raw_vector":
        return values
    raise ValueError(f"unknown mode: {mode}")


def _normalize(values):
    mean = sum(values) / len(values)
    if mean == 0:
        raise ValueError("cannot normalize multipliers with zero mean")
    return [v / mean for v in values]


def _scale_krea2_condition_tensor(tensor, factors, expected_hidden_size, strict_krea2_shape):
    if not torch.is_tensor(tensor) or tensor.ndim != 3:
        return tensor, False

    feature_dim = tensor.shape[-1]
    layer_count = len(factors)

    if feature_dim % layer_count != 0:
        if strict_krea2_shape:
            raise ValueError(
                f"conditioning feature dimension {feature_dim} is not divisible by {layer_count} multipliers"
            )
        return tensor, False

    hidden_size = feature_dim // layer_count
    if expected_hidden_size > 0 and hidden_size != expected_hidden_size:
        if strict_krea2_shape:
            raise ValueError(
                f"expected hidden size {expected_hidden_size}, got {hidden_size} from feature dimension {feature_dim}"
            )
        return tensor, False

    factor_tensor = torch.tensor(factors, dtype=tensor.dtype, device=tensor.device).view(1, 1, layer_count, 1)
    reshaped = tensor.reshape(tensor.shape[0], tensor.shape[1], layer_count, hidden_size)
    return (reshaped * factor_tensor).reshape_as(tensor), True


class Krea2ConditioningRebalancer:
    """Experimental per-tap scaling for Krea2's flattened 12-layer conditioning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "layer_multipliers": (
                    "STRING",
                    {
                        "default": DEFAULT_KREA2_REBALANCE,
                        "multiline": False,
                        "tooltip": "Comma-separated multipliers for Krea2's 12 tapped text-encoder layers.",
                    },
                ),
                "multiplier": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": -20.0,
                        "max": 20.0,
                        "step": 0.05,
                        "tooltip": "Global strength applied according to the selected mode.",
                    },
                ),
                "mode": (
                    ["delta_from_one", "direct", "raw_vector"],
                    {
                        "default": "delta_from_one",
                        "tooltip": "delta_from_one keeps 1.0 neutral: final = 1 + (value - 1) * multiplier.",
                    },
                ),
                "normalize_mean": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Rescale final multipliers so their average is 1.0.",
                    },
                ),
                "expected_hidden_size": (
                    "INT",
                    {
                        "default": 2560,
                        "min": 0,
                        "max": 16384,
                        "step": 1,
                        "tooltip": "Krea2 uses 2560. Set to 0 to allow any hidden size divisible by the multiplier count.",
                    },
                ),
                "strict_krea2_shape": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Raise an error if the conditioning tensor does not look like Krea2 conditioning.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "applied_multipliers")
    FUNCTION = "rebalance"
    CATEGORY = "model/conditioning/experimental"

    def rebalance(
        self,
        conditioning,
        layer_multipliers,
        multiplier,
        mode,
        normalize_mean,
        expected_hidden_size,
        strict_krea2_shape,
    ):
        base_values = _parse_multipliers(layer_multipliers)
        final_values = _apply_multiplier_mode(base_values, multiplier, mode)
        if normalize_mean:
            final_values = _normalize(final_values)

        out = []
        scaled_count = 0
        for item in conditioning:
            cond_tensor = item[0]
            metadata = item[1].copy()
            scaled_tensor, did_scale = _scale_krea2_condition_tensor(
                cond_tensor,
                final_values,
                expected_hidden_size,
                strict_krea2_shape,
            )
            if did_scale:
                scaled_count += 1
            out.append([scaled_tensor, metadata])

        if scaled_count == 0:
            logging.warning("Krea2ConditioningRebalancer did not scale any conditioning tensors.")

        report = ", ".join(f"{v:.6g}" for v in final_values)
        return (out, report)


NODE_CLASS_MAPPINGS = {
    "Krea2ConditioningRebalancer": Krea2ConditioningRebalancer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2ConditioningRebalancer": "Krea2 Conditioning Rebalancer (Experimental)",
}
