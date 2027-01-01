import torch


def region_area(region):
    y0, y1, x0, x1 = region
    return (y1 - y0) * (x1 - x0)


def estimate_conv_bytes(layer, layer_plan, batch_size, bytes_per_element):
    input_region, output_region, padding = layer_plan
    left, right, top, bottom = padding

    input_height = input_region[1] - input_region[0]
    input_width = input_region[3] - input_region[2]
    padded_input_area = (
        input_height + top + bottom
    ) * (
        input_width + left + right
    )

    input_bytes = (
        batch_size * layer.in_channels * region_area(input_region)
        * bytes_per_element
    )
    padded_input_bytes = (
        batch_size * layer.in_channels * padded_input_area
        * bytes_per_element
    )
    output_bytes = (
        batch_size * layer.out_channels * region_area(output_region)
        * bytes_per_element
    )

    return input_bytes + padded_input_bytes + output_bytes


def estimate_tile_bytes(
    layers,
    tile_plan,
    batch_size,
    input_channels,
    bytes_per_element,
    collecting_stats=False,
):
    output_region, layer_plans = tile_plan
    input_region = layer_plans[0][0] if layer_plans else output_region
    elements = batch_size * input_channels * region_area(input_region)
    peak = 0
    conv_idx = 0

    for layer in layers:
        if isinstance(layer, torch.nn.Conv2d):
            layer_plan = layer_plans[conv_idx]
            peak = max(
                peak,
                estimate_conv_bytes(
                    layer, layer_plan, batch_size, bytes_per_element
                ),
            )
            elements = (
                batch_size
                * layer.out_channels
                * region_area(layer_plan[1])
            )
            conv_idx += 1
        elif isinstance(layer, torch.nn.ReLU):
            peak = max(peak, 2 * elements * bytes_per_element)
        elif isinstance(layer, torch.nn.InstanceNorm2d):
            if layer.track_running_stats:
                operation_bytes = 2 * elements * bytes_per_element
            else:
                operation_bytes = elements * (
                    2 * bytes_per_element + 24
                )
            peak = max(peak, operation_bytes)
        else:
            raise NotImplementedError(
                f"Unsupported layer type: {type(layer).__name__}"
            )

    if collecting_stats:
        peak = max(
            peak,
            elements * (bytes_per_element + 16),
        )

    return peak
