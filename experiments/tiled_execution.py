import torch
import torch.nn.functional as F
import stratum_native


def execute_conv_tile(conv, input_tile, padding):
    input_padded = F.pad(input_tile, padding)
    output = F.conv2d(
        input_padded,
        conv.weight,
        conv.bias,
        conv.stride,
        padding=0,
        dilation=conv.dilation,
        groups=conv.groups,
    )
    return output


def execute_tile(layers, x, tile_plan):
    output_region, layer_plans = tile_plan

    input_region, _, _ = layer_plans[0]
    y0, y1, x0, x1 = input_region
    current = x[:, :, y0:y1, x0:x1]

    conv_idx = 0
    for layer in layers:
        if isinstance(layer, torch.nn.Conv2d):
            _, _, padding = layer_plans[conv_idx]
            current = execute_conv_tile(layer, current, padding)
            conv_idx += 1
        elif isinstance(layer, torch.nn.ReLU):
            current = layer(current)
        else:
            raise NotImplementedError(
                f"Unsupported layer type: {type(layer).__name__}"
            )

    return current

def execute_network(layers, x, plans):
    out_height = max(plan[0][1] for plan in plans)
    out_width = max(plan[0][3] for plan in plans)

    first_plan = plans[0]
    tile = execute_tile(layers, x, first_plan)
    output = tile.new_empty(
        (tile.shape[0], tile.shape[1], out_height, out_width)
    )

    y0, y1, x0, x1 = first_plan[0]
    output[:, :, y0:y1, x0:x1] = tile

    for tile_plan in plans[1:]:
        tile = execute_tile(layers, x, tile_plan)
        y0, y1, x0, x1 = tile_plan[0]
        output[:, :, y0:y1, x0:x1] = tile

    return output


def main():
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 1, 3, padding=1),
    )
    model.eval()

    x = torch.randn(1, 1, 512, 512)

    specs = [((3, 1, 1, 1), (3, 1, 1, 1))] * 3

    plans = stratum_native.plan_network(
        specs, 512, 512, 64, 64
    )

    with torch.inference_mode():
        full_output = model(x)

        for idx in [0, 9, 63]:
            actual = execute_tile(model, x, plans[idx])

            y0, y1, x0, x1 = plans[idx][0]
            expected = full_output[:, :, y0:y1, x0:x1]

            print("Tile:", idx)
            print("Max error:", (actual - expected).abs().max().item())
            print("Equivalent:", torch.allclose(
                actual, expected, atol=1e-6, rtol=1e-5
            ))

    with torch.inference_mode():
        reference = model(x)
        tiled = execute_network(model, x, plans)

    print("Reference shape:", reference.shape)
    print("Tiled shape:", tiled.shape)
    print("Mean error:", (tiled - reference).abs().mean().item())
    print("Max error:", (tiled - reference).abs().max().item())
    print("Equivalent:", torch.allclose(
        tiled, reference, atol=1e-6, rtol=1e-5
    ))


if __name__ == "__main__":
    main()