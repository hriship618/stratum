from pyexpat import features

import torch 

class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)
    
class NormalizedCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1),
            torch.nn.InstanceNorm2d(8),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=8, out_channels=1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

#split 512x512 into 64 64x64 tiles and run cnn on each part
def naive_tiling_inf(model, x, tile_size):
    B, C, H, W = x.shape
    output = torch.empty_like(x)
    with torch.inference_mode():
        for i in range(0, H, tile_size):
            for j in range(0, W, tile_size):
                y_end = min(i + tile_size, H)
                x_end = min(j + tile_size, W)
                output[:, :, i:y_end, j:x_end] = model(x[:, :, i:y_end, j:x_end])
    return output

# adding halos, 70x70 in this case since 3 kernel size and stride 1 and then retain the center 64x64
def exact_tiling_inf(model, x, tile_size, halo):
    B, C, H, W = x.shape
    output = torch.empty_like(x)
    with torch.inference_mode():
        for i in range(0, H, tile_size):
            for j in range(0, W, tile_size):
                y_end, x_end = min(i + tile_size, H), min(j + tile_size, W)
                iny0 = max(i - halo, 0)
                inx0 = max(j - halo, 0)
                iny1 = min(y_end + halo, H)
                inx1 = min(x_end + halo, W)

                tile = model(x[:, :, iny0:iny1, inx0:inx1])
                output[:, :, i:y_end, j:x_end] = tile[:, :, (i-iny0):(i-iny0 + y_end-i), (j-inx0):(j-inx0 + x_end-j)]
                
    return output

def compute_global_stats(model, x, tile_size, halo = 1):
    B, C, H, W = x.shape

    out_channels = model.net[0].out_channels
    sum_feat = torch.zeros((B, out_channels, 1, 1), dtype=torch.float64, device=x.device)
    sum_sq_feat = torch.zeros((B, out_channels, 1, 1), dtype=torch.float64, device=x.device)
    count = 0
    with torch.inference_mode():
        for i in range(0, H, tile_size):
            for j in range(0, W, tile_size):
                y_end, x_end = min(i + tile_size, H), min(j + tile_size, W)
                iny0 = max(i - halo, 0)
                inx0 = max(j - halo, 0)
                iny1 = min(y_end + halo, H)
                inx1 = min(x_end + halo, W)
    
                features = model.net[0](x[:, :, iny0:iny1, inx0:inx1])
                cy0, cx0 = i - iny0, j - inx0
                core = features[:, :, cy0 : cy0 + (y_end - i), cx0 : cx0 + (x_end - j)].to(torch.float64)
                sum_feat += core.sum(dim=[2,3], keepdim=True)
                sum_sq_feat += (core ** 2).sum(dim=[2,3], keepdim=True)
                count += (y_end - i) * (x_end - j)

    mean = sum_feat / count
    var = torch.clamp(sum_sq_feat / count - mean ** 2, min=0.0)    
    return mean, var

def normalized_tiling_inf(model, x, tile_size, halo):
    B, C, H, W = x.shape
    output = torch.empty_like(x)

    with torch.inference_mode():
        mean, var = compute_global_stats(model, x, tile_size)
        eps = model.net[1].eps

        for i in range(0, H, tile_size):
            for j in range(0, W, tile_size):
                y_end = min(i + tile_size, H)
                x_end = min(j + tile_size, W)

                iny0 = max(i - halo, 0)
                inx0 = max(j - halo, 0)
                iny1 = min(y_end + halo, H)
                inx1 = min(x_end + halo, W)

                #first convolution
                features = model.net[0](x[:, :, iny0:iny1, inx0:inx1])

                #normalize using global stats
                normalized = (features - mean) / torch.sqrt(var + eps)
                normalized = normalized.to(features.dtype)

                #remaining layers, skipping InstanceNorm
                tile = model.net[2:](normalized)

                # crop and assemble
                output[:, :, i:y_end, j:x_end] = tile[
                    :, :, i-iny0:y_end-iny0, j-inx0:x_end-inx0
                ]

    return output

def compute_receptive_field(model):
    r = 1
    j = 1 

    for layer in model.net:
        if isinstance(layer, torch.nn.Conv2d):
            k = layer.kernel_size[0]
            d = layer.dilation[0]
            s = layer.stride[0]
            r = r + (k - 1) * d * j
            j = j * s

    
    halo = (r-1) // 2;
    return r, halo


def main():
    torch.manual_seed(42) 
    model = SimpleCNN(); 
    model.eval()

    input_tensor = torch.randn(1, 1, 512, 512)  
    with torch.inference_mode():
        output_tensor = model(input_tensor)

    print(output_tensor.shape)

    tiled_output = naive_tiling_inf(model, input_tensor, 64)

    error = torch.abs(output_tensor - tiled_output)

    print("Mean absolute error:", error.mean().item())
    print("Max absolute error:", error.max().item())

    exact_output = exact_tiling_inf(model, input_tensor, 64, 3)

    error = torch.abs(output_tensor - exact_output)

    print("Exact mean absolute error:", error.mean().item())
    print("Exact max absolute error:", error.max().item())

    print("Equivalent:", torch.allclose(
        output_tensor, exact_output, atol=1e-6, rtol=1e-5
    ))

    torch.manual_seed(42)
    norm_model = NormalizedCNN()
    norm_model.eval()

    x = torch.randn(1, 1, 512, 512)

    with torch.inference_mode():
        norm_ref = norm_model(x)

    norm_naive = naive_tiling_inf(norm_model, x, tile_size=64)
    norm_exact = exact_tiling_inf(norm_model, x, tile_size=64, halo=3)

    print("norm naive matches:", torch.allclose(norm_ref, norm_naive, atol=1e-5))
    print("norm naive max diff:", (norm_ref - norm_naive).abs().max().item())
    print("norm exact matches:", torch.allclose(norm_ref, norm_exact, atol=1e-6))
    print("norm exact max diff:", (norm_ref - norm_exact).abs().max().item())

    with torch.inference_mode():
        features = norm_model.net[0](input_tensor).double()

        ref_mean = features.mean(dim=(2, 3), keepdim=True)
        ref_var = features.var(dim=(2, 3), correction=0, keepdim=True)

        mean, var = compute_global_stats(norm_model, input_tensor, 64)

    print("Mean max error:", (mean - ref_mean).abs().max().item())
    print("Variance max error:", (var - ref_var).abs().max().item())

    with torch.inference_mode():
        ref = norm_model(input_tensor)
        result = normalized_tiling_inf(norm_model, input_tensor, 64, 3)

    error = (ref - result).abs()

    print("Global norm mean error:", error.mean().item())
    print("Global norm max error:", error.max().item())
    print("Equivalent:", torch.allclose(ref, result, atol=1e-6, rtol=1e-5))

    r, halo = compute_receptive_field(model)

    print("Receptive field:", r)
    print("Required halo:", halo)

    exact_output = exact_tiling_inf(model, input_tensor, 64, halo)

    print("Equivalent:", torch.allclose(
        output_tensor, exact_output, atol=1e-6, rtol=1e-5
    ))

if __name__ == "__main__":
    main()