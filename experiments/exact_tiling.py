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

if __name__ == "__main__":
    main()