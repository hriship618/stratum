#[derive(Clone, Copy)]
pub struct Interval {
    pub start: i64,
    pub end: i64,
}

pub struct ConvParams {
    pub kernel: i64,
    pub stride: i64,
    pub padding: i64,
    pub dilation: i64,
}

#[derive(Clone, Copy)]
pub struct Region2D {
    pub y: Interval,
    pub x: Interval,
}

pub struct Conv2DParams {
    //for each axis
    pub y: ConvParams,
    pub x: ConvParams,
}

pub struct LayerPlan {
    pub input: Region2D,
    pub output: Region2D,
    pub padding: Padding2D,
}

pub struct TilePlan {
    pub output: Region2D,
    pub layers: Vec<LayerPlan>,
}

pub struct Padding2D {
    pub top: i64,
    pub bottom: i64,
    pub left: i64,
    pub right: i64,
}

impl Interval {
    pub fn new(start: i64, end: i64) -> Self {
        assert!(start <= end);

        Self { start, end }
    }

    pub fn length(&self) -> i64 {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
    pub fn clip(&self, size: i64) -> Interval {
        // Restrict the interval to [0, size)
        assert!(size >= 0);
        let start = self.start.max(0).min(size);
        let end = self.end.max(0).min(size);
        Interval::new(start, end)
    }
}

impl ConvParams {
    pub fn required_input(&self, output: &Interval) -> Interval {
        assert!(!output.is_empty());
        let Interval {
            start: out_start,
            end: out_end,
        } = *output;
        let in_start = out_start * self.stride - self.padding;
        let in_end =
            (out_end - 1) * self.stride - self.padding + self.dilation * (self.kernel - 1) + 1;

        Interval::new(in_start, in_end)
    }

    pub fn output_size(&self, input_size: i64) -> i64 {
        ((input_size + 2 * self.padding - self.dilation * (self.kernel - 1) - 1) / self.stride) + 1
    }
}
impl Region2D {
    pub fn clip(&self, height: i64, width: i64) -> Region2D {
        // Clip both axes independently
        let y = self.y.clip(height);
        let x = self.x.clip(width);
        Region2D { y, x }
    }
}

impl Conv2DParams {
    pub fn required_input(&self, output: &Region2D) -> Region2D {
        let y = self.y.required_input(&output.y);
        let x = self.x.required_input(&output.x);
        Region2D { y, x }
    }
    pub fn output_shape(&self, height: i64, width: i64) -> (i64, i64) {
        let out_height = self.y.output_size(height);
        let out_width = self.x.output_size(width);
        (out_height, out_width)
    }
}

impl Padding2D {
    pub fn from_regions(required: &Region2D, clipped: &Region2D) -> Self {
        // Calculate the padding by comparing the required and clipped regions
        let top = clipped.y.start - required.y.start;
        let bottom = required.y.end - clipped.y.end;
        let left = clipped.x.start - required.x.start;
        let right = required.x.end - clipped.x.end;

        Self {
            top,
            bottom,
            left,
            right,
        }
    }
}

pub fn required_input_for_multiple(layers: &[Conv2DParams], output: &Region2D) -> Region2D {
    let mut current_output = *output;
    for layer in layers.iter().rev() {
        current_output = layer.required_input(&current_output);
    }
    current_output
}

//multiple convolution output shapes
pub fn infer_shapes(layers: &[Conv2DParams], height: i64, width: i64) -> Vec<(i64, i64)> {
    let mut shapes = Vec::with_capacity(layers.len() + 1);
    shapes.push((height, width));
    let (mut current_height, mut current_width) = (height, width);

    for layer in layers {
        let shape = layer.output_shape(current_height, current_width);
        shapes.push(shape);
        current_height = shape.0;
        current_width = shape.1;
    }

    shapes
}

pub fn plan_tile(
    layers: &[Conv2DParams],
    height: i64,
    width: i64,
    output: &Region2D,
) -> Vec<LayerPlan> {
    let shapes = infer_shapes(layers, height, width);
    let mut current_output = *output;
    let mut plans = Vec::with_capacity(layers.len());

    for (i, layer) in layers.iter().enumerate().rev() {
        let required = layer.required_input(&current_output);
        let clipped = required.clip(shapes[i].0, shapes[i].1);

        plans.push(LayerPlan {
            input: clipped,
            output: current_output,
            padding: Padding2D::from_regions(&required, &clipped),
        });

        current_output = clipped;
    }

    plans.reverse();
    plans
}

pub fn generate_tiles(height: i64, width: i64, tile_height: i64, tile_width: i64) -> Vec<Region2D> {
    assert!(tile_height > 0 && tile_width > 0);
    assert!(height >= 0 && width >= 0);

    let mut tiles = Vec::new();

    for y in (0..height).step_by(tile_height as usize) {
        for x in (0..width).step_by(tile_width as usize) {
            let y_end = (y + tile_height).min(height);
            let x_end = (x + tile_width).min(width);

            tiles.push(Region2D {
                y: Interval::new(y, y_end),
                x: Interval::new(x, x_end),
            });
        }
    }

    tiles
}

pub fn plan_network(
    layers: &[Conv2DParams],
    height: i64,
    width: i64,
    tile_height: i64,
    tile_width: i64,
) -> Vec<TilePlan> {
    let mut plans = Vec::new();
    let shapes = infer_shapes(layers, height, width);
    let (out_height, out_width) = *shapes.last().unwrap();

    let tiles = generate_tiles(out_height, out_width, tile_height, tile_width);
    for tile in tiles {
        let layers_plan = plan_tile(layers, height, width, &tile);
        plans.push(TilePlan {
            output: tile,
            layers: layers_plan,
        });
    }

    plans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interval() {
        let interval = Interval::new(10, 20);

        assert_eq!(interval.length(), 10);
        assert!(!interval.is_empty());
    }

    #[test]
    fn test_empty_interval() {
        let interval = Interval::new(5, 5);

        assert!(interval.is_empty());
    }
    #[test]
    fn test_required_input() {
        let conv = ConvParams {
            kernel: 3,
            stride: 2,
            padding: 1,
            dilation: 1,
        };

        let output = Interval::new(10, 20);
        let input = conv.required_input(&output);

        assert_eq!(input.start, 19);
        assert_eq!(input.end, 40);
    }
    #[test]
    fn test_required_input_2d() {
        let conv = Conv2DParams {
            y: ConvParams {
                kernel: 3,
                stride: 1,
                padding: 1,
                dilation: 1,
            },
            x: ConvParams {
                kernel: 5,
                stride: 2,
                padding: 2,
                dilation: 1,
            },
        };

        let output = Region2D {
            y: Interval::new(10, 20),
            x: Interval::new(10, 20),
        };

        let input = conv.required_input(&output);

        assert_eq!(input.y.start, 9);
        assert_eq!(input.y.end, 21);
        assert_eq!(input.x.start, 18);
        assert_eq!(input.x.end, 41);
    }
    #[test]
    fn test_clip() {
        let interval = Interval::new(-3, 515);
        let clipped = interval.clip(512);

        assert_eq!(clipped.start, 0);
        assert_eq!(clipped.end, 512);

        let outside = Interval::new(520, 530).clip(512);

        assert!(outside.is_empty());
        assert_eq!(outside.start, 512);
    }
    #[test]
    fn test_multiple_convolutions() {
        let layers: Vec<Conv2DParams> = (0..3)
            .map(|_| Conv2DParams {
                y: ConvParams {
                    kernel: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
                x: ConvParams {
                    kernel: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
            })
            .collect();

        let output = Region2D {
            y: Interval::new(64, 128),
            x: Interval::new(64, 128),
        };

        let input = required_input_for_multiple(&layers, &output);

        assert_eq!(input.y.start, 61);
        assert_eq!(input.y.end, 131);
        assert_eq!(input.x.start, 61);
        assert_eq!(input.x.end, 131);
    }
    #[test]
    fn test_empty_chain() {
        assert_eq!(infer_shapes(&[], 512, 512), vec![(512, 512)]);
    }
    #[test]
    fn test_plan_tile_boundary() {
        let layers: Vec<Conv2DParams> = (0..3)
            .map(|_| Conv2DParams {
                y: ConvParams {
                    kernel: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
                x: ConvParams {
                    kernel: 3,
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                },
            })
            .collect();

        let output = Region2D {
            y: Interval::new(0, 64),
            x: Interval::new(0, 64),
        };

        let plans = plan_tile(&layers, 512, 512, &output);

        assert_eq!(plans.len(), 3);

        for (i, plan) in plans.iter().enumerate() {
            assert_eq!(plan.input.y.start, 0);
            assert_eq!(plan.input.x.start, 0);
            assert_eq!(plan.input.y.end, 67 - i as i64);
            assert_eq!(plan.input.x.end, 67 - i as i64);
            assert_eq!(plan.output.y.end, 66 - i as i64);
            assert_eq!(plan.output.x.end, 66 - i as i64);
            assert_eq!(plan.padding.top, 1);
            assert_eq!(plan.padding.left, 1);
            assert_eq!(plan.padding.bottom, 0);
            assert_eq!(plan.padding.right, 0);
        }
    }
    #[test]
    fn test_generate_tiles() {
        let tiles = generate_tiles(512, 512, 64, 64);
        assert_eq!(tiles.len(), 64);

        let tiles = generate_tiles(150, 206, 64, 64);
        assert_eq!(tiles.len(), 12);

        let last = tiles.last().unwrap();

        assert_eq!(last.y.start, 128);
        assert_eq!(last.y.end, 150);
        assert_eq!(last.x.start, 192);
        assert_eq!(last.x.end, 206);
    }
}
