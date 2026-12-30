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

pub struct Conv2DParams { //for each axis
    pub y: ConvParams,
    pub x: ConvParams,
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
        let Interval { start: out_start, end: out_end } = *output; 
        let in_start = out_start * self.stride - self.padding;
        let in_end = (out_end - 1) * self.stride - self.padding + self.dilation * (self.kernel - 1) + 1;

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

pub fn required_input_for_multiple(
    layers: &[Conv2DParams],
    output: &Region2D,
) -> Region2D {
    let mut current_output = *output;
    for layer in layers.iter().rev() {
        current_output = layer.required_input(&current_output);
    }
    current_output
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
                kernel: 3, stride: 1, padding: 1, dilation: 1,
            },
            x: ConvParams {
                kernel: 5, stride: 2, padding: 2, dilation: 1,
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
                    kernel: 3, stride: 1, padding: 1, dilation: 1,
                },
                x: ConvParams {
                    kernel: 3, stride: 1, padding: 1, dilation: 1,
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
}