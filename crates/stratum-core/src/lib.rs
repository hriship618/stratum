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
}

impl ConvParams {
    pub fn required_input(&self, output: &Interval) -> Interval {
        assert!(!output.is_empty());
        let Interval { start: out_start, end: out_end } = *output; 
        let in_start = out_start * self.stride - self.padding;
        let in_end = (out_end - 1) * self.stride - self.padding + self.dilation * (self.kernel - 1) + 1;

        Interval::new(in_start, in_end)
    }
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
}