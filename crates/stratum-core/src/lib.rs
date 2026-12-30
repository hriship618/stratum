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
}