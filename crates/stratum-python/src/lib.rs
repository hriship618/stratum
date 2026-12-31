use pyo3::prelude::*;
use stratum_core::Interval;

use stratum_core::{ConvParams, Conv2DParams, Region2D};

type AxisParams = (i64, i64, i64, i64);
type ConvSpec = (AxisParams, AxisParams);

type RegionCoords = (i64, i64, i64, i64);
type LayerSpec = (RegionCoords, RegionCoords, RegionCoords);
type TileSpec = (RegionCoords, Vec<LayerSpec>);

#[pyfunction]
fn interval_length(start: i64, end: i64) -> i64 {
    let interval = Interval::new(start, end);
    interval.length()
}

#[pymodule]
fn stratum_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interval_length, m)?)?;
    m.add_function(wrap_pyfunction!(plan_network, m)?)?;
    Ok(())
}

fn to_conv_params(p: AxisParams) -> ConvParams {
    ConvParams {
        kernel: p.0,
        stride: p.1,
        padding: p.2,
        dilation: p.3,
    }
}

fn region_coords(r: &Region2D) -> RegionCoords {
    (r.y.start, r.y.end, r.x.start, r.x.end)
}

#[pyfunction]
fn plan_network(
    layers: Vec<ConvSpec>,
    height: i64,
    width: i64,
    tile_height: i64,
    tile_width: i64,
) -> Vec<TileSpec> {
    let mut convs = Vec::new();

    for (y, x) in layers {
        convs.push(Conv2DParams {
            y: to_conv_params(y),
            x: to_conv_params(x),
        });
    }

    let plans = stratum_core::plan_network(
        &convs, height, width, tile_height, tile_width,
    );

    let mut result = Vec::new();

    for tile in plans {
        let mut layer_specs = Vec::new();

        for layer in tile.layers {
            let padding = (
                layer.padding.left,
                layer.padding.right,
                layer.padding.top,
                layer.padding.bottom,
            );

            layer_specs.push((
                region_coords(&layer.input),
                region_coords(&layer.output),
                padding,
            ));
        }

        result.push((region_coords(&tile.output), layer_specs));
    }

    result
}