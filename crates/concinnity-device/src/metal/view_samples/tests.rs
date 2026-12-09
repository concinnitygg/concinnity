// The view sampling as the GPU runs it, against the same scan on the CPU: a
// synthetic depth over cells cut short on each axis, a row of cleared cells
// and a tie for the nearest texel samples to the cells the CPU reads off it,
// each stamped with the serial.

use concinnity_engine::gfx::render_types::{ViewSampleCell, ViewSampleParams};
use objc2_metal::{
    MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _,
};

use super::ViewSamplesGpu;
use crate::metal::test_gpu::{depth_texture, test_device};

const WIDTH: u32 = 150;
const HEIGHT: u32 = 90;
const CELL: u32 = 20;
// The two texels tied for the nearest in the cell at column 2, row 2.
const TIED: [[u32; 2]; 2] = [[52, 41], [45, 47]];

// Device depth for texel (x, y): cleared over the first row of cells, rising
// across the rest, with two texels tied nearest in one cell.
fn depth_at(x: u32, y: u32) -> f32 {
    if y < CELL {
        0.0
    } else if TIED.contains(&[x, y]) {
        0.99
    } else {
        0.05 + 0.9 * (x as f32 / WIDTH as f32) * (y as f32 / HEIGHT as f32)
    }
}

fn params() -> ViewSampleParams {
    ViewSampleParams {
        width: WIDTH,
        height: HEIGHT,
        cell: CELL,
        columns: WIDTH.div_ceil(CELL),
        rows: HEIGHT.div_ceil(CELL),
        serial: 41,
        spot: [7, 13],
    }
}

fn pack([x, y]: [u32; 2]) -> u32 {
    (y << 16) | x
}

// The kernel's scan, on the CPU: the depth at each cell's spot, and its
// nearest texel, the greatest packed one among ties, or the spot where the
// cell is cleared.
fn expected(p: &ViewSampleParams) -> Vec<ViewSampleCell> {
    let mut cells = Vec::new();
    for row in 0..p.rows {
        for column in 0..p.columns {
            let origin = [column * p.cell, row * p.cell];
            let spot = [
                (origin[0] + p.spot[0]).min(p.width - 1),
                (origin[1] + p.spot[1]).min(p.height - 1),
            ];
            // The kernel's atomic max: the depth's bits, then the packed texel.
            let mut nearest = (0_u32, 0_u32);
            for y in origin[1]..(origin[1] + p.cell).min(p.height) {
                for x in origin[0]..(origin[0] + p.cell).min(p.width) {
                    nearest = nearest.max((depth_at(x, y).to_bits(), pack([x, y])));
                }
            }
            cells.push(ViewSampleCell {
                depth: depth_at(spot[0], spot[1]),
                nearest: f32::from_bits(nearest.0),
                texel: if nearest.0 > 0 { nearest.1 } else { pack(spot) },
                serial: p.serial,
            });
        }
    }
    cells
}

#[test]
fn the_kernel_samples_every_cell_as_the_cpu_does_on_gpu() {
    concinnity_shader::require_dxc!();
    let Some(device) = test_device() else {
        return;
    };
    let gpu = ViewSamplesGpu::new(&device, false, 1).expect("sampling");
    let p = params();
    let depth = depth_texture(&device, [WIDTH, HEIGHT], depth_at);
    let queue = device.newCommandQueue().expect("queue");
    let cmd = queue.commandBuffer().expect("command buffer");
    let enc = cmd.computeCommandEncoder().expect("encoder");
    gpu.dispatch(&enc, &depth, &p, 0);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();

    let want = expected(&p);
    let got = &gpu.read(0).expect("slot")[..want.len()];
    // The row of cleared cells falls back to its spot, the tie to the
    // greater packed texel, and the last row and column are cut short.
    assert!(
        want.iter()
            .take(p.columns as usize)
            .all(|c| c.nearest == 0.0)
    );
    let tied = &want[(2 * p.columns + 2) as usize];
    assert_eq!(tied.texel, pack(TIED[1]));
    assert_eq!(got, &want[..]);
}
