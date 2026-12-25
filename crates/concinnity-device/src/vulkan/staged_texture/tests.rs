use super::*;

#[test]
fn each_subresource_is_copied_from_where_it_was_packed() {
    let extent = |size| vk::Extent3D {
        width: size,
        height: size,
        depth: 1,
    };
    let (large, small) = ([0u8; 64], [0u8; 16]);
    let regions = copy_regions(&[
        Subresource {
            mip: 0,
            layer: 0,
            extent: extent(2),
            data: &large,
        },
        Subresource {
            mip: 0,
            layer: 5,
            extent: extent(2),
            data: &large,
        },
        Subresource {
            mip: 1,
            layer: 0,
            extent: extent(1),
            data: &small,
        },
    ]);
    let found: Vec<_> = regions
        .iter()
        .map(|region| {
            let to = region.image_subresource;
            (
                region.buffer_offset,
                to.mip_level,
                to.base_array_layer,
                to.layer_count,
                region.image_extent.width,
            )
        })
        .collect();
    assert_eq!(
        found,
        [(0, 0, 0, 1, 2), (64, 0, 5, 1, 2), (128, 1, 0, 1, 1)]
    );
    assert!(regions.iter().all(|r| r.buffer_row_length == 0));
}
