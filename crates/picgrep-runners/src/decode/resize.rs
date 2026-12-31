//! RGB8 resizing. Each thread keeps its resizer, whose scratch memory is costly to allocate.

use std::cell::RefCell;

use fast_image_resize::images::{TypedImage, TypedImageRef};
use fast_image_resize::pixels::U8x3;
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};

use super::DecodedImage;
use crate::error::RunnerError;

thread_local! {
    static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

/// SIMD-accelerated RGB8 resize using `fast_image_resize`. Naming the pixel type keeps the code
/// for all the other ones out of the binary.
pub fn resize_rgb(img: &DecodedImage, dst_w: u32, dst_h: u32) -> Result<Vec<u8>, RunnerError> {
    let src = TypedImageRef::<U8x3>::from_buffer(img.width, img.height, &img.rgb)
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    let mut resized = vec![0; dst_w as usize * dst_h as usize * 3];
    let mut dst = TypedImage::<U8x3>::from_buffer(dst_w, dst_h, &mut resized)
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    RESIZER
        .with_borrow_mut(|resizer| resizer.resize_typed(&src, &mut dst, Some(&opts)))
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    Ok(resized)
}
