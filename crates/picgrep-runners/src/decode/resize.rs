//! RGB8 resizing. Each thread keeps its resizer, whose scratch memory is costly to allocate.

use std::cell::RefCell;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

use super::DecodedImage;
use crate::error::RunnerError;

thread_local! {
    static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

/// SIMD-accelerated RGB8 resize using `fast_image_resize`.
pub fn resize_rgb(img: &DecodedImage, dst_w: u32, dst_h: u32) -> Result<Vec<u8>, RunnerError> {
    let src = ImageRef::new(img.width, img.height, &img.rgb, PixelType::U8x3)
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    RESIZER
        .with_borrow_mut(|resizer| resizer.resize(&src, &mut dst, Some(&opts)))
        .map_err(|e| RunnerError::Resize(e.to_string()))?;
    Ok(dst.into_vec())
}
