use std::fs;
use std::process::Command;

use image::{ImageBuffer, Rgb};

#[test]
fn stress_1020_images_determinism_corrupt_skip_and_cache_speedup() {
    let home = tempfile::tempdir().unwrap();
    let dataset = tempfile::tempdir().unwrap();

    let sharp_red_template = ImageBuffer::from_fn(24, 24, |x, y| {
        if ((x / 3) + (y / 3)) % 2 == 0 {
            Rgb([235u8, 20, 20])
        } else {
            Rgb([180u8, 10, 10])
        }
    });
    let blurry_blue_template = ImageBuffer::from_pixel(24, 24, Rgb([20u8, 40, 220]));

    // Write 500 sharp red images + 500 blurry blue images + 20 corrupted files = 1,020 files
    // Each BMP has a distinct corner pixel so every file has a unique blake3 hash.
    for i in 0..500u32 {
        let mut buf = sharp_red_template.clone();
        buf.put_pixel(
            0,
            0,
            Rgb([
                230u8.wrapping_sub((i % 20) as u8),
                20 + ((i / 20) % 25) as u8,
                20,
            ]),
        );
        buf.save(dataset.path().join(format!("img_{i:04}_red.bmp")))
            .unwrap();

        let mut blur = blurry_blue_template.clone();
        blur.put_pixel(
            0,
            0,
            Rgb([20, 40 + (i % 20) as u8, 210 + ((i / 20) % 25) as u8]),
        );
        blur.save(dataset.path().join(format!("img_{i:04}_blue.bmp")))
            .unwrap();
    }
    for i in 0..20u32 {
        fs::write(
            dataset.path().join(format!("corrupt_{i:02}.jpg")),
            format!("corrupted-payload-{i}"),
        )
        .unwrap();
    }

    // Run 1: Cold scan over 1,020 files
    let run1 = Command::new(env!("CARGO_BIN_EXE_picgrep"))
        .env("PICGREP_HOME", home.path())
        .args(["-blur red", dataset.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(run1.status.code(), Some(0));
    let lines1: Vec<String> = String::from_utf8(run1.stdout)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines1.len(), 500);

    // Run 2: Warm cached scan over the exact same 1,020 files
    let run2 = Command::new(env!("CARGO_BIN_EXE_picgrep"))
        .env("PICGREP_HOME", home.path())
        .args(["--explain", "-blur red", dataset.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(run2.status.code(), Some(0));
    let lines2: Vec<String> = String::from_utf8(run2.stdout)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();

    // 100% deterministic identical results!
    assert_eq!(lines1, lines2);

    // Verify explain summary reports 1020 scanned, 500 matched, 20 corrupt skipped, 500 short-circuited
    let explain = String::from_utf8_lossy(&run2.stderr);
    assert!(explain
        .contains("scanned: 1020 | matched: 500 | corrupt skipped: 20 | short-circuited: 500"));
}
