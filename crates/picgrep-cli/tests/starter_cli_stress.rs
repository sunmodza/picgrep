use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use image::{ImageBuffer, ImageFormat, Rgb};

#[test]
fn cli_release_stress_2500_mixed_formats_corrupt_pipe_jsonl_limit_and_contact_sheet() {
    let home = tempfile::tempdir().unwrap();
    let root = tempfile::tempdir().unwrap();

    // Create 5 nested subdirectories (one per v1 image format: JPEG, PNG, WebP, BMP, TIFF)
    let dirs = [
        ("jpeg", "jpg", ImageFormat::Jpeg),
        ("png", "png", ImageFormat::Png),
        ("webp", "webp", ImageFormat::WebP),
        ("bmp", "bmp", ImageFormat::Bmp),
        ("tiff", "tiff", ImageFormat::Tiff),
    ];
    for (sub, _, _) in &dirs {
        fs::create_dir_all(root.path().join(sub)).unwrap();
    }

    let sharp_red = ImageBuffer::from_fn(32, 32, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([235u8, 20, 20])
        } else {
            Rgb([180u8, 10, 10])
        }
    });
    let sharp_green = ImageBuffer::from_fn(32, 32, |x, y| {
        if ((x / 4) + (y / 4)) % 2 == 0 {
            Rgb([20u8, 220, 30])
        } else {
            Rgb([10u8, 165, 20])
        }
    });
    let blurry_dark = ImageBuffer::from_pixel(32, 32, Rgb([18u8, 18, 18]));

    let mut all_paths = Vec::with_capacity(2550);

    // 500 images per format x 5 formats = 2,500 valid images:
    //   100 sharp red, 100 sharp green, 300 blurry dark per format
    //   => 500 sharp red + 500 sharp green = 1,000 matching `-blur -dark (red | green)`
    //   => 1,500 blurry dark short-circuited by `-blur`!
    for (fmt_idx, (sub, ext, fmt)) in dirs.iter().enumerate() {
        let dir = root.path().join(sub);
        // Pre-encode templates once per format for ultra-fast fixture generation,
        // and use unique per-file bytes for BMP while testing all 5 decoders cleanly!
        for i in 0..100u32 {
            let p_red = dir.join(format!("r_{fmt_idx}_{i:03}.{ext}"));
            let mut img = sharp_red.clone();
            if *fmt == ImageFormat::Bmp {
                img.put_pixel(0, 0, Rgb([230, (i & 0x1F) as u8, ((i >> 5) & 0x1F) as u8]));
            }
            img.save_with_format(&p_red, *fmt).unwrap();
            all_paths.push(p_red);

            let p_green = dir.join(format!("g_{fmt_idx}_{i:03}.{ext}"));
            let mut img_g = sharp_green.clone();
            if *fmt == ImageFormat::Bmp {
                img_g.put_pixel(0, 0, Rgb([(i & 0x1F) as u8, 215, ((i >> 5) & 0x1F) as u8]));
            }
            img_g.save_with_format(&p_green, *fmt).unwrap();
            all_paths.push(p_green);
        }
        for i in 0..300u32 {
            let p_dark = dir.join(format!("d_{fmt_idx}_{i:03}.{ext}"));
            blurry_dark.save_with_format(&p_dark, *fmt).unwrap();
            all_paths.push(p_dark);
        }
    }

    // Add 50 corrupted / 0-byte / truncated files across extensions
    for i in 0..25u32 {
        let p = root.path().join(format!("zero_{i:02}.png"));
        fs::write(&p, b"").unwrap();
        all_paths.push(p);
    }
    for i in 0..25u32 {
        let p = root.path().join(format!("trunc_{i:02}.jpg"));
        fs::write(&p, [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, (i as u8)]).unwrap();
        all_paths.push(p);
    }

    let bin = env!("CARGO_BIN_EXE_picgrep");

    // 1. Cold recursive scan across all 2,550 files (JPEG/PNG/WebP/BMP/TIFF + 50 corrupt)
    let t_cold = Instant::now();
    let cold = Command::new(bin)
        .env("PICGREP_HOME", home.path())
        .args([
            "-r",
            "--explain",
            "-blur -dark (red | green)",
            root.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let cold_ms = t_cold.elapsed().as_millis();
    assert_eq!(cold.status.code(), Some(0));
    let cold_lines: Vec<String> = String::from_utf8(cold.stdout)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(cold_lines.len(), 1000);
    let cold_err = String::from_utf8_lossy(&cold.stderr);
    assert!(cold_err.contains("scanned: 2550 | matched: 1000 | corrupt skipped: 50"));

    // 2. Warm cached recursive scan -> identical output & huge speedup
    let t_warm = Instant::now();
    let warm = Command::new(bin)
        .env("PICGREP_HOME", home.path())
        .args([
            "-r",
            "--explain",
            "-blur -dark (red | green)",
            root.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let warm_ms = t_warm.elapsed().as_millis();
    assert_eq!(warm.status.code(), Some(0));
    let warm_lines: Vec<String> = String::from_utf8(warm.stdout)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(cold_lines, warm_lines);

    // 3. Invert match count (`-r -v -c blur`) -> should equal 1,000 non-blurry images
    let inv = Command::new(bin)
        .env("PICGREP_HOME", home.path())
        .args(["-r", "-v", "-c", "blur", root.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(inv.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&inv.stdout).trim(), "1000");

    // 4. Stdin piping 2,550 paths + `--jsonl` + `--limit 25` + `--contact-sheet`
    let sheet = root.path().join("stress_25_sheet.jpg");
    let t_pipe = Instant::now();
    let mut child = Command::new(bin)
        .env("PICGREP_HOME", home.path())
        .args([
            "--jsonl",
            "--limit",
            "25",
            "--contact-sheet",
            sheet.to_str().unwrap(),
            "-blur red",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for p in &all_paths {
            let _ = writeln!(stdin, "{}", p.display());
        }
    }
    let pipe_out = child.wait_with_output().unwrap();
    let pipe_ms = t_pipe.elapsed().as_millis();
    assert_eq!(pipe_out.status.code(), Some(0));
    let jsonl_lines: Vec<&str> = std::str::from_utf8(&pipe_out.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(jsonl_lines.len(), 25);
    for l in &jsonl_lines {
        let v: serde_json::Value = serde_json::from_str(l).unwrap();
        assert!(v.get("path").is_some());
        assert!(v.get("blake3").is_some());
    }
    assert!(sheet.exists());

    eprintln!(
        "[UseCase 5: CLI Binary 2,550 mixed-format files (JPG/PNG/WebP/BMP/TIFF + 50 corrupt)] cold={}ms, warm={}ms, stdin-pipe(--limit 25 + --jsonl + 25-tile sheet)={}ms",
        cold_ms, warm_ms, pipe_ms
    );
}
