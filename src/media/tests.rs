use super::*;
use std::io::Cursor;

struct LimitedWriter {
    written: usize,
    limit: usize,
}

impl Write for LimitedWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.written + buf.len() > self.limit {
            return Err(std::io::Error::other("write limit reached"));
        }
        self.written += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn test_dir(name: &str) -> Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "flyingfish-media-test-{}-{}-{}",
        std::process::id(),
        name,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path)?;
    Ok(path)
}

#[test]
fn mesh_reader_round_trips_both_writers() -> Result<()> {
    let rows = 10usize;
    let positions: Vec<f32> = (0..rows)
        .flat_map(|row| [row as f32 * 0.5, -(row as f32), (row as f32) + 0.25])
        .collect();
    let triangles: Vec<i32> = (0..rows - 2)
        .flat_map(|i| [i as i32, i as i32 + 1, 9])
        .collect();
    let rgb: Vec<u8> = (0..rows).flat_map(|row| [1 + row as u8, 2, 3]).collect();
    let extras_source: Vec<f32> = (0..rows).map(|row| row as f32 * 7.0).collect();
    let extras = [("quality", extras_source.as_slice())];
    let mesh = MeshWrite {
        positions: &positions,
        triangles: &triangles,
        rgb: Some(&rgb),
        extras: &extras,
    };
    let mut ply = Vec::new();
    write_ply(&mut ply, &mesh)?;
    let read = read_mesh(&ply, "ply")?;
    assert_eq!(read.positions, positions, "ply positions");
    assert_eq!(read.triangles, triangles, "ply triangles");
    let text = String::from_utf8_lossy(&ply);
    assert!(text.starts_with("ply\nformat binary_little_endian 1.0\nelement vertex 10\n"));
    assert!(text.contains(
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float quality\n"
    ));
    assert!(text.contains("element face 8\nproperty list uchar int vertex_index\nend_header\n"));
    let header_end = ply.windows(10).position(|w| w == b"end_header").unwrap() + 11;
    let body = &ply[header_end..];
    // Vertex row stride is 12 + 3 + 4 bytes; face stride is 1 + 12 bytes.
    assert_eq!(body.len(), rows * 19 + 8 * 13);
    assert_eq!(&body[0..12], &[0u8, 0, 0, 0, 0, 0, 0, 128, 0, 0, 128, 62]);
    assert_eq!(&body[12..15], &[1, 2, 3]);
    assert_eq!(&body[15..19], &[0u8, 0, 0, 0]);
    let v9 = &body[9 * 19..10 * 19];
    assert_eq!(&v9[0..4], &4.5f32.to_le_bytes());
    assert_eq!(&v9[12..15], &[10, 2, 3]);
    assert_eq!(&v9[15..19], &63.0f32.to_le_bytes());
    let faces = &body[rows * 19..];
    assert_eq!(faces[0], 3);
    assert_eq!(&faces[1..13], &[0u8, 0, 0, 0, 1, 0, 0, 0, 9, 0, 0, 0]);

    let mut obj = Vec::new();
    write_obj(&mut obj, &mesh)?;
    let read = read_mesh(&obj, "obj")?;
    assert_eq!(read.positions, positions, "obj positions");
    assert_eq!(read.triangles, triangles, "obj triangles");
    let obj_text = String::from_utf8(obj)?;
    let lines: Vec<&str> = obj_text.lines().collect();
    assert_eq!(lines.len(), rows + rows - 2);
    assert!(lines[9].starts_with("v 4.5 -9 9.25 0.039215688 0.007843138 0.011764706"));
    assert_eq!(lines[rows], "f 1 2 10");

    let truncated =
        b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nend_header\n";
    assert!(
        read_mesh(truncated, "ply").is_err(),
        "truncated PLY accepted"
    );
    let huge_ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 6148914691236517206\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nend_header\n";
    assert!(read_mesh(huge_ply, "ply").is_err());
    let mut bad_order = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty uchar red\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nend_header\n".to_vec();
    bad_order.extend_from_slice(&[0u8; 13]);
    assert!(read_mesh(&bad_order, "ply").is_err());

    let relative = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf -3 -2 -1\nf 1 2 -4\n";
    let read = read_mesh(relative.as_bytes(), "obj")?;
    assert_eq!(read.positions.len(), 12, "relative OBJ positions");
    assert_eq!(read.triangles, vec![1, 2, 3, 0, 1, 0]);
    assert!(
        read_mesh("v 0 0 0\nf 1 2 -3\n".as_bytes(), "obj").is_err(),
        "relative index past the vertices accepted"
    );
    assert!(
        read_mesh(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3 4\n".as_bytes(),
            "obj",
        )
        .is_err(),
        "non-triangular OBJ face accepted"
    );
    assert!(read_mesh(b"v 1.0 2.0\nv 3.0 4.0 5.0\n", "obj").is_err());
    assert!(read_mesh(b"v 1.0 NaN 3.0\n", "obj").is_err());
    for bad_index in [-1, i32::MAX] {
        assert!(
            write_obj(
                Vec::new(),
                &MeshWrite {
                    positions: &[0.0, 0.0, 0.0],
                    triangles: &[bad_index, 0, 0],
                    rgb: None,
                    extras: &[],
                },
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn png_round_trip_preserves_rgb8() -> Result<()> {
    let mut pixels = vec![0u8; 64 * 64 * 3];
    for (idx, byte) in pixels.iter_mut().enumerate() {
        *byte = ((idx * 73 + 19) & 0xff) as u8;
    }
    let mut bytes = Vec::new();
    write_png(&mut bytes, 64, 64, &pixels)?;
    let mut decoder = png::Decoder::new(Cursor::new(bytes.as_slice()));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let mut decoded = vec![0; reader.output_buffer_size().context("PNG buffer size")?];
    let info = reader.next_frame(&mut decoded)?;
    assert_eq!(info.color_type, png::ColorType::Rgb);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    assert_eq!(&decoded[..info.buffer_size()], pixels.as_slice());
    assert!(write_png(Vec::new(), 64, 64, &pixels[..pixels.len() - 1]).is_err());
    assert!(
        write_png(
            LimitedWriter {
                written: 0,
                limit: bytes.len() - 4,
            },
            64,
            64,
            &pixels,
        )
        .is_err()
    );
    Ok(())
}

fn rgb_to_yuv(rgb: [i64; 3], shift: u32) -> [u8; 3] {
    let [r, g, b] = rgb;
    let rounding = 1i64 << (shift - 1);
    let quantize = |value: i64, offset: i64| {
        ((value + rounding) >> shift)
            .saturating_add(offset)
            .clamp(0, 255) as u8
    };
    [
        quantize(19595 * r + 38470 * g + 7471 * b, 0),
        quantize(-11058 * r - 21710 * g + 32768 * b, 128),
        quantize(32768 * r - 27439 * g - 5329 * b, 128),
    ]
}

fn write_y4m_serial(
    mut writer: impl Write,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frames: usize,
    video: &[u8],
) -> Result<()> {
    let (frame_bytes, pixels) = y4m_extents(width, height, frames, video)?;
    ensure!(fps.0 > 0 && fps.1 > 0, "invalid Y4M frame rate");
    writeln!(
        writer,
        "YUV4MPEG2 W{width} H{height} F{}:{} Ip A1:1 C420jpeg XCOLORRANGE=FULL",
        fps.0, fps.1
    )?;
    let chroma_pixels = pixels / 4;
    let mut y = Vec::with_capacity(pixels);
    let mut u = Vec::with_capacity(chroma_pixels);
    let mut v = Vec::with_capacity(chroma_pixels);
    for frame in 0..frames {
        let rgb = &video[frame * frame_bytes..(frame + 1) * frame_bytes];
        y.clear();
        u.clear();
        v.clear();
        for pixel in rgb.as_chunks::<3>().0 {
            y.push(
                rgb_to_yuv(
                    [
                        i64::from(pixel[0]),
                        i64::from(pixel[1]),
                        i64::from(pixel[2]),
                    ],
                    16,
                )[0],
            );
        }
        for row in (0..height).step_by(2) {
            for col in (0..width).step_by(2) {
                let mut sum = [0i64; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let offset = ((row + dy) * width + col + dx) * 3;
                        for channel in 0..3 {
                            sum[channel] += i64::from(rgb[offset + channel]);
                        }
                    }
                }
                let yuv = rgb_to_yuv(sum, 18);
                u.push(yuv[1]);
                v.push(yuv[2]);
            }
        }
        writer.write_all(b"FRAME\n")?;
        writer.write_all(&y)?;
        writer.write_all(&u)?;
        writer.write_all(&v)?;
    }
    Ok(())
}

#[test]
fn y4m_round_trip_preserves_frame_and_chroma_layout() -> Result<()> {
    let red = [255, 0, 0];
    let green = [0, 255, 0];
    let mixed = [red, green, [0, 0, 255], [255, 255, 255]].concat();
    let video = [red.repeat(4), mixed].concat();
    let mut bytes = Vec::new();
    write_y4m(&mut bytes, 2, 2, (24, 1), 2, &video)?;
    let header = b"YUV4MPEG2 W2 H2 F24:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n";
    assert!(bytes.starts_with(header));
    let frame_bytes = 6 + 4 + 1 + 1;
    assert_eq!(bytes.len(), header.len() + 2 * frame_bytes);
    let first = &bytes[header.len()..header.len() + frame_bytes];
    assert_eq!(&first[..6], b"FRAME\n");
    assert_eq!(&first[6..10], [76; 4]);
    assert_eq!((first[10], first[11]), (85, 255));
    let second = &bytes[header.len() + frame_bytes..];
    assert_eq!(&second[..6], b"FRAME\n");
    let expected_y: Vec<u8> = [red, green, [0, 0, 255], [255, 255, 255]]
        .iter()
        .map(|pixel| {
            (0.299 * f64::from(pixel[0])
                + 0.587 * f64::from(pixel[1])
                + 0.114 * f64::from(pixel[2]))
            .round() as u8
        })
        .collect();
    assert_eq!(&second[6..10], expected_y);
    let mean = |channel: usize| {
        [red, green, [0, 0, 255], [255, 255, 255]]
            .iter()
            .map(|pixel| f64::from(pixel[channel]))
            .sum::<f64>()
            / 4.0
    };
    let (r, g, b) = (mean(0), mean(1), mean(2));
    assert_eq!(
        (second[10], second[11]),
        (
            (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0).round() as u8,
            (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0).round() as u8
        )
    );
    Ok(())
}

#[test]
fn y4m_parallel_and_wav_buffered_match_serial_definition() -> Result<()> {
    let build_rgb = |width: usize, height: usize, frames: usize| -> Vec<u8> {
        let mut rgb = Vec::with_capacity(frames * width * height * 3);
        let corners: [[u8; 3]; 8] = [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [1, 127, 254],
            [254, 128, 1],
            [128, 0, 255],
        ];
        for frame in 0..frames {
            for row in 0..height {
                for col in 0..width {
                    if row + 2 >= height && col + 2 >= width {
                        let idx = (frame + (row & 1) * 2 + (col & 1)) % corners.len();
                        rgb.extend_from_slice(&corners[idx]);
                    } else {
                        let base = frame * 131 + row * 73 + col * 37;
                        rgb.push((base % 256) as u8);
                        rgb.push(((base * 5 + 17) % 256) as u8);
                        rgb.push(((base * 11 + 83) % 256) as u8);
                    }
                }
            }
        }
        rgb
    };
    for (width, height, frames) in [(14, 10, 1), (66, 10, 37)] {
        let rgb = build_rgb(width, height, frames);
        let mut expected = Vec::new();
        write_y4m_serial(&mut expected, width, height, (24, 1), frames, &rgb)?;
        let mut actual = Vec::new();
        write_y4m(&mut actual, width, height, (24, 1), frames, &rgb)?;
        assert_eq!(
            actual, expected,
            "Y4M mismatch for {width}x{height}x{frames}"
        );
        if (width, height, frames) == (14, 10, 1) {
            let mut mutant = actual.clone();
            let last = mutant.len() - 1;
            mutant[last] ^= 1;
            assert_ne!(mutant, expected, "edge-chroma mutant must be detected");
        }
    }
    for (width, height) in [(13, 10), (14, 9)] {
        let rgb = vec![0u8; width * height * 3];
        assert!(write_y4m(Vec::new(), width, height, (24, 1), 1, &rgb).is_err());
    }
    let multi = build_rgb(14, 10, 37);
    assert!(
        write_y4m(
            LimitedWriter {
                written: 0,
                limit: 128,
            },
            14,
            10,
            (24, 1),
            37,
            &multi,
        )
        .is_err()
    );

    let mut samples = vec![-1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -0.25];
    samples.extend((0..50_000).map(|i| ((i * 37 % 4096) as f32 / 2048.0) - 1.0));
    let mut actual_wav = Vec::new();
    write_wav(&mut actual_wav, 48000, 2, &samples)?;
    let mut expected_wav = Vec::with_capacity(44 + samples.len() * 2);
    let data_bytes = (samples.len() * 2) as u32;
    expected_wav.extend_from_slice(b"RIFF");
    expected_wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    expected_wav.extend_from_slice(b"WAVEfmt ");
    expected_wav.extend_from_slice(&16u32.to_le_bytes());
    expected_wav.extend_from_slice(&1u16.to_le_bytes());
    expected_wav.extend_from_slice(&2u16.to_le_bytes());
    expected_wav.extend_from_slice(&48000u32.to_le_bytes());
    expected_wav.extend_from_slice(&(48000u32 * 4).to_le_bytes());
    expected_wav.extend_from_slice(&4u16.to_le_bytes());
    expected_wav.extend_from_slice(&16u16.to_le_bytes());
    expected_wav.extend_from_slice(b"data");
    expected_wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in &samples {
        let quantized = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        expected_wav.extend_from_slice(&quantized.to_le_bytes());
    }
    assert_eq!(actual_wav, expected_wav);
    assert!(write_wav(Vec::new(), 48000, 2, &[0.0]).is_err());
    assert!(write_wav(Vec::new(), 48000, 1, &[f32::NAN]).is_err());
    Ok(())
}

#[test]
fn wav_reader_decodes_pcm16_pcm24_and_f32_with_chunk_padding() -> Result<()> {
    fn container(encoding: u16, bits: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"JUNK");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&[0x7f, 0]);
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&encoding.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        let align = bits / 8;
        bytes.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
        bytes.extend_from_slice(&align.to_le_bytes());
        bytes.extend_from_slice(&bits.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    let pcm16: Vec<_> = [-32768i16, 0, 32767]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    let decoded = read_wav(Cursor::new(container(1, 16, 16000, &pcm16)), 16000)?;
    assert_eq!(decoded, [-1.0, 0.0, 32767.0 / 32768.0]);
    let pcm24: Vec<_> = [-8388608i32, 0, 8388607]
        .into_iter()
        .flat_map(|value| {
            let bytes = value.to_le_bytes();
            [bytes[0], bytes[1], bytes[2]]
        })
        .collect();
    let decoded = read_wav(Cursor::new(container(1, 24, 16000, &pcm24)), 16000)?;
    assert_eq!(decoded, [-1.0, 0.0, 8388607.0 / 8388608.0]);
    let f32_data: Vec<_> = [-1.0f32, 0.25, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let decoded = read_wav(Cursor::new(container(3, 32, 16000, &f32_data)), 16000)?;
    assert_eq!(decoded, [-1.0, 0.25, 1.0]);
    let nan = f32::NAN.to_le_bytes();
    assert!(read_wav(Cursor::new(container(3, 32, 16000, &nan)), 16000).is_err());
    assert!(read_wav(Cursor::new(container(1, 16, 8000, &pcm16)), 16000).is_err());
    Ok(())
}

#[test]
fn timed_text_writers_preserve_timestamps_and_overlap() -> Result<()> {
    let segments = vec![
        TextSegment {
            start: 0.0,
            end: 1.25,
            text: "hello".into(),
        },
        TextSegment {
            start: 1.25,
            end: 2.5,
            text: "world".into(),
        },
    ];
    let mut srt = Vec::new();
    write_srt(&mut srt, &segments)?;
    assert_eq!(
        String::from_utf8(srt)?,
        "1\n00:00:00,000 --> 00:00:01,250\nhello\n\n2\n00:00:01,250 --> 00:00:02,500\nworld\n\n"
    );
    let mut vtt = Vec::new();
    write_vtt(&mut vtt, &segments)?;
    assert_eq!(
        String::from_utf8(vtt)?,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nhello\n\n00:00:01.250 --> 00:00:02.500\nworld\n\n"
    );
    let speakers = vec![
        TextSegment {
            start: 0.0,
            end: 2.0,
            text: "speaker_0".into(),
        },
        TextSegment {
            start: 1.0,
            end: 2.5,
            text: "speaker_1".into(),
        },
    ];
    let mut rttm = Vec::new();
    write_rttm(&mut rttm, "clip", &speakers)?;
    assert_eq!(
        String::from_utf8(rttm)?,
        "SPEAKER clip 1 0.000 2.000 <NA> <NA> speaker_0 <NA> <NA>\nSPEAKER clip 1 1.000 1.500 <NA> <NA> speaker_1 <NA> <NA>\n"
    );
    assert!(
        write_srt(
            Vec::new(),
            &[TextSegment {
                start: f64::NAN,
                end: 1.0,
                text: "bad".into(),
            }]
        )
        .is_err()
    );
    assert!(milliseconds((u64::MAX as f64) / 1000.0).is_err());
    Ok(())
}

#[test]
#[ignore = "requires ffmpeg on PATH"]
fn mp4_mux_round_trip_decodes_video_and_audio() -> Result<()> {
    let directory = test_dir("mp4-round-trip")?;
    let output = directory.join("out.mp4");
    let (width, height, frames) = (4, 2, 2);
    let video: Vec<u8> = (0..frames)
        .flat_map(|frame| {
            let a = [frame as u8, (3 * frame) as u8, (7 * frame) as u8];
            let index = frame * 2 + 1;
            let b = [index as u8, (3 * index) as u8, (7 * index) as u8];
            [a, a, b, b, a, a, b, b].concat()
        })
        .collect();
    let audio: Vec<f32> = (0..480)
        .flat_map(|index| [index as f32 / 4800.0, -(index as f32) / 4800.0])
        .collect();
    let mut encoded = Vec::new();
    write_y4m(&mut encoded, width, height, (24, 1), frames, &video)?;
    let header_len = b"YUV4MPEG2 W4 H2 F24:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".len();
    assert_eq!(
        &encoded[header_len + 6..header_len + 6 + 12],
        &[0, 0, 3, 3, 0, 0, 3, 3, 128, 130, 128, 127]
    );
    let raw_y4m = directory.join("input.y4m");
    std::fs::write(&raw_y4m, encoded)?;
    let raw_decoded = tool_stdout(
        "Y4M test decode",
        "ffmpeg",
        &[
            "-v",
            "error",
            "-i",
            raw_y4m.to_str().context("test Y4M path")?,
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        Duration::from_secs(60),
        video.len() + 1,
    )?;
    assert_eq!(raw_decoded.len(), video.len());
    let raw_delta = raw_decoded
        .iter()
        .zip(&video)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .context("decoded Y4M is empty")?;
    assert!(raw_delta <= 2, "raw Y4M RGB max delta {raw_delta}");
    mux_mp4(
        &output,
        Y4mVideo {
            width,
            height,
            fps: (24, 1),
            frames,
            video: video.clone(),
        },
        Some((48000, 2, &audio)),
    )?;
    let output_text = output.to_str().context("test output path")?;
    let probe = tool_stdout(
        "MP4 test probe",
        "ffprobe",
        &[
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height",
            "-of",
            "json",
            output_text,
        ],
        Duration::from_secs(60),
        64 * 1024,
    )?;
    let probe: serde_json::Value = serde_json::from_slice(&probe)?;
    let streams = probe["streams"].as_array().context("probe streams")?;
    assert!(streams.iter().any(|stream| {
        stream["codec_type"] == "video" && stream["width"] == width && stream["height"] == height
    }));
    assert!(streams.iter().any(|stream| stream["codec_type"] == "audio"));
    let decoded = tool_stdout(
        "MP4 test decode",
        "ffmpeg",
        &[
            "-v",
            "error",
            "-i",
            output_text,
            "-map",
            "0:v:0",
            "-vf",
            "scale=in_range=full:out_range=full:in_color_matrix=bt601:out_color_matrix=bt601",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        Duration::from_secs(60),
        video.len() + 1,
    )?;
    assert_eq!(decoded.len(), video.len());
    let max_delta = decoded
        .iter()
        .zip(&video)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .context("decoded MP4 is empty")?;
    assert!(
        max_delta <= 2,
        "MP4 RGB max delta {max_delta}; decoded={decoded:?}; original={video:?}"
    );
    assert!(!directory.read_dir()?.any(|entry| {
        entry
            .expect("read test directory")
            .path()
            .extension()
            .is_some_and(|extension| extension == "wav")
    }));
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn failed_mp4_mux_removes_temporary_wav_and_partial_output() -> Result<()> {
    let directory = test_dir("mp4-failure")?;
    let output = directory.join("out.mp4");
    assert!(
        mux_with_tool(
            "ffmpeg-not-on-path-kimi",
            &output,
            Y4mVideo {
                width: 2,
                height: 2,
                fps: (24, 1),
                frames: 1,
                video: vec![255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0],
            },
            Some((48000, 1, &[0.0; 48])),
        )
        .is_err()
    );
    assert_eq!(directory.read_dir()?.count(), 0);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn tool_child_disables_thp_without_changing_parent() -> Result<()> {
    fn thp_enabled(text: &str) -> Result<u32> {
        text.lines()
            .find_map(|line| line.strip_prefix("THP_enabled:"))
            .context("THP_enabled missing from /proc/self/status")?
            .trim()
            .parse::<u32>()
            .context("invalid THP_enabled value")
    }
    fn parent_thp_enabled() -> Result<u32> {
        let _lock = THP_SPAWN_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        thp_enabled(&std::fs::read_to_string("/proc/self/status")?)
    }
    let parent_before = parent_thp_enabled()?;
    assert_eq!(parent_before, 1, "expected parent THP_enabled: 1");
    let child_status = tool_stdout(
        "THP status probe",
        "cat",
        &["/proc/self/status"],
        Duration::from_secs(10),
        64 * 1024,
    )?;
    let child_text = std::str::from_utf8(&child_status)?;
    assert_eq!(thp_enabled(child_text)?, 0, "expected child THP_enabled: 0");
    let parent_after = parent_thp_enabled()?;
    assert_eq!(
        parent_after, 1,
        "expected parent THP_enabled: 1 after spawn"
    );
    assert!(
        tool_stdout(
            "THP missing tool probe",
            "flyingfish-nonexistent-tool-thp",
            &[],
            Duration::from_secs(10),
            64 * 1024,
        )
        .is_err()
    );
    let parent_after_err = parent_thp_enabled()?;
    assert_eq!(
        parent_after_err, 1,
        "expected parent THP_enabled: 1 after failed spawn"
    );
    Ok(())
}
