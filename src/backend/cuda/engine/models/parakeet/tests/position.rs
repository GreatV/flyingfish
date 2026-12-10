use super::super::*;

#[test]
fn position_slots_fit_exact_device_budget() {
    let keys = [86, 88, 90, 92, 94, 96, 98];
    let choose = |keys: &[u32], bytes| {
        PositionSlot::within_budget(keys, 1024, 24, bytes)
            .into_iter()
            .map(|s| s.key_rows)
            .collect::<Vec<_>>()
    };
    assert!(PositionSlot::within_budget(&[72], 512, 17, 4_978_687).is_empty());
    assert_eq!(
        PositionSlot::within_budget(&[72], 512, 17, 4_978_688).len(),
        1
    );
    assert!(choose(&[60], 11_698_175).is_empty());
    assert_eq!(choose(&[60], 11_698_176), [60]);
    assert_eq!(choose(&keys, 16_809_984), [86]);
    assert_eq!(choose(&keys, 125_927_423), keys[..6]);
    assert_eq!(choose(&keys, 125_927_424), keys);
}

#[test]
#[ignore = "GPU and published Nemotron model"]
fn nemotron_steady_position_projections_match_uncached_chunks() -> Result<()> {
    let engine = ParakeetEncoder::load_nemotron(
        Path::new(&std::env::var("FF_NEMOTRON_MODEL")?),
        &Device::new(0)?,
    )?;
    let mut host = engine.stream()?;
    let mut candidate = engine.stream()?;
    for index in 0..16 {
        let frames = if index == 0 { 25 } else { 32 };
        let mel: Vec<f32> = (0..frames * 128)
            .map(|i| ((i * 17 + index * 23) % 251) as f32 / 73.0 - 1.5)
            .collect();
        let expected = engine.encode_chunk(&mut host, &mel)?;
        let encoded = {
            let tag = if index == 14 {
                c"speech.positions.cold"
            } else if index == 15 {
                c"speech.positions.hit"
            } else {
                c"speech.positions.ramp"
            };
            let _r = super::super::super::super::super::engine::profile::Range::new(true, tag);
            engine.encode_chunk_device(&mut candidate, &mel)?
        };
        ensure!(engine.stream.clone_dtoh(&encoded)? == expected.encoder);
    }
    println!("PASS NEMOTRON_POSITIONS exact_chunks=16 cold_K=60 warm_K=60");
    Ok(())
}

#[test]
#[ignore = "GPU and published Multitalker archive"]
fn multitalker_position_projections_match_each_layer_at_two_spans() -> Result<()> {
    let engine = ParakeetEncoder::load_multitalker(
        Path::new(&std::env::var("FF_MULTITALKER_NEMO")?),
        &Device::new(0)?,
    )?;
    let _stream = engine.multitalker_stream(4)?;
    for (i, k) in [86u32, 98, 86, 98].into_iter().enumerate() {
        let raw = relative_positions(k as usize, 1024)?;
        let tables = {
            let tag = if i < 2 {
                c"speech.positions.cold"
            } else {
                c"speech.positions.hit"
            };
            let _r = super::super::super::super::super::engine::profile::Range::new(true, tag);
            engine.position_rows(k, || Ok(Cow::Owned(engine.stream.clone_htod(&raw)?)))?
        };
        ensure!(matches!(tables, PositionRows::Projected(_)));
        let reference = engine.stream.clone_htod(&raw)?;
        let mut first = Vec::new();
        for layer in 0..engine.blocks.len() {
            let expected = engine.project_position(&reference, layer, k)?;
            let actual = tables.for_layer(&engine, layer, k)?;
            let values = engine.stream.clone_dtoh(&*actual)?;
            ensure!(engine.stream.clone_dtoh(&expected)? == values);
            if layer == 0 {
                first = values;
            } else {
                ensure!(values != first, "wrong-layer control lacks signal");
            }
        }
    }
    println!("PASS MULTITALKER_POSITIONS spans=86,98 layers=24 cold_warm_exact=true");
    Ok(())
}

#[test]
fn relative_positions_are_signed_and_interleaved() -> Result<()> {
    let table = relative_positions(3, 4)?;
    assert_eq!(table.len(), 5 * 4);
    for (row, expected) in [2.0f32, 1.0, 0.0, -1.0, -2.0].into_iter().enumerate() {
        let first = row * 4;
        assert!((table[first] - expected.sin()).abs() < 1e-6);
        assert!((table[first + 1] - expected.cos()).abs() < 1e-6);
        let frequency = 10000f32.powf(-0.5);
        assert!((table[first + 2] - (expected * frequency).sin()).abs() < 1e-6);
        assert!((table[first + 3] - (expected * frequency).cos()).abs() < 1e-6);
    }
    assert!(relative_positions(0, 4).is_err());
    Ok(())
}

#[test]
fn streaming_window_index_matches_absolute_chunks() -> Result<()> {
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for step in 1..=15u32 {
        let length = 4 * step;
        ensure!(
            table_index(length)? == (step - 1) as usize,
            "table index {length}"
        );
        let table = relative_positions(length as usize, 1024)?;
        rows += 2 * length as usize - 1;
        bytes += table.len() * 4;
    }
    ensure!(
        rows == 945 && bytes == 3_870_720,
        "resident table bytes {bytes} rows {rows}"
    );
    ensure!(
        table_index(0).is_err() && table_index(6).is_err() && table_index(64).is_err(),
        "out-of-set key rows accepted"
    );
    let first = stream_window(0, 4, StreamOmit::None)?;
    ensure!(
        first.key_rows == 4 && first.query_offset == 0 && first.kv_offset == 0 && first.cached == 0,
        "first window"
    );
    let chunk14 = stream_window(56, 4, StreamOmit::None)?;
    ensure!(
        chunk14.key_rows == 60
            && chunk14.query_offset == 56
            && chunk14.kv_offset == 0
            && chunk14.cached == 56,
        "chunk 14 window"
    );
    let chunk15 = stream_window(60, 4, StreamOmit::None)?;
    ensure!(
        chunk15.key_rows == 60
            && chunk15.query_offset == 60
            && chunk15.kv_offset == 4
            && chunk15.cached == 56,
        "chunk 15 window"
    );
    let later = stream_window(5000, 4, StreamOmit::None)?;
    ensure!(
        later.key_rows == 60 && later.cached == 56 && later.kv_offset == 5000 - 56,
        "cumulative 5000 changed the resident length"
    );
    ensure!(
        stream_window(0, 3, StreamOmit::None).is_err(),
        "query rows other than 4 accepted"
    );
    ensure!(
        kept(8, 8, 0, 0, 8) == [4usize, 4, 4, 4, 8, 8, 8, 8],
        "full 8-frame grid"
    );
    ensure!(
        kept(8, 8, 0, 0, 5) == [4usize, 4, 4, 4, 5, 5, 5, 5],
        "padded 8-frame grid"
    );
    ensure!(
        kept(8, 8, 0, 0, 0) == [0usize, 0, 0, 0, 0, 0, 0, 0],
        "masked 8-frame grid"
    );
    let offset = kept(4, 60, 60, 4, 60);
    ensure!(
        offset == [60usize, 60, 60, 60] && offset.iter().sum::<usize>() == 240,
        "offset grid"
    );
    let dropped = kept(4, 60, 0, 0, 60);
    ensure!(
        dropped == [4usize, 4, 4, 4] && dropped.iter().sum::<usize>() == 16,
        "dropped offsets"
    );
    for (query_offset, kv_offset) in [(56u32, 0u32), (60, 4)] {
        for query in 0..4u32 {
            for key in 0..60u32 {
                let index = 4 - 1 - query + key;
                let distance = 59 - i32::try_from(index)?;
                let q_abs = i32::try_from(query_offset + query)?;
                let k_abs = i32::try_from(kv_offset + key)?;
                ensure!(
                    distance == q_abs - k_abs,
                    "relative distance q={query} k={key}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn omitted_keys_select_the_query_table() -> Result<()> {
    let omitted = stream_window(60, 4, StreamOmit::Keys)?;
    let (attend_rows, attend_offset) = attend_span(&omitted, 4);
    let self_row = 3usize * 2;
    let query_table = relative_positions(attend_rows as usize, 2)?;
    let wide_table = relative_positions(omitted.key_rows as usize, 2)?;
    ensure!(
        omitted.key_rows == 60
            && attend_rows == 4
            && i64::from(attend_offset) == omitted.query_offset
            && table_index(attend_rows)? == 0
            && (query_table[self_row] - 0.0).abs() < 1e-6
            && (query_table[self_row + 1] - 1.0).abs() < 1e-6
            && (wide_table[self_row] - 56f32.sin()).abs() < 1e-6
            && (wide_table[self_row + 1] - 56f32.cos()).abs() < 1e-6,
        "omitted keys select the 4-row table"
    );
    Ok(())
}

fn kept(rows: u32, keys: u32, query_offset: u32, kv_offset: u32, valid: u32) -> Vec<usize> {
    (0..rows)
        .map(|query| {
            (0..keys)
                .filter(|&key| {
                    key < valid
                        && absolute_key_kept(query_offset + query, kv_offset + key, 4, 14, 0)
                })
                .count()
        })
        .collect()
}
#[test]
fn tdt_duration_and_capacity_rules() -> Result<()> {
    assert_eq!(duration_step(true, 0), 1);
    assert_eq!(duration_step(false, 0), 0);
    assert_eq!(duration_step(true, 3), 3);
    assert_eq!(duration_step(false, 4), 4);
    assert_eq!(decode_capacity(10, 37)?, 370);
    decode_admit(369, 370)?;
    assert!(decode_admit(370, 370).is_err());
    assert!(decode_capacity(usize::MAX, 2).is_err());
    assert!(decode_capacity(10, 0).is_err());
    println!(
        "PASS TDT_CAPACITY blank_zero=1 nonblank_zero=0 capacity=370 exact_fit=true overflow_rejected=true per_frame_counter=false"
    );
    Ok(())
}
