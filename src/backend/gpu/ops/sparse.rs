//! Published sparse [Co,kx,ky,kz,Ci] weights with bounded gather workspace.
use super::blas::Blas;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::backend::gpu::DeviceRepr;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::no_overlap;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::grid;
use crate::numerics::sparse::SparseCorners;
use crate::numerics::sparse::SparseMesh;
use crate::numerics::sparse::SparseSites;
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{rc::Rc, sync::Arc};

pub struct TriangleVoxels {
    pub sites: SparseSites,
    pub face_counts: Vec<u64>,
    pub voxel_offsets: Vec<u64>,
    pub voxel_faces: Vec<u32>,
}

fn largest_face(offsets: &[u64]) -> Result<usize> {
    ensure!(
        offsets.len() >= 2 && offsets[0] == 0,
        "triangle scan needs a zero origin and a total"
    );
    let mut largest = 0;
    for pair in offsets.windows(2) {
        let count = pair[1]
            .checked_sub(pair[0])
            .context("decreasing triangle scan offsets")?;
        largest = largest.max(count);
    }
    Ok(usize::try_from(largest)?)
}

fn face_counts_from_offsets(mut offsets: Vec<u64>) -> Vec<u64> {
    let faces = offsets.len() - 1;
    for face in 0..faces {
        offsets[face] = offsets[face + 1] - offsets[face];
    }
    offsets.truncate(faces);
    offsets
}

struct VoxelKernels {
    count: CudaFunction,
    emit: CudaFunction,
    scan: SparseScan,
}

impl VoxelKernels {
    fn bind(d: &Device) -> Result<Self> {
        let module = cubin::module(&d.ctx, "vision_ops")?;
        Ok(Self {
            count: cubin::bind(&module, "vision_ops", "triangle_box_count")?,
            emit: cubin::bind(&module, "vision_ops", "triangle_box_emit")?,
            scan: SparseScan::new(module),
        })
    }
}

struct VoxelMesh<'a> {
    kernels: Option<VoxelKernels>,
    vertices: &'a [f32],
    faces: CudaSlice<i32>,
    center: [f32; 3],
    extent: f32,
    face_count: u32,
    work_bytes: usize,
}

impl<'a> VoxelMesh<'a> {
    fn upload(d: &Device, mesh: &'a SparseMesh, budget: [usize; 3]) -> Result<Self> {
        ensure!(
            !mesh.vertices.is_empty()
                && mesh.vertices.len().is_multiple_of(3)
                && !mesh.faces.is_empty()
                && mesh.faces.len().is_multiple_of(3)
                && mesh.vertices.iter().all(|v| v.is_finite())
                && mesh
                    .faces
                    .iter()
                    .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
            "invalid triangle voxelization geometry"
        );
        let faces = mesh.faces.len() / 3;
        let face_count = u32::try_from(faces)?;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in mesh.vertices.as_chunks::<3>().0 {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let lo = lo.map(|v| v - 1e-6);
        let hi = hi.map(|v| v + 1e-6);
        let center: [f32; 3] = std::array::from_fn(|a| (lo[a] + hi[a]) / 2.0);
        let extent = (0..3).map(|a| hi[a] - lo[a]).fold(0f32, f32::max);

        let work_bytes = mesh
            .vertices
            .len()
            .checked_mul(4)
            .and_then(|v| v.checked_add(faces.checked_mul(16)?))
            .and_then(|v| v.checked_add(8))
            .context("triangle workspace overflow")?;
        d.workspace_budget(
            budget[0],
            budget[1],
            budget[2],
            size_of_val(mesh.faces.as_slice()),
        )?;
        Ok(Self {
            kernels: (!d.info.arch.fp16_stored_half())
                .then(|| VoxelKernels::bind(d))
                .transpose()?,
            vertices: &mesh.vertices,
            faces: d.stream.clone_htod(&mesh.faces)?,
            center,
            extent,
            face_count,
            work_bytes,
        })
    }
}

pub fn triangle_voxels(
    d: &Device,
    mesh: &SparseMesh,
    resolution: u32,
    pad: u32,
    capacity: usize,
    budget: [usize; 3],
) -> Result<TriangleVoxels> {
    triangle_voxels_tiled(d, mesh, resolution, pad, capacity, budget, None)
}

/// `triangle_voxels` with the emission tile fixed to `tile` rows in place of the one the budget allows.
pub fn triangle_voxels_tiled(
    d: &Device,
    mesh: &SparseMesh,
    resolution: u32,
    pad: u32,
    capacity: usize,
    budget: [usize; 3],
    tile: Option<usize>,
) -> Result<TriangleVoxels> {
    ensure!(
        resolution > 0 && resolution <= 2048 && pad < resolution.div_ceil(2),
        "invalid triangle voxel grid"
    );
    let mut mesh = VoxelMesh::upload(d, mesh, budget)?;
    voxelize(d, &mut mesh, resolution, pad, capacity, budget, tile)
}

fn voxelize(
    d: &Device,
    mesh: &mut VoxelMesh<'_>,
    resolution: u32,
    pad: u32,
    capacity: usize,
    budget: [usize; 3],
    forced_tile: Option<usize>,
) -> Result<TriangleVoxels> {
    let face_count = mesh.face_count;
    let faces = face_count as usize;
    let center = mesh.center;
    let extent = mesh.extent;
    let scale = extent.recip() * (resolution as f32 - (2 * pad) as f32 - 2e-6);
    ensure!(
        scale.is_finite() && scale > 0.0,
        "invalid voxel transform scale"
    );
    let normalized = mesh
        .vertices
        .iter()
        .enumerate()
        .map(|(i, &v)| (v - center[i % 3]) * scale + resolution as f32 / 2.0)
        .collect::<Vec<_>>();
    let fixed = mesh
        .work_bytes
        .checked_add(mesh.faces.len() * 4)
        .context("triangle workspace overflow")?;
    d.workspace_budget(budget[0], budget[1], budget[2], mesh.work_bytes)?;
    let vertices = d.stream.clone_htod(&normalized)?;
    drop(normalized);
    let counts = d.stream.alloc_zeros::<u64>(faces)?;
    let kernels = match &mut mesh.kernels {
        Some(kernels) => kernels,
        None => &mut VoxelKernels::bind(d)?,
    };
    unsafe {
        d.stream
            .launch_builder(&kernels.count)
            .arg(&vertices)
            .arg(&mesh.faces)
            .arg(&face_count)
            .arg(&resolution)
            .arg(&counts)
            .launch(flat(faces))?;
    }
    let offsets = kernels.scan.run(d, &counts)?;
    let host_offsets = d.stream.clone_dtoh(&offsets)?;
    let max_face = largest_face(&host_offsets)?;
    let total = usize::try_from(*host_offsets.last().context("triangle scan missing total")?)?;
    ensure!(
        total > 0 && total <= capacity,
        "triangle emission needs {total} rows, capacity {capacity}"
    );
    let unique_bound = total.min((resolution as usize).pow(3));
    let host_bytes = total
        .checked_mul(32)
        .and_then(|v| v.checked_add(unique_bound.checked_mul(68)?))
        .and_then(|v| v.checked_add(host_offsets.len().checked_mul(size_of::<u64>())?))
        .context("triangle host workspace overflow")?;
    let host_available = crate::backend::setup::host_memory(std::path::Path::new("/"))?;
    ensure!(
        host_bytes as u64 <= host_available.saturating_sub(host_available / 16),
        "triangle emission host workspace {host_bytes} exceeds available {host_available}"
    );
    let tile = match forced_tile {
        Some(tile) => tile,
        None => (d.workspace_budget(budget[0], budget[1], budget[2], 0)? / 12).min(total),
    };
    ensure!(
        tile >= max_face && tile > 0,
        "triangle emission cannot fit its largest face ({max_face} rows)"
    );
    let keys = d.stream.alloc_zeros::<u64>(tile)?;
    let owners = d.stream.alloc_zeros::<u32>(tile)?;
    let mut records = Vec::with_capacity(total);
    let mut first = 0;
    while first < faces {
        let base = host_offsets[first];
        let mut end = first + 1;
        while end < faces && host_offsets[end + 1] - base <= tile as u64 {
            end += 1;
        }
        let n = usize::try_from(host_offsets[end] - base)?;
        unsafe {
            d.stream
                .launch_builder(&kernels.emit)
                .arg(&vertices)
                .arg(&mesh.faces)
                .arg(&u32::try_from(first)?)
                .arg(&u32::try_from(end - first)?)
                .arg(&resolution)
                .arg(&counts)
                .arg(&offsets)
                .arg(&base)
                .arg(&(tile as u64))
                .arg(&keys)
                .arg(&owners)
                .launch(flat(end - first))?;
        }
        if n > 0 {
            let keys = d.stream.clone_dtoh(&keys.slice(..n))?;
            let owners = d.stream.clone_dtoh(&owners.slice(..n))?;
            records.extend(keys.into_iter().zip(owners));
        }
        first = end;
    }
    records.sort_unstable();
    let mut coordinates = Vec::new();
    let mut voxel_offsets = vec![0];
    let mut voxel_faces = Vec::with_capacity(total);
    let mut previous = None;
    for (key, face) in records {
        if previous != Some(key) {
            if previous.is_some() {
                voxel_offsets.push(voxel_faces.len() as u64);
            }
            coordinates.push([
                0,
                (key >> 42) as i32,
                ((key >> 21) & ((1 << 21) - 1)) as i32,
                (key & ((1 << 21) - 1)) as i32,
            ]);
            previous = Some(key);
        }
        voxel_faces.push(face);
    }
    voxel_offsets.push(voxel_faces.len() as u64);
    println!(
        "TRIANGLE_VOXEL_PLACEMENT vertices={} faces={faces} resolution={resolution} pad={pad} scale={scale} emissions={total} unique={} fixed_bytes={fixed} tile_rows={tile} tile_bytes={} host_records_bytes={host_bytes} kernels=triangle_box_count,exclusive_scan_u64,triangle_box_emit timing=false",
        mesh.vertices.len() / 3,
        coordinates.len(),
        tile * 12
    );
    Ok(TriangleVoxels {
        sites: SparseSites::new(coordinates)?,
        face_counts: face_counts_from_offsets(host_offsets),
        voxel_offsets,
        voxel_faces,
    })
}

#[cfg(test)]
mod tests;

pub fn adaptive_mesh_support(
    d: &Device,
    mesh: &SparseMesh,
    nominal: u32,
    limit: usize,
    capacity: usize,
    budget: [usize; 3],
) -> Result<(u32, TriangleVoxels)> {
    ensure!(
        (7..=2048).contains(&nominal) && limit > 0,
        "invalid adaptive surface grid/budget"
    );
    let mut mesh = VoxelMesh::upload(d, mesh, budget)?;
    let mut scale = 1.0f64;
    let mut attempt = 0;
    loop {
        let resolution = (nominal as f64 * scale) as u32;
        ensure!(
            resolution >= 7,
            "adaptive surface grid exhausted {attempt} attempts from {nominal} for {limit} sites"
        );
        attempt += 1;
        let voxels = voxelize(d, &mut mesh, resolution, 3, capacity, budget, None)?;
        let rows = voxels.sites.coordinates().len();
        println!(
            "ADAPTIVE_SURFACE_GRID attempt={attempt} nominal={nominal} resolution={resolution} rows={rows} limit={limit}"
        );
        if rows <= limit {
            return Ok((resolution, voxels));
        }
        scale *= 0.95;
    }
}

pub(crate) struct CornerFields {
    pub layout: SparseCorners,
    pub cube_to_corner: CudaSlice<u32>,
    pub means: CudaSlice<f32>,
    pub positions: CudaSlice<f32>,
    pub scalar: CudaSlice<f32>,
}

pub(crate) fn corner_fields(
    d: &Device,
    cubes: &SparseSites,
    fields: &CudaSlice<f32>,
    frame: [[f32; 4]; 4],
    budget: [usize; 3],
) -> Result<CornerFields> {
    let rows = cubes.coordinates().len();
    ensure!(
        fields.len() == rows.checked_mul(40).context("cube field extent overflow")?
            && frame.iter().flatten().all(|v| v.is_finite()),
        "invalid cube corner fields or matrix"
    );
    let layout = cubes.cube_corners()?;
    let corners = layout.sites.coordinates().len();
    let live = rows
        .checked_mul(64)
        .and_then(|v| v.checked_add(corners.checked_mul(60)?))
        .and_then(|v| v.checked_add(72))
        .context("cube corner workspace overflow")?;
    d.workspace_budget(budget[0], budget[1], budget[2], live)?;
    let n = u32::try_from(rows)?;
    let u = u32::try_from(corners)?;
    let cube_to_corner = d.stream.clone_htod(&layout.cube_to_corner)?;
    let offsets = d.stream.clone_htod(&layout.contributor_offsets)?;
    let contributors = d.stream.clone_htod(&layout.contributors)?;
    let coordinates = d
        .stream
        .clone_htod(layout.sites.coordinates().as_flattened())?;
    let matrix = d.stream.clone_htod(frame.as_flattened())?;
    let means = d.stream.alloc_zeros::<f32>(corners * 5)?;
    let positions = d.stream.alloc_zeros::<f32>(corners * 3)?;
    let scalar = d.stream.alloc_zeros::<f32>(corners)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("sparse_corner_mean_f32")?)
            .arg(fields)
            .arg(&offsets)
            .arg(&contributors)
            .arg(&n)
            .arg(&u)
            .arg(&means)
            .launch(flat(corners))?;
        d.stream
            .launch_builder(&module.load_function("sparse_corner_world_f32")?)
            .arg(&coordinates)
            .arg(&means)
            .arg(&matrix)
            .arg(&u)
            .arg(&positions)
            .arg(&scalar)
            .launch(flat(corners))?;
    }
    eprintln!(
        "SPARSE_CORNER_PLAN cubes={rows} corners={corners} workspace_bytes={live} contributor_degree_max=8"
    );
    Ok(CornerFields {
        layout,
        cube_to_corner,
        means,
        positions,
        scalar,
    })
}

pub struct BatchGroupNorm {
    device: Device,
    offsets: CudaSlice<u32>,
    partial: CudaSlice<f32>,
    moments: CudaSlice<f32>,
    reduce: [CudaFunction; 2],
    finish: CudaFunction,
    apply: [CudaFunction; 3],
    rows: u32,
    channels: u32,
    groups: u32,
    batches: u32,
    reduce_blocks: u32,
    group_tile: u32,
    apply_blocks: u32,
    tiles: u32,
    eps: f32,
    fp16_fault: crate::backend::gpu::ops::common::Fp16Fault,
}

impl BatchGroupNorm {
    pub fn new(
        device: &Device,
        offsets: &[u32],
        channels: usize,
        groups: usize,
        eps: f32,
        workspace_budget: usize,
    ) -> Result<Self> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        ensure!(
            offsets.len() >= 2 && offsets[0] == 0 && offsets.windows(2).all(|v| v[0] < v[1]),
            "invalid group norm batch offsets"
        );
        ensure!(
            groups > 0
                && channels > 0
                && channels.is_multiple_of(groups)
                && channels <= u32::MAX as usize
                && eps.is_finite()
                && eps > 0.0,
            "invalid batch group norm geometry"
        );
        let batches = offsets.len() - 1;
        let rows = *offsets.last().context("empty batch offsets")?;
        let maximum = offsets
            .windows(2)
            .map(|v| (v[1] - v[0]) as usize)
            .max()
            .context("empty batch offsets")?;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        let reduce = [
            module.load_function("batch_group_moments_scatter_f32")?,
            module.load_function("batch_group_moments_scatter_f16")?,
        ];
        let apply = [
            module.load_function("batch_group_norm_f32")?,
            module.load_function("batch_group_norm_f16")?,
            module.load_function("batch_group_norm_f16_to_f32")?,
        ];
        let resident = reduce
            .iter()
            .map(|function| {
                function
                    .occupancy_max_active_blocks_per_multiprocessor(256, 0, None)
                    .map(|v| v as usize)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .min()
            .context("group norm occupancy missing")?;
        let sms = device
            .ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
        let [max_grid, max_grid_y, _] = crate::backend::gpu::max_grid_dim(&device.ctx)?;
        let bg = batches
            .checked_mul(groups)
            .context("group norm group count overflow")?;
        ensure!(
            resident > 0 && sms > 0 && batches <= max_grid_y as usize && bg <= max_grid as usize,
            "group norm grid or occupancy exceeds device limits"
        );
        let group_tile = groups.min(8);
        // Enough blocks to cover the elements once, capped at two resident
        // waves; the strided loop keeps every ordering a fixed function of
        // the block index.
        let reduce_blocks = maximum
            .checked_mul(group_tile)
            .context("group norm reduction extent overflow")?
            .div_ceil(256)
            .min(sms * resident * 2)
            .max(1);
        let max_grid = max_grid as usize;
        ensure!(
            reduce_blocks <= max_grid,
            "group norm reduction grid exceeds device limit"
        );
        let apply_blocks = maximum
            .checked_mul(channels)
            .context("group norm apply extent overflow")?
            .div_ceil(256)
            .min(sms * resident)
            .min(max_grid)
            .max(1);
        let tiles = groups.div_ceil(group_tile);
        let partial_elements = bg
            .checked_mul(tiles)
            .and_then(|n| n.checked_mul(reduce_blocks))
            .and_then(|n| n.checked_mul(2))
            .context("group norm partial extent overflow")?;
        let moment_elements = bg.checked_mul(2).context("group norm moments overflow")?;
        let bytes = partial_elements
            .checked_add(moment_elements)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .and_then(|n| n.checked_add(size_of_val(offsets)))
            .context("group norm workspace overflow")?;
        let (free, _) = device.ctx.mem_get_info()?;
        ensure!(
            bytes <= workspace_budget.min(free),
            "batch group norm workspace needs {bytes} bytes"
        );
        eprintln!(
            "BATCH_GROUP_NORM_PLAN batches={batches} rows={rows} channels={channels} groups={groups} reduce_blocks={reduce_blocks} group_tile={group_tile} apply_blocks={apply_blocks} workspace_bytes={bytes}"
        );
        Ok(Self {
            device: device.clone(),
            offsets: device.stream.clone_htod(offsets)?,
            partial: device.stream.alloc_zeros(partial_elements)?,
            moments: device.stream.alloc_zeros(moment_elements)?,
            reduce,
            finish: module.load_function("batch_group_moments_finish_f32")?,
            apply,
            rows,
            channels: u32::try_from(channels)?,
            groups: u32::try_from(groups)?,
            batches: u32::try_from(batches)?,
            reduce_blocks: u32::try_from(reduce_blocks)?,
            group_tile: u32::try_from(group_tile)?,
            tiles: u32::try_from(tiles)?,
            apply_blocks: u32::try_from(apply_blocks)?,
            eps,
            fp16_fault: crate::backend::gpu::ops::common::fp16_fault(
                &device.ctx,
                &module,
                "batch group norm",
            )?,
        })
    }
    pub fn run<I: DeviceRepr + Copy + 'static, O: DeviceRepr + Copy + 'static>(
        &self,
        input: Tensor<I, 2>,
        affine: [Tensor<f32, 1>; 2],
        output: &mut TensorMut<O, 2>,
    ) -> Result<()> {
        use std::any::TypeId;
        let half = TypeId::of::<I>() == TypeId::of::<f16>();
        let output_half = TypeId::of::<O>() == TypeId::of::<f16>();
        ensure!(
            (half || TypeId::of::<I>() == TypeId::of::<f32>())
                && (TypeId::of::<O>() == TypeId::of::<f32>() || (half && output_half)),
            "batch group norm requires F16 or F32 features"
        );
        input.validate()?;
        output.0.validate()?;
        ensure!(
            input.shape == [self.rows, self.channels]
                && input.stride == [self.channels as u64, 1]
                && output.0.shape == input.shape
                && output.0.stride == input.stride,
            "batch group norm feature extent mismatch"
        );
        if input.ptr != output.0.ptr || half != output_half {
            no_overlap(&input, &output.0, "group norm input", "group norm output")?;
        }
        for tensor in &affine {
            tensor.validate()?;
            ensure!(
                tensor.shape == [self.channels] && tensor.stride == [1],
                "batch group norm affine extent mismatch"
            );
            no_overlap(tensor, &output.0, "group norm affine", "group norm output")?;
        }
        let stream = &self.device.stream;
        unsafe {
            for (tile, group_first) in (0..self.groups)
                .step_by(self.group_tile as usize)
                .enumerate()
            {
                let group_count = self.group_tile.min(self.groups - group_first);
                stream
                    .launch_builder(&self.reduce[usize::from(half)])
                    .arg(&input.ptr)
                    .arg(&self.offsets)
                    .arg(&self.partial)
                    .arg(&self.batches)
                    .arg(&self.channels)
                    .arg(&self.groups)
                    .arg(&group_first)
                    .arg(&group_count)
                    .arg(&self.tiles)
                    .arg(&(tile as u32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (self.reduce_blocks, self.batches, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            stream
                .launch_builder(&self.finish)
                .arg(&self.partial)
                .arg(&self.offsets)
                .arg(&self.moments)
                .arg(&self.batches)
                .arg(&self.channels)
                .arg(&self.groups)
                .arg(&self.eps)
                .arg(&self.tiles)
                .arg(&self.reduce_blocks)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (self.batches * self.groups, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            let launch = || -> Result<()> {
                stream
                    .launch_builder(
                        &self.apply[if half && !output_half {
                            2
                        } else {
                            usize::from(half)
                        }],
                    )
                    .arg(&input.ptr)
                    .arg(&self.offsets)
                    .arg(&self.moments)
                    .arg(&affine[0].ptr)
                    .arg(&affine[1].ptr)
                    .arg(&output.0.ptr)
                    .arg(&self.batches)
                    .arg(&self.channels)
                    .arg(&self.groups)
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (self.apply_blocks, self.batches, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                Ok(())
            };
            if output_half {
                crate::backend::gpu::ops::common::run_fp16_fault(&self.fp16_fault, stream, launch)?;
            } else {
                launch()?;
            }
        }
        Ok(())
    }
}

struct SparseScan {
    module: Arc<CudaModule>,
    blocks: Option<CudaFunction>,
    offsets: Option<CudaFunction>,
}

impl SparseScan {
    fn new(module: Arc<CudaModule>) -> Self {
        Self {
            module,
            blocks: None,
            offsets: None,
        }
    }

    fn run(&mut self, d: &Device, counts: &CudaSlice<u64>) -> Result<CudaSlice<u64>> {
        if d.info.arch.fp16_stored_half() {
            Self::new(cubin::module(&d.ctx, "vision_ops")?).run_level(d, counts)
        } else {
            self.run_level(d, counts)
        }
    }

    fn run_level(&mut self, d: &Device, counts: &CudaSlice<u64>) -> Result<CudaSlice<u64>> {
        let count = u32::try_from(counts.len())?;
        ensure!(count > 0, "empty sparse prefix scan");
        let blocks = counts.len().div_ceil(1024);
        let output = d.stream.alloc_zeros::<u64>(counts.len() + 1)?;
        let totals = d.stream.alloc_zeros::<u64>(blocks)?;
        let scan = match &self.blocks {
            Some(scan) => scan,
            None => self.blocks.insert(cubin::bind(
                &self.module,
                "vision_ops",
                "exclusive_scan_u64",
            )?),
        };
        unsafe {
            d.stream
                .launch_builder(scan)
                .arg(counts)
                .arg(&output)
                .arg(&totals)
                .arg(&count)
                .launch(grid(blocks, 256))?;
        }
        if blocks > 1 {
            let offsets = self.run(d, &totals)?;
            let add = match &self.offsets {
                Some(add) => add,
                None => self.offsets.insert(cubin::bind(
                    &self.module,
                    "vision_ops",
                    "add_scan_offsets_u64",
                )?),
            };
            unsafe {
                d.stream
                    .launch_builder(add)
                    .arg(&output)
                    .arg(&offsets)
                    .arg(&count)
                    .launch(flat(counts.len() + 1))?;
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
pub(crate) fn exclusive_scan(d: &Device, counts: &CudaSlice<u64>) -> Result<CudaSlice<u64>> {
    SparseScan::new(cubin::module(&d.ctx, "vision_ops")?).run_level(d, counts)
}

fn upload_sites(d: &Device, sites: &SparseSites) -> Result<[CudaSlice<i32>; 2]> {
    Ok([upload_coordinates(d, sites)?, upload_sorted(d, sites)?])
}

fn upload_coordinates(d: &Device, sites: &SparseSites) -> Result<CudaSlice<i32>> {
    Ok(d.stream.clone_htod(sites.coordinates().as_flattened())?)
}

fn upload_sorted(d: &Device, sites: &SparseSites) -> Result<CudaSlice<i32>> {
    let sorted: Vec<_> = sites
        .sorted_rows()
        .iter()
        .flat_map(|&(p, row)| [p[0], p[1], p[2], p[3], row])
        .collect();
    Ok(d.stream.clone_htod(&sorted)?)
}

/// A map row holds 27 I32.
fn map_bytes(rows: usize) -> Result<usize> {
    rows.checked_mul(27 * size_of::<i32>())
        .context("sparse map size overflow")
}

/// The uploaded site table of the map build: 5 I32 a row, and the coordinates 4.
fn map_table_bytes(rows: usize) -> Result<usize> {
    rows.checked_mul(9 * size_of::<i32>())
        .context("sparse map size overflow")
}

/// The part of the workspace budget the columns get once the map of `rows` sites is built.
fn columns_budget(rows: usize, workspace_budget: usize) -> Result<usize> {
    workspace_budget
        .checked_sub(map_bytes(rows)?)
        .context("sparse map exceeds workspace budget")
}

/// The gathered columns of one tile of a sparse convolution hold at most 2 GiB. The row count of a
/// tile follows the rows and the channels of the sites alone, so the GEMM behind the convolution
/// keeps its shapes whatever memory the device has free. 2 GiB is the largest power of two that holds
/// in the least room the request at 1024 leaves for the columns under the device budget of a 16 GB
/// device (13,526,343,680 B): 4,180,488,832 B, at the stage of 128 channels of the mesh decoder,
/// where a tile is 283,968 rows of 1,962,786,816 B.
const TILE_BYTES: u128 = 2 << 30;

/// The rows of one gather tile of `rows` rows of `row_bytes`: the fewest tiles of equal rows whose
/// columns hold at most `TILE_BYTES` each.
fn rows_per_tile(rows: usize, row_bytes: usize) -> usize {
    let rows = rows as u128;
    let tiles = (rows * row_bytes as u128).div_ceil(TILE_BYTES).max(1);
    usize::try_from(rows.div_ceil(tiles)).unwrap_or(usize::MAX)
}

/// The bytes left for the gathered columns once the map of the sites is built: the smaller of their
/// budget and of the free device memory less `segment`, the bytes of one segment of a memory pool,
/// which covers their rounding up to one segment.
fn columns_room(free: usize, segment: usize, columns_budget: usize) -> usize {
    columns_budget.min(free.saturating_sub(segment))
}

/// The bytes of one segment that a memory pool of the device takes when it grows: read once a
/// process, from a pool of the device after its first allocation, of one byte.
pub(in crate::backend::gpu) fn pool_segment(d: &Device) -> Result<usize> {
    use cudarc::driver::result::{self, mem_pool};
    use cudarc::driver::sys::{self, CUmemAllocationType, CUmemLocationType, CUmemPool_attribute};
    #[repr(C)]
    struct DeviceLocation {
        type_: CUmemLocationType,
        id: std::ffi::c_int,
    }
    const _: () = assert!(size_of::<DeviceLocation>() == size_of::<sys::CUmemLocation>());
    const _: () = assert!(align_of::<DeviceLocation>() == align_of::<sys::CUmemLocation>());
    static SEGMENT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&segment) = SEGMENT.get() {
        return Ok(segment);
    }
    let mut properties: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
    properties.allocType = CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = unsafe {
        std::mem::transmute::<DeviceLocation, sys::CUmemLocation>(DeviceLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: d.ctx.cu_device(),
        })
    };
    let pool = unsafe { mem_pool::create(&properties)? };
    let segment = (|| -> Result<usize> {
        let block = unsafe { mem_pool::alloc_async(pool, 1, d.stream.cu_stream())? };
        let mut reserved = 0u64;
        let attribute = unsafe {
            mem_pool::get_attribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
        };
        unsafe { result::free_async(block, d.stream.cu_stream())? };
        d.stream.synchronize()?;
        attribute?;
        usize::try_from(reserved).context("memory pool segment size overflow")
    })();
    unsafe { mem_pool::destroy(pool)? };
    let segment = segment?;
    ensure!(segment > 0, "the memory pool reserved nothing for one byte");
    Ok(*SEGMENT.get_or_init(|| segment))
}

/// The 3x3x3 neighbour map of the sites on the device: a slot is the row of the site at the
/// neighbour coordinate in the published tap order, or -1.
fn neighbour_map(d: &Device, sites: &SparseSites) -> Result<CudaSlice<i32>> {
    let rows = sites.coordinates().len();
    ensure!(
        sites
            .coordinates()
            .iter()
            .all(|p| p[1..].iter().all(|&value| value < i32::MAX)),
        "sparse neighbour coordinate overflow"
    );
    let (free, _) = d.ctx.mem_get_info()?;
    ensure!(
        free >= map_bytes(rows)? + map_table_bytes(rows)?,
        "sparse map exceeds free memory"
    );
    let [coordinates, sorted] = upload_sites(d, sites)?;
    let map = d.stream.alloc_zeros::<i32>(rows * 27)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("sparse_neighbour_map")?)
            .arg(&coordinates)
            .arg(&sorted)
            .arg(&map)
            .arg(&(rows as u32))
            .arg(&(rows as u32))
            .launch(flat(rows * 27))?;
    }
    Ok(map)
}

pub(crate) fn cube_mesh(
    d: &Device,
    sites: SparseSites,
    cubes: CudaSlice<u32>,
    positions: CudaSlice<f32>,
    scalar: CudaSlice<f32>,
    budget: [usize; 3],
) -> Result<SparseMesh> {
    let rows = sites.coordinates().len();
    ensure!(
        cubes.len()
            == rows
                .checked_mul(8)
                .context("cube incidence extent overflow")?
            && positions.len()
                == scalar
                    .len()
                    .checked_mul(3)
                    .context("corner position extent overflow")?
            && !scalar.is_empty(),
        "invalid cube extraction inputs"
    );
    let n = u32::try_from(rows)?;
    let u = u32::try_from(scalar.len())?;
    let edges = rows.checked_mul(3).context("cube edge count overflow")?;
    u32::try_from(edges)?;
    let live = rows
        .checked_mul(216)
        .and_then(|v| v.checked_add(4096))
        .context("cube extraction workspace overflow")?;
    d.workspace_budget(budget[0], budget[1], budget[2], live)?;
    let [coordinates, sorted] = upload_sites(d, &sites)?;
    let table = crate::numerics::sparse::cube_topology()?;
    let table = d.stream.clone_htod(table.as_flattened())?;
    let masks = d.stream.alloc_zeros::<u8>(rows)?;
    let resolved = d.stream.alloc_zeros::<u8>(rows)?;
    let counts = d.stream.alloc_zeros::<u64>(rows)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("cube_sign_masks_f32")?)
            .arg(&scalar)
            .arg(&cubes)
            .arg(&n)
            .arg(&u)
            .arg(&masks)
            .launch(flat(rows))?;
        d.stream
            .launch_builder(&module.load_function("cube_resolved_components_u8")?)
            .arg(&coordinates)
            .arg(&sorted)
            .arg(&masks)
            .arg(&table)
            .arg(&n)
            .arg(&resolved)
            .arg(&counts)
            .launch(flat(rows))?;
    }
    drop(masks);
    let mut scan = SparseScan::new(module.clone());
    let offsets = scan.run(d, &counts)?;
    drop(counts);
    let vertices_count = d.stream.clone_dtoh(&offsets.slice(rows..rows + 1))?[0];
    ensure!(
        vertices_count <= rows as u64 * 4 && vertices_count <= i32::MAX as u64,
        "cube vertex count exceeds indexing capacity"
    );
    if vertices_count == 0 {
        return Ok(SparseMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        });
    }
    let vertices = d
        .stream
        .alloc_zeros::<f32>(usize::try_from(vertices_count)? * 3)?;
    let quads = d.stream.alloc_zeros::<i32>(edges * 4)?;
    let face_counts = d.stream.alloc_zeros::<u64>(edges)?;
    let diagonal = d.stream.alloc_zeros::<u8>(edges)?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("cube_dual_vertices_f32")?)
            .arg(&positions)
            .arg(&scalar)
            .arg(&cubes)
            .arg(&resolved)
            .arg(&table)
            .arg(&offsets)
            .arg(&n)
            .arg(&u)
            .arg(&vertices_count)
            .arg(&vertices)
            .launch(flat(rows))?;
        d.stream
            .launch_builder(&module.load_function("sparse_cube_component_edge_ids")?)
            .arg(&coordinates)
            .arg(&sorted)
            .arg(&cubes)
            .arg(&scalar)
            .arg(&resolved)
            .arg(&table)
            .arg(&offsets)
            .arg(&n)
            .arg(&quads)
            .arg(&face_counts)
            .arg(&diagonal)
            .launch(flat(edges))?;
    }
    drop(coordinates);
    drop(sorted);
    drop(cubes);
    drop(positions);
    drop(scalar);
    drop(resolved);
    drop(table);
    drop(offsets);
    drop(sites);
    eprintln!(
        "SPARSE_CUBE_PLAN cubes={rows} corners={u} vertices={vertices_count} edge_slots={edges} workspace_bound_bytes={live}"
    );
    compact_quads(
        d,
        &mut scan,
        vertices,
        quads,
        face_counts,
        QuadSplit::Fixed(diagonal),
        budget,
    )
}

enum QuadSplit {
    Product(CudaSlice<f32>),
    Fixed(CudaSlice<u8>),
}

pub(crate) fn dual_grid_mesh(
    d: &Device,
    sites: SparseSites,
    fields: CudaSlice<f32>,
    resolution: u32,
    budget: [usize; 3],
) -> Result<SparseMesh> {
    let rows = sites.coordinates().len();
    ensure!(
        fields.len() == rows * 7 && resolution > 0,
        "invalid dual grid fields"
    );
    let n = u32::try_from(rows)?;
    d.workspace_budget(
        budget[0],
        budget[1],
        budget[2],
        rows * (4 * size_of::<f32>() + 3),
    )?;
    let vertices = d.stream.alloc_zeros::<f32>(rows * 3)?;
    let flags = d.stream.alloc_zeros::<u8>(rows * 3)?;
    let weights = d.stream.alloc_zeros::<f32>(rows)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("dual_grid_head_f32")?)
            .arg(&fields)
            .arg(&n)
            .arg(&vertices)
            .arg(&flags)
            .arg(&weights)
            .launch(flat(rows))?;
        d.stream
            .launch_builder(&module.load_function("activation_f32")?)
            .arg(&weights)
            .arg(&weights)
            .arg(&n)
            .arg(&1u32)
            .arg(&3i32)
            .launch(flat(rows))?;
    }
    drop(fields);
    mesh_from_dual(d, sites, vertices, flags, weights, resolution, budget)
}

pub(crate) fn mesh_from_dual(
    d: &Device,
    sites: SparseSites,
    vertices: CudaSlice<f32>,
    flags: CudaSlice<u8>,
    weights: CudaSlice<f32>,
    resolution: u32,
    budget: [usize; 3],
) -> Result<SparseMesh> {
    let rows = sites.coordinates().len();
    ensure!(
        vertices.len() == rows * 3
            && flags.len() == rows * 3
            && weights.len() == rows
            && resolution > 0,
        "invalid dual grid attributes"
    );
    let edges = rows.checked_mul(3).context("edge count overflow")?;
    u32::try_from(edges)?;
    let n = u32::try_from(rows)?;
    let mut scan_bytes = 0usize;
    let mut blocks = edges;
    loop {
        blocks = blocks.div_ceil(1024);
        scan_bytes = scan_bytes
            .checked_add((2 * blocks + 1) * size_of::<u64>())
            .context("scan workspace overflow")?;
        if blocks == 1 {
            break;
        }
    }
    let row_bytes =
        (4 + 5) * size_of::<i32>() + 3 * 4 * size_of::<i32>() + 3 * 2 * size_of::<u64>();
    let live = rows
        .checked_mul(row_bytes)
        .and_then(|v| v.checked_add(scan_bytes + size_of::<u64>()))
        .context("mesh workspace overflow")?;
    d.workspace_budget(budget[0], budget[1], budget[2], live)?;
    let [coordinates, sorted] = upload_sites(d, &sites)?;
    let quads = d.stream.alloc_zeros::<i32>(edges * 4)?;
    let counts = d.stream.alloc_zeros::<u64>(edges)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("sparse_grid_world_f32")?)
            .arg(&coordinates)
            .arg(&vertices)
            .arg(&n)
            .arg(&resolution)
            .arg(&-0.5f32)
            .launch(flat(rows * 3))?;
        d.stream
            .launch_builder(&module.load_function("sparse_cube_edge_ids")?)
            .arg(&coordinates)
            .arg(&sorted)
            .arg(&flags)
            .arg(&n)
            .arg(&quads)
            .arg(&counts)
            .launch(flat(edges))?;
    }
    drop(coordinates);
    drop(sorted);
    drop(flags);
    drop(sites);
    compact_quads(
        d,
        &mut SparseScan::new(module),
        vertices,
        quads,
        counts,
        QuadSplit::Product(weights),
        budget,
    )
}

fn compact_quads(
    d: &Device,
    scan: &mut SparseScan,
    vertices: CudaSlice<f32>,
    quads: CudaSlice<i32>,
    counts: CudaSlice<u64>,
    split: QuadSplit,
    budget: [usize; 3],
) -> Result<SparseMesh> {
    let edges = counts.len();
    let edge_count = u32::try_from(edges)?;
    let n = u32::try_from(vertices.len() / 3)?;
    ensure!(
        vertices.len().is_multiple_of(3) && quads.len() == edges * 4,
        "invalid quad mesh extents"
    );
    let offsets = scan.run(d, &counts)?;
    drop(counts);
    let total = d.stream.clone_dtoh(&offsets.slice(edges..edges + 1))?[0];
    ensure!(
        total <= edges as u64 * 2 && total.is_multiple_of(2),
        "invalid mesh face count"
    );
    if total == 0 {
        return Ok(SparseMesh {
            vertices: d.stream.clone_dtoh(&vertices)?,
            faces: Vec::new(),
        });
    }
    let face_elements = usize::try_from(total)?
        .checked_mul(3)
        .context("face allocation overflow")?;
    let additional = face_elements
        .checked_mul(size_of::<i32>())
        .and_then(|v| v.checked_add(edges))
        .context("face workspace overflow")?;
    d.workspace_budget(budget[0], budget[1], budget[2], additional)?;
    let diagonal = match split {
        QuadSplit::Fixed(diagonal) => {
            ensure!(diagonal.len() == edges, "quad diagonal extent mismatch");
            diagonal
        }
        QuadSplit::Product(weights) => {
            ensure!(weights.len() == n as usize, "quad weight extent mismatch");
            let diagonal = d.stream.alloc_zeros::<u8>(edges)?;
            unsafe {
                d.stream
                    .launch_builder(&scan.module.load_function("quad_diagonal_f32")?)
                    .arg(&quads)
                    .arg(&offsets)
                    .arg(&weights)
                    .arg(&edge_count)
                    .arg(&n)
                    .arg(&diagonal)
                    .launch(flat(edges))?;
            }
            diagonal
        }
    };
    let faces = d.stream.alloc_zeros::<i32>(face_elements)?;
    unsafe {
        d.stream
            .launch_builder(&scan.module.load_function("sparse_face_compact")?)
            .arg(&quads)
            .arg(&offsets)
            .arg(&diagonal)
            .arg(&edge_count)
            .arg(&total)
            .arg(&faces)
            .launch(flat(edges))?;
    }
    Ok(SparseMesh {
        vertices: d.stream.clone_dtoh(&vertices)?,
        faces: d.stream.clone_dtoh(&faces)?,
    })
}

pub struct SparseConv<T = f16> {
    device: Device,
    neighbours: CudaSlice<i32>,
    columns: Rc<CudaSlice<T>>,
    gather: CudaFunction,
    vectorized: bool,
    bias: CudaFunction,
    half_gather: Option<CudaFunction>,
    half_store: Option<CudaFunction>,
    fp16_fault: crate::backend::gpu::ops::common::Fp16Fault,
    rows: usize,
    channels: usize,
    pub(in crate::backend::gpu) tile: usize,
}
impl SparseConv {
    pub(in crate::backend::gpu) fn tile_rows(
        rows: usize,
        channels: usize,
        elements: usize,
    ) -> Result<usize> {
        ensure!(
            channels > 0 && channels <= i32::MAX as usize / 27,
            "invalid sparse gather width"
        );
        Ok((elements / (27 * channels))
            .min(rows)
            .min(i32::MAX as usize / (27 * channels)))
    }
    pub fn new(
        device: &Device,
        sites: &SparseSites,
        channels: usize,
        workspace_budget: usize,
    ) -> Result<Self> {
        ensure!(
            channels > 0 && 27 * channels <= i32::MAX as usize,
            "invalid sparse gather width"
        );
        let rows = sites.coordinates().len();
        let row_bytes = channels
            .checked_mul(27 * size_of::<f16>())
            .context("sparse gather width overflow")?;
        let budget = columns_budget(rows, workspace_budget)?;
        let segment = pool_segment(device)?;
        let neighbours = neighbour_map(device, sites)?;
        let (free, _) = device.ctx.mem_get_info()?;
        let room = columns_room(free, segment, budget);
        let rule = rows_per_tile(rows, row_bytes);
        let tile = (room / row_bytes)
            .min(rule)
            .min(i32::MAX as usize / (27 * channels));
        ensure!(tile > 0, "sparse gather cannot fit one row");
        #[cfg(test)]
        println!(
            "SPARSE_CONV_TILE rows={rows} channels={channels} tile={tile} tiles={} bank_bytes={} room_bytes={room} rule_rows={rule}",
            rows.div_ceil(tile),
            tile * row_bytes
        );
        let columns = Rc::new(device.stream.alloc_zeros(tile * 27 * channels)?);
        Self::gather(device, sites, channels, columns, neighbours)
    }
    pub(crate) fn shared(
        device: &Device,
        sites: &SparseSites,
        channels: usize,
        columns: Rc<CudaSlice<f16>>,
    ) -> Result<Self> {
        let neighbours = neighbour_map(device, sites)?;
        Self::gather(device, sites, channels, columns, neighbours)
    }
    fn gather(
        device: &Device,
        sites: &SparseSites,
        channels: usize,
        columns: Rc<CudaSlice<f16>>,
        neighbours: CudaSlice<i32>,
    ) -> Result<Self> {
        let rows = sites.coordinates().len();
        let tile = Self::tile_rows(rows, channels, columns.len())?;
        ensure!(tile > 0, "sparse gather cannot fit one row");
        let vectorized = channels.is_multiple_of(8);
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        Ok(Self {
            device: device.clone(),
            neighbours,
            columns,
            gather: vision.load_function(if vectorized {
                "sparse_gather_bias_f16x8"
            } else {
                "sparse_gather_f16"
            })?,
            vectorized,
            bias: cubin::module(&device.ctx, "q38_common")?.load_function("q38_bias_fill_f16")?,
            half_gather: None,
            half_store: None,
            fp16_fault: crate::backend::gpu::ops::common::fp16_fault(
                &device.ctx,
                &vision,
                "sparse conv",
            )?,
            rows,
            channels,
            tile,
        })
    }
    pub fn run(
        &self,
        blas: &Blas,
        input: &CudaSlice<f16>,
        weight: Tensor<f16, 2>,
        bias: Tensor<f16, 1>,
        output: &mut CudaSlice<f16>,
    ) -> Result<()> {
        weight.validate()?;
        bias.validate()?;
        let width = 27 * self.channels;
        let out = weight.shape[0] as usize;
        let stream = &self.device.stream;
        ensure!(
            weight.shape[1] as usize == width
                && weight.stride == [width as u64, 1]
                && bias.shape == [out as u32]
                && bias.stride == [1],
            "sparse weights must retain published [Co,27Ci] layout"
        );
        ensure!(
            input.len() == self.rows * self.channels && output.len() == self.rows * out,
            "sparse feature extent mismatch"
        );
        let input_view = view(
            input,
            stream,
            0,
            [self.rows as u32, self.channels as u32],
            [self.channels as u64, 1],
        )?;
        let output_view = view(
            output,
            stream,
            0,
            [self.rows as u32, out as u32],
            [out as u64, 1],
        )?;
        no_overlap(&input_view, &output_view, "sparse input", "sparse output")?;
        no_overlap(&weight, &output_view, "sparse weight", "sparse output")?;
        no_overlap(&bias, &output_view, "sparse bias", "sparse output")?;
        let bank = view(
            &self.columns,
            stream,
            0,
            [self.tile as u32, width as u32],
            [width as u64, 1],
        )?;
        no_overlap(&bank, &input_view, "sparse bank", "sparse input")?;
        no_overlap(&bank, &output_view, "sparse bank", "sparse output")?;
        no_overlap(&bank, &weight, "sparse bank", "sparse weight")?;
        no_overlap(&bank, &bias, "sparse bank", "sparse bias")?;
        for first in (0..self.rows).step_by(self.tile) {
            let rows = self.tile.min(self.rows - first);
            let x = view(
                &self.columns,
                stream,
                0,
                [rows as u32, width as u32],
                [width as u64, 1],
            )?;
            let y = view(
                output,
                stream,
                first * out,
                [rows as u32, out as u32],
                [out as u64, 1],
            )?;
            self.prepare(input, bias, y, [first, rows])?;
            blas.linear_f16(weight, x, &mut TensorMut(y), true)?;
        }
        Ok(())
    }
    pub(in crate::backend::gpu) fn prepare(
        &self,
        input: &CudaSlice<f16>,
        bias: Tensor<f16, 1>,
        output: Tensor<f16, 2>,
        range: [usize; 2],
    ) -> Result<()> {
        let [first, rows] = range;
        let out = output.shape[1] as usize;
        let sites = self.rows as u32;
        let channels = self.channels as u32;
        let first = first as u32;
        let tile_rows = rows as u32;
        let out_channels = out as u32;
        let stream = &self.device.stream;
        unsafe {
            let mut gather = stream.launch_builder(&self.gather);
            gather
                .arg(input)
                .arg(&self.neighbours)
                .arg(self.columns.as_ref());
            if self.vectorized {
                gather.arg(&bias.ptr).arg(&output.ptr);
            }
            gather
                .arg(&sites)
                .arg(&channels)
                .arg(&first)
                .arg(&tile_rows);
            if self.vectorized {
                gather
                    .arg(&out_channels)
                    .launch(flat((rows * 27 * self.channels / 8).max(rows * out)))?;
            } else {
                gather.launch(flat(rows * 27 * self.channels))?;
                stream
                    .launch_builder(&self.bias)
                    .arg(&output.ptr)
                    .arg(&bias.ptr)
                    .arg(&((rows * out) as u64))
                    .arg(&(out as u32))
                    .launch(flat(rows * out))?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::backend::gpu) fn set_gather_reference(&mut self, reference: bool) -> Result<()> {
        self.vectorized = self.channels.is_multiple_of(8) && !reference;
        self.gather =
            cubin::module(&self.device.ctx, "vision_ops")?.load_function(if self.vectorized {
                "sparse_gather_bias_f16x8"
            } else {
                "sparse_gather_f16"
            })?;
        Ok(())
    }
}

impl<T> SparseConv<T> {
    pub(crate) fn workspace_bytes(&self) -> usize {
        self.neighbours.len() * size_of::<i32>() + self.columns.len() * size_of::<T>()
    }
    #[cfg(test)]
    pub(crate) fn replace_neighbours(&mut self, maps: &[[i32; 27]]) -> Result<()> {
        ensure!(
            maps.len() == self.rows
                && maps
                    .iter()
                    .flatten()
                    .all(|&r| r >= -1 && r < self.rows as i32),
            "invalid sparse neighbor map"
        );
        self.neighbours = self.device.stream.clone_htod(maps.as_flattened())?;
        Ok(())
    }
}

impl SparseConv<f32> {
    pub fn promoted(
        device: &Device,
        sites: &SparseSites,
        channels: [usize; 2],
        workspace_budget: usize,
    ) -> Result<Self> {
        let rows = sites.coordinates().len();
        let [input, output] = channels;
        ensure!(
            input > 0
                && output > 0
                && input <= i32::MAX as usize / 27
                && output <= i32::MAX as usize,
            "invalid promoted sparse channels"
        );
        let width = 27 * input;
        let row_bytes = width
            .checked_add(output)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("sparse workspace width overflow")?;
        let budget = columns_budget(rows, workspace_budget)?;
        let segment = pool_segment(device)?;
        let neighbours = neighbour_map(device, sites)?;
        let (free, _) = device.ctx.mem_get_info()?;
        let room = columns_room(free, segment, budget);
        let rule = rows_per_tile(rows, row_bytes);
        let tile = (room / row_bytes)
            .min(rule)
            .min(i32::MAX as usize / width)
            .min(i32::MAX as usize / output);
        ensure!(tile > 0, "promoted sparse workspace cannot fit one row");
        #[cfg(test)]
        println!(
            "SPARSE_CONV_TILE rows={rows} channels={input} output={output} tile={tile} tiles={} bank_bytes={} room_bytes={room} rule_rows={rule}",
            rows.div_ceil(tile),
            tile * row_bytes
        );
        let columns = Rc::new(device.stream.alloc_zeros::<f32>(tile * (width + output))?);
        let module = cubin::module(&device.ctx, "vision_ops")?;
        Ok(Self {
            device: device.clone(),
            neighbours,
            columns,
            gather: module.load_function("sparse_gather_f32")?,
            vectorized: false,
            bias: module.load_function("sparse_conv_store_f32")?,
            half_gather: Some(module.load_function("sparse_gather_f16_to_f32")?),
            half_store: Some(module.load_function("sparse_conv_store_f16")?),
            fp16_fault: crate::backend::gpu::ops::common::fp16_fault(
                &device.ctx,
                &module,
                "promoted sparse conv",
            )?,
            rows,
            channels: input,
            tile,
        })
    }
    pub fn run_promoted<I: DeviceRepr + Copy + 'static, O: DeviceRepr + Copy + 'static>(
        &self,
        blas: &Blas,
        input: Tensor<I, 2>,
        weight: Tensor<f32, 2>,
        bias: Tensor<f32, 1>,
        output: &mut TensorMut<O, 2>,
    ) -> Result<()> {
        use std::any::TypeId;
        weight.validate()?;
        bias.validate()?;
        let input_half = TypeId::of::<I>() == TypeId::of::<f16>();
        let output_half = TypeId::of::<O>() == TypeId::of::<f16>();
        ensure!(
            (input_half || TypeId::of::<I>() == TypeId::of::<f32>())
                && (output_half || TypeId::of::<O>() == TypeId::of::<f32>()),
            "promoted sparse features must be F16 or F32"
        );
        let width = weight.shape[1] as usize;
        let out = weight.shape[0] as usize;
        ensure!(
            width > 0
                && width.is_multiple_of(27)
                && width / 27 <= self.channels
                && out > 0
                && weight.stride == [width as u64, 1]
                && bias.shape == [out as u32]
                && bias.stride == [1],
            "promoted sparse weights must retain published [Co,27Ci] layout"
        );
        let channels = width / 27;
        input.validate()?;
        output.0.validate()?;
        ensure!(
            input.shape == [self.rows as u32, channels as u32]
                && input.stride == [channels as u64, 1]
                && output.0.shape == [self.rows as u32, out as u32]
                && output.0.stride == [out as u64, 1],
            "promoted sparse feature extent mismatch"
        );
        let result_offset = self.tile * 27 * self.channels;
        ensure!(
            self.columns.len() - result_offset >= self.tile * out,
            "promoted sparse result tile exceeds workspace"
        );
        let stream = &self.device.stream;
        no_overlap(&input, &output.0, "sparse input", "sparse output")?;
        no_overlap(&weight, &output.0, "sparse weight", "sparse output")?;
        no_overlap(&bias, &output.0, "sparse bias", "sparse output")?;
        let gather = if input_half {
            self.half_gather
                .as_ref()
                .context("promoted half gather missing")?
        } else {
            &self.gather
        };
        let store = if output_half {
            self.half_store
                .as_ref()
                .context("promoted half store missing")?
        } else {
            &self.bias
        };
        let run = || -> Result<()> {
            for first in (0..self.rows).step_by(self.tile) {
                let rows = self.tile.min(self.rows - first);
                unsafe {
                    stream
                        .launch_builder(gather)
                        .arg(&input.ptr)
                        .arg(&self.neighbours)
                        .arg(self.columns.as_ref())
                        .arg(&(self.rows as u32))
                        .arg(&(channels as u32))
                        .arg(&(first as u32))
                        .arg(&(rows as u32))
                        .launch(flat(rows * width))?;
                }
                let x = view(
                    &self.columns,
                    stream,
                    0,
                    [rows as u32, width as u32],
                    [width as u64, 1],
                )?;
                let product = view(
                    &self.columns,
                    stream,
                    result_offset,
                    [rows as u32, out as u32],
                    [out as u64, 1],
                )?;
                blas.linear_f32(weight, x, &mut TensorMut(product))?;
                unsafe {
                    stream
                        .launch_builder(store)
                        .arg(&product.ptr)
                        .arg(&bias.ptr)
                        .arg(&output.0.ptr)
                        .arg(&(first as u64))
                        .arg(&(rows as u32))
                        .arg(&(out as u32))
                        .launch(flat(rows * out))?;
                }
            }
            Ok(())
        };
        if output_half {
            crate::backend::gpu::ops::common::run_fp16_fault(&self.fp16_fault, stream, run)?;
        } else {
            run()?;
        }
        Ok(())
    }
}
