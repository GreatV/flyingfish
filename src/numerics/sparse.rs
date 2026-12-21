//! Sparse lattice indexing; batch is the leading coordinate.
use anyhow::{Context, Result, ensure};

pub struct SparseMesh {
    /// Row-major [vertices,3] world coordinates.
    pub vertices: Vec<f32>,
    /// Row-major [triangles,3] indices; winding and multiplicity are retained.
    pub faces: Vec<i32>,
}

impl SparseMesh {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.vertices.is_empty()
                && !self.faces.is_empty()
                && self.vertices.len().is_multiple_of(3)
                && self.faces.len().is_multiple_of(3)
                && self.vertices.iter().all(|v| v.is_finite())
                && self
                    .faces
                    .iter()
                    .all(|&v| v >= 0 && (v as usize) < self.vertices.len() / 3),
            "invalid mesh buffers"
        );
        Ok(())
    }

    /// Exact-two-incidence edge components; returned maps index the original faces and vertices.
    pub fn filter_components(
        &mut self,
        minimum_face_ratio: f64,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        self.validate()?;
        ensure!(
            self.vertices
                .as_chunks::<3>()
                .0
                .iter()
                .any(|p| p != &self.vertices[..3]),
            "mesh must have non-zero extent"
        );
        ensure!(
            (0.0..=1.0).contains(&minimum_face_ratio),
            "invalid component face ratio"
        );
        let count = self.faces.len() / 3;
        let mut edges = Vec::with_capacity(self.faces.len());
        for (face, triangle) in self.faces.as_chunks::<3>().0.iter().enumerate() {
            for side in 0..3 {
                let a = triangle[side] as u32;
                let b = triangle[(side + 1) % 3] as u32;
                edges.push(((u64::from(a.min(b)) << 32) | u64::from(a.max(b)), face));
            }
        }
        edges.sort_unstable();
        let mut parent: Vec<_> = (0..count).collect();
        let mut sizes = vec![1usize; count];
        let mut order = vec![usize::MAX; count];
        let mut first = 0;
        while first < edges.len() {
            let mut end = first + 1;
            while end < edges.len() && edges[end].0 == edges[first].0 {
                end += 1;
            }
            if end - first == 2 && edges[first].1 != edges[first + 1].1 {
                let a = edges[first].1;
                let b = edges[first + 1].1;
                order[a] = order[a].min(first);
                order[b] = order[b].min(first);
                let mut a = component_root(&mut parent, a);
                let mut b = component_root(&mut parent, b);
                if a != b {
                    if sizes[a] < sizes[b] {
                        std::mem::swap(&mut a, &mut b);
                    }
                    parent[b] = a;
                    sizes[a] += sizes[b];
                }
            }
            first = end;
        }
        let isolated_start = edges.len();
        drop(edges);
        let mut first_seen = vec![usize::MAX; count];
        for (face, &seen) in order.iter().enumerate() {
            let root = component_root(&mut parent, face);
            let seen = if seen == usize::MAX {
                isolated_start
                    .checked_add(face)
                    .context("component traversal order overflow")?
            } else {
                seen
            };
            first_seen[root] = first_seen[root].min(seen);
        }
        let largest = (0..count)
            .filter(|&face| parent[face] == face)
            .max_by(|&a, &b| {
                sizes[a]
                    .cmp(&sizes[b])
                    .then(first_seen[b].cmp(&first_seen[a]))
            })
            .context("mesh has no connected face component")?;
        let selected = (0..count)
            .filter(|&face| {
                let root = component_root(&mut parent, face);
                root == largest || sizes[root] as f64 / count as f64 >= minimum_face_ratio
            })
            .collect::<Vec<_>>();
        drop(parent);
        drop(sizes);
        drop(order);
        drop(first_seen);
        let mut mapping = vec![-1i32; self.vertices.len() / 3];
        for &face in &selected {
            for &vertex in &self.faces[3 * face..3 * face + 3] {
                mapping[vertex as usize] = 0;
            }
        }
        let mut used = Vec::new();
        let mut vertices = Vec::new();
        for (vertex, destination) in mapping.iter_mut().enumerate() {
            if *destination == 0 {
                *destination =
                    i32::try_from(used.len()).context("compact vertex index overflow")?;
                used.push(vertex);
                vertices.extend_from_slice(&self.vertices[3 * vertex..3 * vertex + 3]);
            }
        }
        let mut faces = Vec::with_capacity(3 * selected.len());
        for &face in &selected {
            faces.extend(
                self.faces[3 * face..3 * face + 3]
                    .iter()
                    .map(|&v| mapping[v as usize]),
            );
        }
        self.vertices = vertices;
        self.faces = faces;
        Ok((selected, used))
    }

    /// F64 arithmetic vertex mean and maximum radial norm; storage returns at the F32 boundary.
    pub fn normalize(&mut self) -> Result<()> {
        self.validate()?;
        let mut vertices = self
            .vertices
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>();
        normalize_vertices(&mut vertices)?;
        for (destination, value) in self.vertices.iter_mut().zip(vertices) {
            *destination = value as f32;
        }
        Ok(())
    }

    /// Inherited plane quadrics and manifold links; returned maps index original faces and vertices.
    pub fn simplify(&mut self, target_faces: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        self.validate()?;
        ensure!(target_faces > 0, "simplification target must be positive");
        if self.faces.len() / 3 <= target_faces {
            return Ok((
                (0..self.faces.len() / 3).collect(),
                (0..self.vertices.len() / 3).collect(),
            ));
        }
        let mut state = MeshDecimator::new(self)?;
        state.run(target_faces, |_, _, _, _| Ok(()))?;
        let (mesh, ancestry, vertices) = state.finish()?;
        *self = mesh;
        Ok((ancestry, vertices))
    }

    pub fn fill_holes(&mut self, capacity: usize) -> Result<usize> {
        self.validate()?;
        let vertices = self.vertices.len() / 3;
        let faces = self.faces.len() / 3;
        let edges = faces
            .checked_mul(3)
            .context("boundary edge extent overflow")?;
        ensure!(
            faces <= capacity && vertices <= u32::MAX as usize,
            "boundary mesh capacity exceeded"
        );
        let edge = |ordinal: usize| {
            let face = ordinal % faces;
            let side = ordinal / faces;
            [
                self.faces[3 * face + side] as u32,
                self.faces[3 * face + (side + 1) % 3] as u32,
            ]
        };
        let mut incidence = (0..edges)
            .map(|ordinal| {
                let [a, b] = edge(ordinal);
                ((u64::from(a.min(b)) << 32) | u64::from(a.max(b)), ordinal)
            })
            .collect::<Vec<_>>();
        incidence.sort_unstable();
        let mut boundary = Vec::new();
        let mut first = 0;
        while first < incidence.len() {
            let mut end = first + 1;
            while end < incidence.len() && incidence[end].0 == incidence[first].0 {
                end += 1;
            }
            if end == first + 1 {
                boundary.push(incidence[first].1);
            }
            first = end;
        }
        drop(incidence);
        boundary.sort_unstable();
        let boundary = boundary.into_iter().map(edge).collect::<Vec<_>>();
        let mut offsets = vec![0usize; vertices + 1];
        for &[a, _] in &boundary {
            offsets[a as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut slots = offsets[..vertices].to_vec();
        let mut outgoing = vec![0; boundary.len()];
        for (index, &[a, _]) in boundary.iter().enumerate() {
            outgoing[slots[a as usize]] = index;
            slots[a as usize] += 1;
        }
        drop(slots);
        let mut used = vec![false; boundary.len()];
        let mut added = Vec::new();
        for start in 0..boundary.len() {
            if used[start] {
                continue;
            }
            let origin = boundary[start][0];
            let mut index = start;
            let mut polygon = Vec::new();
            loop {
                used[index] = true;
                let [a, b] = boundary[index];
                polygon.push(a);
                if b == origin {
                    if (3..=10_000).contains(&polygon.len()) {
                        triangulate_boundary(&self.vertices, &mut polygon, &mut added)?;
                    }
                    break;
                }
                let span = offsets[b as usize]..offsets[b as usize + 1];
                let next = outgoing[span].iter().copied().find(|&i| !used[i]);
                if let Some(next) = next {
                    index = next;
                } else {
                    break;
                }
            }
        }
        let required = faces
            .checked_add(added.len() / 3)
            .context("filled face count overflow")?;
        ensure!(
            required <= capacity,
            "filled mesh needs {required} faces, capacity {capacity}"
        );
        let count = added.len() / 3;
        self.faces.extend(added);
        Ok(count)
    }
}

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(p: [f64; 4]) -> Self {
        Self([
            p[0] * p[0],
            p[0] * p[1],
            p[0] * p[2],
            p[0] * p[3],
            p[1] * p[1],
            p[1] * p[2],
            p[1] * p[3],
            p[2] * p[2],
            p[2] * p[3],
            p[3] * p[3],
        ])
    }

    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }

    fn energy(self, [x, y, z]: [f64; 3]) -> f64 {
        let q = self.0;
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }

    fn matrix(self, v: [f64; 3]) -> [f64; 3] {
        let q = self.0;
        [
            q[0] * v[0] + q[1] * v[1] + q[2] * v[2],
            q[1] * v[0] + q[4] * v[1] + q[5] * v[2],
            q[2] * v[0] + q[5] * v[1] + q[7] * v[2],
        ]
    }

    fn stationary(self) -> Option<[f64; 3]> {
        let q = self.0;
        let mut a = [
            [q[0], q[1], q[2], -q[3]],
            [q[1], q[4], q[5], -q[6]],
            [q[2], q[5], q[7], -q[8]],
        ];
        let scale = [q[0].abs(), q[4].abs(), q[7].abs()]
            .into_iter()
            .fold(0.0, f64::max);
        for column in 0..3 {
            let pivot =
                (column..3).max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))?;
            if a[pivot][column].abs() <= 1e-12 * scale {
                return None;
            }
            a.swap(column, pivot);
            let divisor = a[column][column];
            for value in &mut a[column][column..] {
                *value /= divisor;
            }
            let pivot_row = a[column];
            for (row, values) in a.iter_mut().enumerate() {
                if row != column {
                    let factor = values[column];
                    for (value, &pivot) in values[column..].iter_mut().zip(&pivot_row[column..]) {
                        *value -= factor * pivot;
                    }
                }
            }
        }
        let point = [a[0][3], a[1][3], a[2][3]];
        point.iter().all(|v| v.is_finite()).then_some(point)
    }

    fn segment(self, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        let d = vector_sub(b, a);
        let qa = self.matrix(a);
        let numerator = vector_dot(d, [qa[0] + self.0[3], qa[1] + self.0[6], qa[2] + self.0[8]]);
        let denominator = vector_dot(d, self.matrix(d));
        let t = if denominator > 0.0 {
            (-numerator / denominator).clamp(0.0, 1.0)
        } else {
            0.0
        };
        std::array::from_fn(|i| a[i] + t * d[i])
    }

    fn candidates(self, a: [f64; 3], b: [f64; 3]) -> [Option<[f64; 3]>; 5] {
        [
            self.stationary(),
            Some(self.segment(a, b)),
            Some(a),
            Some(b),
            Some(std::array::from_fn(|i| (a[i] + b[i]) * 0.5)),
        ]
    }

    fn lower_bound(self, a: [f64; 3], b: [f64; 3]) -> f64 {
        self.candidates(a, b)
            .into_iter()
            .flatten()
            .map(|p| self.energy(p).max(0.0))
            .fold(f64::INFINITY, f64::min)
    }
}

fn vector_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn vector_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vector_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn corner_next(c: u32) -> u32 {
    c / 3 * 3 + (c % 3 + 1) % 3
}

struct EdgeQueue {
    heap: Vec<u32>,
    positions: Vec<u32>,
    costs: Vec<f64>,
    peak: usize,
}

impl EdgeQueue {
    fn new(corners: usize) -> Self {
        Self {
            heap: Vec::new(),
            positions: vec![u32::MAX; corners],
            costs: vec![0.0; corners],
            peak: 0,
        }
    }

    fn less(&self, a: u32, b: u32) -> bool {
        self.costs[a as usize]
            .total_cmp(&self.costs[b as usize])
            .then(a.cmp(&b))
            .is_lt()
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.positions[self.heap[a] as usize] = a as u32;
        self.positions[self.heap[b] as usize] = b as u32;
    }

    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let parent = (i - 1) / 2;
            if !self.less(self.heap[i], self.heap[parent]) {
                break;
            }
            self.swap(i, parent);
            i = parent;
        }
    }

    fn down(&mut self, mut i: usize) {
        loop {
            let left = i * 2 + 1;
            if left >= self.heap.len() {
                break;
            }
            let right = left + 1;
            let child = if right < self.heap.len() && self.less(self.heap[right], self.heap[left]) {
                right
            } else {
                left
            };
            if !self.less(self.heap[child], self.heap[i]) {
                break;
            }
            self.swap(i, child);
            i = child;
        }
    }

    fn set(&mut self, corner: u32, cost: f64) {
        let old = self.positions[corner as usize];
        self.costs[corner as usize] = cost;
        let i = if old == u32::MAX {
            let i = self.heap.len();
            self.positions[corner as usize] = i as u32;
            self.heap.push(corner);
            self.peak = self.peak.max(self.heap.len());
            i
        } else {
            old as usize
        };
        if i > 0 && self.less(self.heap[i], self.heap[(i - 1) / 2]) {
            self.up(i);
        } else {
            self.down(i);
        }
    }

    fn remove(&mut self, corner: u32) {
        let index = self.positions[corner as usize];
        if index == u32::MAX {
            return;
        }
        let i = index as usize;
        self.heap.swap_remove(i);
        self.positions[corner as usize] = u32::MAX;
        if i < self.heap.len() {
            self.positions[self.heap[i] as usize] = i as u32;
            if i > 0 && self.less(self.heap[i], self.heap[(i - 1) / 2]) {
                self.up(i);
            } else {
                self.down(i);
            }
        }
    }

    fn pop(&mut self) -> Option<(u32, f64)> {
        let corner = *self.heap.first()?;
        let cost = self.costs[corner as usize];
        self.remove(corner);
        Some((corner, cost))
    }
}

struct MeshDecimator {
    points: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    normals: Vec<[f64; 3]>,
    quadrics: Vec<Quadric>,
    heads: Vec<u32>,
    next: Vec<u32>,
    previous: Vec<u32>,
    protected: Vec<bool>,
    queue: EdgeQueue,
    live_faces: usize,
    contractions: usize,
    star_faces: Vec<u32>,
    neighbors: [Vec<u32>; 2],
    opposite: Vec<u32>,
    remaining: Vec<[u32; 3]>,
    common: Vec<u32>,
    star_vertices: Vec<u32>,
    neighborhood: Vec<u32>,
    slots: Vec<u32>,
}

impl MeshDecimator {
    fn new(mesh: &SparseMesh) -> Result<Self> {
        ensure!(
            mesh.faces.len() < u32::MAX as usize,
            "mesh corner capacity exceeds u32"
        );
        let points: Vec<_> = mesh
            .vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        let faces: Vec<_> = mesh
            .faces
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(|v| v as u32))
            .collect();
        let mut state = Self {
            normals: vec![[0.0; 3]; faces.len()],
            quadrics: vec![Quadric::default(); points.len()],
            heads: vec![u32::MAX; points.len()],
            next: vec![u32::MAX; mesh.faces.len()],
            previous: vec![u32::MAX; mesh.faces.len()],
            protected: vec![false; points.len()],
            queue: EdgeQueue::new(mesh.faces.len()),
            live_faces: faces.len(),
            contractions: 0,
            star_faces: Vec::new(),
            neighbors: [Vec::new(), Vec::new()],
            opposite: Vec::new(),
            remaining: Vec::new(),
            common: Vec::new(),
            star_vertices: Vec::new(),
            neighborhood: Vec::new(),
            slots: Vec::new(),
            points,
            faces,
        };
        let edges = state.initialize()?;
        let mut first = 0;
        while first < edges.len() {
            let mut end = first + 1;
            while end < edges.len() && edges[end].0 == edges[first].0 {
                end += 1;
            }
            if end - first == 2 {
                let corner = edges[first..end].iter().map(|e| e.1).min().unwrap();
                state.enqueue(corner);
            }
            first = end;
        }
        ensure!(
            state.queue.heap.len() <= mesh.faces.len(),
            "live edge queue capacity exceeded"
        );
        Ok(state)
    }

    fn initialize(&mut self) -> Result<Vec<(u64, u32)>> {
        let mut edges = Vec::with_capacity(self.next.len());
        for face in 0..self.faces.len() {
            let triangle = self.faces[face];
            let [a, b, c] = triangle.map(|v| self.points[v as usize]);
            let normal = vector_cross(vector_sub(b, a), vector_sub(c, a));
            let length = vector_dot(normal, normal).sqrt();
            ensure!(length.is_finite(), "nonfinite initial face plane");
            if length > 0.0 {
                let n = normal.map(|v| v / length);
                self.normals[face] = n;
                let q = Quadric::plane([n[0], n[1], n[2], -vector_dot(n, a)]);
                for &v in &triangle {
                    self.quadrics[v as usize] = self.quadrics[v as usize].add(q);
                }
            } else {
                for &v in &triangle {
                    self.protected[v as usize] = true;
                }
            }
            for side in 0..3 {
                let corner = (3 * face + side) as u32;
                self.link(corner);
                let a = triangle[side];
                let b = triangle[(side + 1) % 3];
                edges.push(((u64::from(a.min(b)) << 32) | u64::from(a.max(b)), corner));
            }
        }
        edges.sort_unstable();
        let mut opposite = vec![u32::MAX; self.next.len()];
        let mut first = 0;
        while first < edges.len() {
            let mut end = first + 1;
            while end < edges.len() && edges[end].0 == edges[first].0 {
                end += 1;
            }
            let c = edges[first].1;
            if end - first == 2 && self.vertex(c) != self.vertex(edges[first + 1].1) {
                opposite[c as usize] = edges[first + 1].1;
                opposite[edges[first + 1].1 as usize] = c;
            } else {
                let a = self.vertex(c) as usize;
                let b = self.vertex(corner_next(c)) as usize;
                self.protected[a] = true;
                self.protected[b] = true;
            }
            first = end;
        }
        for vertex in 0..self.points.len() {
            if self.protected[vertex] || self.heads[vertex] == u32::MAX {
                continue;
            }
            let start = self.heads[vertex];
            let degree = self.incident(vertex as u32).len();
            let mut corner = start;
            let mut count = 0;
            loop {
                let next = opposite[corner as usize];
                if next == u32::MAX {
                    break;
                }
                corner = corner_next(next);
                count += 1;
                if corner == start || count >= degree {
                    break;
                }
            }
            if corner != start || count != degree {
                self.protected[vertex] = true;
            }
        }
        Ok(edges)
    }

    fn vertex(&self, corner: u32) -> u32 {
        self.faces[corner as usize / 3][corner as usize % 3]
    }

    fn link(&mut self, corner: u32) {
        let vertex = self.vertex(corner) as usize;
        let old = self.heads[vertex];
        self.next[corner as usize] = old;
        self.previous[corner as usize] = u32::MAX;
        if old != u32::MAX {
            self.previous[old as usize] = corner;
        }
        self.heads[vertex] = corner;
    }

    fn unlink(&mut self, corner: u32) {
        let vertex = self.vertex(corner) as usize;
        let previous = self.previous[corner as usize];
        let next = self.next[corner as usize];
        if previous == u32::MAX {
            self.heads[vertex] = next;
        } else {
            self.next[previous as usize] = next;
        }
        if next != u32::MAX {
            self.previous[next as usize] = previous;
        }
    }

    fn incident(&self, vertex: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut corner = self.heads[vertex as usize];
        while corner != u32::MAX {
            out.push(corner);
            corner = self.next[corner as usize];
        }
        out
    }

    fn edge_slot(&self, a: u32, b: u32) -> Option<u32> {
        let mut best = None;
        let mut corner = self.heads[a as usize];
        while corner != u32::MAX {
            let next = corner_next(corner);
            let previous = corner_next(next);
            let edge = if self.vertex(next) == b {
                Some(corner)
            } else if self.vertex(previous) == b {
                Some(previous)
            } else {
                None
            };
            if let Some(edge) = edge {
                best = Some(best.map_or(edge, |old: u32| old.min(edge)));
            }
            corner = self.next[corner as usize];
        }
        best
    }

    fn enqueue(&mut self, corner: u32) {
        let a = self.vertex(corner);
        let b = self.vertex(corner_next(corner));
        if self.protected[a as usize] || self.protected[b as usize] {
            return;
        }
        let q = self.quadrics[a as usize].add(self.quadrics[b as usize]);
        let cost = q.lower_bound(self.points[a as usize], self.points[b as usize]);
        self.queue.set(corner, cost);
    }

    fn star(&mut self, a: u32, b: u32) {
        self.star_faces.clear();
        for vertex in [a, b] {
            let mut corner = self.heads[vertex as usize];
            while corner != u32::MAX {
                self.star_faces.push(corner / 3);
                corner = self.next[corner as usize];
            }
        }
        self.star_faces.sort_unstable();
        self.star_faces.dedup();
    }

    fn link_valid(&mut self, a: u32, b: u32) -> bool {
        self.neighbors[0].clear();
        self.neighbors[1].clear();
        self.opposite.clear();
        self.remaining.clear();
        self.common.clear();
        let star = std::mem::take(&mut self.star_faces);
        for &face in &star {
            let triangle = self.faces[face as usize];
            for (i, v) in [a, b].into_iter().enumerate() {
                if triangle.contains(&v) {
                    self.neighbors[i].extend(triangle.into_iter().filter(|&n| n != v));
                }
            }
            if triangle.contains(&a) && triangle.contains(&b) {
                self.opposite
                    .extend(triangle.into_iter().filter(|&v| v != a && v != b));
            } else {
                let mut mapped = triangle.map(|v| if v == b { a } else { v });
                mapped.sort_unstable();
                self.remaining.push(mapped);
            }
        }
        self.star_faces = star;
        if self.opposite.len() != 2 || self.opposite[0] == self.opposite[1] {
            return false;
        }
        for row in &mut self.neighbors {
            row.sort_unstable();
            row.dedup();
        }
        for i in 0..self.neighbors[0].len() {
            let v = self.neighbors[0][i];
            if self.neighbors[1].binary_search(&v).is_ok() {
                self.common.push(v);
            }
        }
        self.opposite.sort_unstable();
        self.remaining.sort_unstable();
        self.common == self.opposite && !self.remaining.windows(2).any(|p| p[0] == p[1])
    }

    fn position_valid(&self, a: u32, b: u32, point: [f64; 3]) -> bool {
        if !point.iter().all(|v| v.is_finite()) {
            return false;
        }
        for &face in &self.star_faces {
            let triangle = self.faces[face as usize];
            if triangle.contains(&a) && triangle.contains(&b) {
                continue;
            }
            let old = triangle.map(|v| self.points[v as usize]);
            let new = triangle.map(|v| {
                if v == a || v == b {
                    point
                } else {
                    self.points[v as usize]
                }
            });
            let normal = vector_cross(vector_sub(new[1], new[0]), vector_sub(new[2], new[0]));
            let length = vector_dot(normal, normal).sqrt();
            let previous = vector_cross(vector_sub(old[1], old[0]), vector_sub(old[2], old[0]));
            if !length.is_finite()
                || length <= 0.0
                || vector_dot(normal, self.normals[face as usize]) / length < 0.5
                || vector_dot(normal, previous) <= 0.0
            {
                return false;
            }
        }
        true
    }

    fn collapse(&mut self, a: u32, b: u32, point: [f64; 3]) {
        let star = std::mem::take(&mut self.star_faces);
        self.star_vertices.clear();
        for &f in &star {
            self.star_vertices.extend(self.faces[f as usize]);
        }
        self.star_vertices.sort_unstable();
        self.star_vertices.dedup();
        self.neighborhood.clear();
        for i in 0..self.star_vertices.len() {
            let v = self.star_vertices[i];
            let mut corner = self.heads[v as usize];
            while corner != u32::MAX {
                self.neighborhood.push(corner / 3);
                corner = self.next[corner as usize];
            }
        }
        self.neighborhood.sort_unstable();
        self.neighborhood.dedup();
        let neighborhood = std::mem::take(&mut self.neighborhood);
        for &f in &neighborhood {
            for side in 0..3 {
                self.queue.remove(3 * f + side);
            }
        }
        for &f in &star {
            for side in 0..3 {
                self.unlink(3 * f + side);
            }
        }
        self.points[a as usize] = point;
        self.quadrics[a as usize] = self.quadrics[a as usize].add(self.quadrics[b as usize]);
        for &f in &star {
            let triangle = self.faces[f as usize];
            if triangle.contains(&a) && triangle.contains(&b) {
                self.faces[f as usize] = [u32::MAX; 3];
                self.live_faces -= 1;
            } else {
                self.faces[f as usize] = triangle.map(|v| if v == b { a } else { v });
                for side in 0..3 {
                    self.link(3 * f + side);
                }
            }
        }
        self.slots.clear();
        for &f in &neighborhood {
            if self.faces[f as usize][0] == u32::MAX {
                continue;
            }
            for side in 0..3 {
                let c = 3 * f + side;
                let va = self.vertex(c);
                let vb = self.vertex(corner_next(c));
                let slot = self.edge_slot(va, vb);
                if let Some(slot) = slot {
                    self.slots.push(slot);
                }
            }
        }
        self.slots.sort_unstable();
        self.slots.dedup();
        let slots = std::mem::take(&mut self.slots);
        for slot in slots.iter().copied() {
            self.enqueue(slot);
        }
        self.slots = slots;
        self.neighborhood = neighborhood;
        self.star_faces = star;
        self.contractions += 1;
    }

    fn run(
        &mut self,
        target: usize,
        mut audit: impl FnMut(&Self, u32, u32, [f64; 3]) -> Result<()>,
    ) -> Result<()> {
        while self.live_faces > target {
            let (corner, lower) = self.queue.pop().with_context(|| {
                format!(
                    "simplification legal queue exhausted at {} faces, target {target}",
                    self.live_faces
                )
            })?;
            let x = self.vertex(corner);
            let y = self.vertex(corner_next(corner));
            let (a, b) = (x.min(y), x.max(y));
            self.star(a, b);
            if !self.link_valid(a, b) {
                continue;
            }
            let quadric = self.quadrics[a as usize].add(self.quadrics[b as usize]);
            let point = quadric
                .candidates(self.points[a as usize], self.points[b as usize])
                .into_iter()
                .flatten()
                .map(|p| p.map(|x| f64::from(x as f32)))
                .filter(|&p| self.position_valid(a, b, p))
                .min_by(|&p, &q| quadric.energy(p).total_cmp(&quadric.energy(q)));
            let Some(point) = point else {
                continue;
            };
            let cost = quadric.energy(point).max(0.0);
            ensure!(cost.is_finite(), "nonfinite contraction cost");
            if cost > lower
                && self.queue.heap.first().is_some_and(|&next| {
                    self.queue.costs[next as usize]
                        .total_cmp(&cost)
                        .then(next.cmp(&corner))
                        .is_lt()
                })
            {
                self.queue.set(corner, cost);
                continue;
            }
            audit(self, a, b, point)?;
            self.collapse(a, b, point);
            if self.contractions.is_multiple_of(250_000) {
                println!(
                    "MESH_QEM_PROGRESS contractions={} faces={} queue={} queue_peak={} timing=false",
                    self.contractions,
                    self.live_faces,
                    self.queue.heap.len(),
                    self.queue.peak
                );
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(SparseMesh, Vec<usize>, Vec<usize>)> {
        ensure!(
            self.queue.peak <= self.next.len(),
            "live queue exceeded original corner capacity"
        );
        let mut used = vec![false; self.points.len()];
        for triangle in &self.faces {
            if triangle[0] != u32::MAX {
                for &v in triangle {
                    used[v as usize] = true;
                }
            }
        }
        let mut mapping = vec![-1i32; self.points.len()];
        let mut vertices = Vec::new();
        let mut original_vertices = Vec::new();
        for (v, &live) in used.iter().enumerate() {
            if live {
                mapping[v] = i32::try_from(vertices.len() / 3)
                    .context("simplified vertex capacity overflow")?;
                vertices.extend(self.points[v].map(|x| x as f32));
                original_vertices.push(v);
            }
        }
        let mut faces = Vec::with_capacity(3 * self.live_faces);
        let mut ancestry = Vec::with_capacity(self.live_faces);
        for (f, triangle) in self.faces.iter().enumerate() {
            if triangle[0] != u32::MAX {
                faces.extend(triangle.map(|v| mapping[v as usize]));
                ancestry.push(f);
            }
        }
        let mesh = SparseMesh { vertices, faces };
        mesh.validate()?;
        Ok((mesh, ancestry, original_vertices))
    }
}

fn component_root(parent: &mut [usize], mut vertex: usize) -> usize {
    while parent[vertex] != vertex {
        parent[vertex] = parent[parent[vertex]];
        vertex = parent[vertex];
    }
    vertex
}

fn normalize_vertices(vertices: &mut [f64]) -> Result<()> {
    ensure!(
        !vertices.is_empty()
            && vertices.len().is_multiple_of(3)
            && vertices.iter().all(|v| v.is_finite()),
        "invalid normalization vertices"
    );
    let mut mean = [0.0; 3];
    for point in vertices.as_chunks::<3>().0 {
        for axis in 0..3 {
            mean[axis] += point[axis];
        }
    }
    for value in &mut mean {
        *value /= (vertices.len() / 3) as f64;
    }
    let mut radius = 0.0f64;
    for point in vertices.as_chunks::<3>().0 {
        let delta: [f64; 3] = std::array::from_fn(|axis| point[axis] - mean[axis]);
        let length = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        radius = radius.max(length);
    }
    ensure!(
        radius.is_finite() && radius > 0.0,
        "mesh cannot be normalized to a positive finite radius"
    );
    for point in vertices.as_chunks_mut::<3>().0 {
        for axis in 0..3 {
            point[axis] = (point[axis] - mean[axis]) / radius;
        }
    }
    Ok(())
}

fn triangulate_boundary(
    vertices: &[f32],
    polygon: &mut Vec<u32>,
    output: &mut Vec<i32>,
) -> Result<()> {
    let point =
        |v: u32| <[f32; 3]>::try_from(&vertices[3 * v as usize..3 * v as usize + 3]).unwrap();
    let sub = |a: [f32; 3], b: [f32; 3]| std::array::from_fn::<_, 3, _>(|i| a[i] - b[i]);
    let dot = |a: [f32; 3], b: [f32; 3]| (0.0 + a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    while polygon.len() > 3 {
        let n = polygon.len();
        let mut center = [0f32; 3];
        for &index in polygon.iter() {
            for (sum, value) in center.iter_mut().zip(point(index)) {
                *sum += value;
            }
        }
        for value in &mut center {
            *value /= n as f32;
        }
        let tangents = (0..n)
            .map(|i| {
                let t = sub(point(polygon[(i + 1) % n]), point(polygon[i]));
                let length = dot(t, t).sqrt() + 1e-6;
                t.map(|v| v / length)
            })
            .collect::<Vec<_>>();
        let mut ear = 0;
        let mut best = f32::NEG_INFINITY;
        for i in 0..n {
            let previous = tangents[(i + n - 1) % n];
            let normal = cross(previous.map(|v| -v), tangents[i]);
            let radial = cross(
                sub(point(polygon[(i + 1) % n]), center),
                sub(point(polygon[i]), center),
            );
            let side = dot(radial, normal);
            let sign = if side > 0.0 {
                1.0
            } else if side < 0.0 {
                -1.0
            } else {
                0.0
            };
            let angle = (dot(normal, normal).sqrt() * sign).atan2(-dot(previous, tangents[i]));
            ensure!(angle.is_finite(), "nonfinite boundary angle");
            let score = if angle == 0.0 {
                f32::INFINITY
            } else {
                angle.recip()
            };
            if score > best {
                best = score;
                ear = i;
            }
        }
        output.extend([
            polygon[(ear + 1) % n] as i32,
            polygon[ear] as i32,
            polygon[(ear + n - 1) % n] as i32,
        ]);
        polygon.remove(ear);
    }
    output.extend(polygon.iter().rev().map(|&v| v as i32));
    Ok(())
}

fn cube_edge_corners(edge: usize) -> [usize; 2] {
    let axis = edge / 4;
    let compressed = edge % 4;
    let lower = (compressed & ((1 << axis) - 1)) | ((compressed >> axis) << (axis + 1));
    [lower, lower | (1 << axis)]
}

fn cube_face_edges(axis: usize, side: usize) -> [usize; 4] {
    let others: Vec<_> = (0..3).filter(|&a| a != axis).collect();
    let base = side << axis;
    let corners = [
        base,
        base | (1 << others[0]),
        base | (1 << others[0]) | (1 << others[1]),
        base | (1 << others[1]),
    ];
    std::array::from_fn(|i| {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        let direction = (a ^ b).trailing_zeros() as usize;
        let lower = a.min(b);
        4 * direction + (lower & ((1 << direction) - 1)) + ((lower >> (direction + 1)) << direction)
    })
}

fn cube_components(mask: u8) -> Result<[i8; 12]> {
    let mut adjacency = [0u16; 12];
    let mut crossing = 0u16;
    for edge in 0..12 {
        let [a, b] = cube_edge_corners(edge);
        if ((mask >> a) ^ (mask >> b)) & 1 != 0 {
            crossing |= 1 << edge;
        }
    }
    for axis in 0..3 {
        for side in 0..2 {
            let rim = cube_face_edges(axis, side);
            let selected: Vec<_> = rim
                .into_iter()
                .filter(|&e| crossing & (1 << e) != 0)
                .collect();
            let mut join = |a, b| {
                adjacency[a] |= 1u16 << b;
                adjacency[b] |= 1u16 << a;
            };
            if selected.len() == 2 {
                join(selected[0], selected[1]);
            } else if selected.len() == 4 {
                for i in 0..4 {
                    let previous = cube_edge_corners(rim[(i + 3) % 4]);
                    let current = cube_edge_corners(rim[i]);
                    let corner = *current
                        .iter()
                        .find(|c| previous.contains(c))
                        .context("cube face edges do not meet")?;
                    if mask & (1 << corner) != 0 {
                        join(rim[(i + 3) % 4], rim[i]);
                    }
                }
            } else {
                ensure!(selected.is_empty(), "invalid cube face crossing parity");
            }
        }
    }
    for (edge, neighbours) in adjacency.iter().enumerate() {
        ensure!(
            neighbours.count_ones() == if crossing & (1 << edge) != 0 { 2 } else { 0 },
            "cube face graph is not a disjoint union of cycles"
        );
    }
    let mut order: Vec<_> = (0..12).collect();
    order.sort_unstable_by_key(|&edge| cube_edge_corners(edge));
    let mut labels = [-1i8; 12];
    let mut component = 0;
    for edge in order {
        if crossing & (1 << edge) == 0 || labels[edge] >= 0 {
            continue;
        }
        let mut pending = 1u16 << edge;
        while pending != 0 {
            let next = pending.trailing_zeros() as usize;
            pending &= !(1 << next);
            if labels[next] < 0 {
                labels[next] = component;
                pending |= adjacency[next];
            }
        }
        component += 1;
    }
    ensure!(component <= 4, "cube dual vertex count exceeds four");
    Ok(labels)
}

/// Rows contain 12 edge-component IDs, component count, and six alternating-face split bits.
/// Corners use x-bit0; edge = 4*axis + compressed lower corner; face = 2*axis + side.
pub fn cube_topology() -> Result<[[i8; 14]; 256]> {
    let mut table = [[-1i8; 14]; 256];
    for (mask, row) in table.iter_mut().enumerate() {
        let labels = cube_components(mask as u8)?;
        row[..12].copy_from_slice(&labels);
        row[12] = labels.into_iter().max().context("empty cube edge labels")? + 1;
        row[13] = 0;
    }
    for mask in 0..256 {
        for axis in 0..3 {
            for side in 0..2 {
                let rim = cube_face_edges(axis, side);
                if rim.iter().all(|&edge| table[mask][edge] >= 0) {
                    let own = table[mask][rim[0]];
                    let opposite = table[mask ^ 255][rim[0]];
                    if rim.iter().all(|&edge| table[mask][edge] == own)
                        && rim.iter().any(|&edge| table[mask ^ 255][edge] != opposite)
                    {
                        table[mask][13] |= 1 << (2 * axis + side);
                    }
                }
            }
        }
    }
    Ok(table)
}

pub struct SparseSites {
    coordinates: Vec<[i32; 4]>,
    sorted: Vec<([i32; 4], i32)>,
}

pub struct SparseCorners {
    pub sites: SparseSites,
    /// Row-major [cubes,8], with x-bit0 corners.
    pub cube_to_corner: Vec<u32>,
    pub contributor_offsets: Vec<u64>,
    /// Flattened cube/corner IDs, grouped by unique corner.
    pub contributors: Vec<u32>,
}

pub struct SerializedWindows {
    pub(crate) keys: [Vec<u64>; 2],
    pub(crate) order: [Vec<u32>; 2],
    pub(crate) inverse: [Vec<u32>; 2],
    pub(crate) pad: Vec<u32>,
    pub(crate) unpad: Vec<u32>,
    pub(crate) offsets: Vec<u32>,
}
/// At most `parts` ranges over the sorted parents, of near equal length; a range ends where the
/// batch or the first coordinate changes, and none is empty.
fn subdivision_ranges(sorted: &[([i32; 4], i32)], parts: usize) -> Vec<(usize, usize)> {
    let len = sorted.len();
    let parts = parts.max(1);
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 1..parts {
        let mut end = (len / parts * part).max(start + 1);
        while end < len && sorted[end].0[..2] == sorted[end - 1].0[..2] {
            end += 1;
        }
        if end == len {
            break;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges.push((start, len));
    ranges
}

/// `work(part, start, end)` over the ranges, on a scoped thread each when there are several; the
/// error of a range comes back after every range ended.
fn subdivision_in_ranges(
    ranges: &[(usize, usize)],
    work: &(impl Fn(usize, usize, usize) -> Result<()> + Sync),
) -> Result<()> {
    let Some(&(start, end)) = ranges.first() else {
        return Ok(());
    };
    if ranges.len() == 1 {
        return work(0, start, end);
    }
    std::thread::scope(|scope| {
        let workers: Vec<_> = ranges[1..]
            .iter()
            .enumerate()
            .map(|(index, &(start, end))| scope.spawn(move || work(index + 1, start, end)))
            .collect();
        let mine = work(0, start, end);
        for worker in workers {
            worker.join().expect("a subdivision range panicked")?;
        }
        mine
    })
}

impl SparseSites {
    pub fn unit_ball_frame(&self) -> Result<[[f32; 4]; 4]> {
        let batch = self.coordinates[0][0];
        ensure!(
            self.coordinates.iter().all(|p| p[0] == batch),
            "unit-ball frame requires one sample"
        );
        let mut sum = [0u64; 3];
        for p in &self.coordinates {
            for a in 0..3 {
                sum[a] = sum[a]
                    .checked_add(p[a + 1] as u64)
                    .context("coordinate sum overflow")?;
            }
        }
        let inverse = 1.0f32 / self.coordinates.len() as f32;
        let center = sum.map(|v| v as f32 * inverse);
        let radius = self
            .coordinates
            .iter()
            .map(|p| {
                let d: [f32; 3] = std::array::from_fn(|a| p[a + 1] as f32 - center[a]);
                ((d[0] * d[0] + d[2] * d[2]) + d[1] * d[1]).sqrt()
            })
            .fold(0f32, f32::max)
            + 1e-8;
        ensure!(
            radius.is_finite() && radius > 0.0,
            "invalid unit-ball radius"
        );
        let mut frame = [[0.0; 4]; 4];
        for a in 0..3 {
            frame[a][a] = 1.0 / radius;
            frame[a][3] = -center[a] / radius;
        }
        frame[3][3] = 1.0;
        Ok(frame)
    }

    pub fn cube_corners(&self) -> Result<SparseCorners> {
        let count = self
            .coordinates
            .len()
            .checked_mul(8)
            .filter(|&v| v <= i32::MAX as usize)
            .context("expanded cube corner count exceeds indexing capacity")?;
        ensure!(
            self.coordinates
                .iter()
                .all(|p| p[1..].iter().all(|&v| v < i32::MAX)),
            "cube corner coordinate overflow"
        );
        let mut expanded = Vec::with_capacity(count);
        for p in &self.coordinates {
            for corner in 0..8 {
                expanded.push([
                    p[0],
                    p[1] + (corner & 1),
                    p[2] + ((corner >> 1) & 1),
                    p[3] + ((corner >> 2) & 1),
                ]);
            }
        }
        let (sites, cube_to_corner) = Self::deduplicate(expanded)?;
        let unique = sites.coordinates.len();
        let mut offsets = vec![0u64; unique + 1];
        for &corner in &cube_to_corner {
            offsets[corner as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut cursor = offsets[..unique].to_vec();
        let mut contributors = vec![0u32; count];
        for (source, &corner) in cube_to_corner.iter().enumerate() {
            let at = &mut cursor[corner as usize];
            contributors[*at as usize] = source as u32;
            *at += 1;
        }
        Ok(SparseCorners {
            sites,
            cube_to_corner,
            contributor_offsets: offsets,
            contributors,
        })
    }

    /// Lexicographic unique coordinates and input-row to unique-row indices.
    pub fn deduplicate(coordinates: Vec<[i32; 4]>) -> Result<(Self, Vec<u32>)> {
        ensure!(
            !coordinates.is_empty() && coordinates.len() <= i32::MAX as usize,
            "invalid sparse corner count"
        );
        let mut order: Vec<_> = coordinates.into_iter().enumerate().collect();
        order.sort_unstable_by_key(|&(_, p)| p);
        let mut inverse = vec![0; order.len()];
        let mut unique = Vec::new();
        for (row, point) in order {
            if unique.last() != Some(&point) {
                unique.push(point);
            }
            inverse[row] = (unique.len() - 1) as u32;
        }
        Ok((Self::new(unique)?, inverse))
    }
    pub fn new(coordinates: Vec<[i32; 4]>) -> Result<Self> {
        ensure!(
            !coordinates.is_empty() && coordinates.len() <= i32::MAX as usize,
            "invalid sparse site count"
        );
        ensure!(
            coordinates.iter().flatten().all(|&x| x >= 0),
            "negative sparse coordinate"
        );
        ensure!(
            coordinates.windows(2).all(|p| p[0][0] <= p[1][0]),
            "sparse sample rows must be contiguous and batch ordered"
        );
        let mut sorted: Vec<_> = coordinates
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i as i32))
            .collect();
        sorted.sort_unstable_by_key(|&(p, _)| p);
        ensure!(
            sorted.windows(2).all(|p| p[0].0 != p[1].0),
            "duplicate sparse coordinate"
        );
        Ok(Self {
            coordinates,
            sorted,
        })
    }
    pub fn coordinates(&self) -> &[[i32; 4]] {
        &self.coordinates
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn sorted_rows(&self) -> &[([i32; 4], i32)] {
        &self.sorted
    }
    pub fn row(&self, point: [i32; 4]) -> Option<i32> {
        self.sorted
            .binary_search_by_key(&point, |&(p, _)| p)
            .ok()
            .map(|i| self.sorted[i].1)
    }
    pub fn serialized_windows(&self, window: usize) -> Result<SerializedWindows> {
        ensure!(
            window > 0 && window <= i32::MAX as usize,
            "invalid serialized window size"
        );
        let maximum = self
            .coordinates
            .iter()
            .flat_map(|p| &p[1..])
            .copied()
            .max()
            .context("empty sparse coordinates")? as u32;
        let depth = u32::BITS - maximum.leading_zeros();
        let batches = self
            .coordinates
            .last()
            .context("empty sparse coordinates")?[0] as u64
            + 1;
        ensure!(
            depth <= 16 && 3 * depth + u64::BITS - batches.leading_zeros() <= 63,
            "serialized coordinate or batch exceeds Morton capacity"
        );
        let rows = self.coordinates.len();
        let mut result = SerializedWindows {
            keys: std::array::from_fn(|_| Vec::with_capacity(rows)),
            order: std::array::from_fn(|_| Vec::with_capacity(rows)),
            inverse: std::array::from_fn(|_| vec![0; rows]),
            pad: Vec::new(),
            unpad: Vec::with_capacity(rows),
            offsets: vec![0],
        };
        for order in 0..2 {
            for p in &self.coordinates {
                let axes = if order == 0 {
                    [p[1], p[2], p[3]]
                } else {
                    [p[2], p[1], p[3]]
                };
                let mut key = (p[0] as u64) << (3 * depth);
                for bit in 0..depth {
                    for (axis, value) in axes.into_iter().enumerate() {
                        key |= (((value as u64) >> bit) & 1) << (3 * bit + 2 - axis as u32);
                    }
                }
                result.keys[order].push(key);
            }
            result.order[order].extend(0..rows as u32);
            result.order[order].sort_unstable_by_key(|&row| result.keys[order][row as usize]);
            for (rank, &row) in result.order[order].iter().enumerate() {
                result.inverse[order][row as usize] = rank as u32;
            }
        }
        let mut first = 0;
        while first < rows {
            let count =
                self.coordinates[first..].partition_point(|p| p[0] == self.coordinates[first][0]);
            let padded = if count > window {
                count
                    .div_ceil(window)
                    .checked_mul(window)
                    .context("serialized padded count overflow")?
            } else {
                count
            };
            let base = result.pad.len();
            let end = base
                .checked_add(padded)
                .context("serialized padded count overflow")?;
            ensure!(
                end <= i32::MAX as usize,
                "serialized padded rows exceed indexing capacity"
            );
            result
                .unpad
                .extend((base..base + count).map(|row| row as u32));
            result
                .pad
                .extend((first..first + count).map(|row| row as u32));
            if padded > count {
                let tail = count % window;
                result
                    .pad
                    .extend((first + count - window..first + count - tail).map(|row| row as u32));
            }
            for start in (base..end).step_by(window) {
                result
                    .offsets
                    .push((start + window.min(end - start)) as u32);
            }
            first += count;
        }
        Ok(result)
    }
    pub fn downsample(&self, factor: i32) -> Result<(Self, Vec<u32>)> {
        ensure!(factor > 0, "invalid sparse downsample factor");
        let parents: Vec<_> = self
            .coordinates
            .iter()
            .map(|p| [p[0], p[1] / factor, p[2] / factor, p[3] / factor])
            .collect();
        let mut coordinates = parents.clone();
        coordinates.sort_unstable();
        coordinates.dedup();
        let inverse = parents
            .iter()
            .map(|p| {
                coordinates
                    .binary_search(p)
                    .ok()
                    .map(|i| i as u32)
                    .context("sparse parent not found")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((Self::new(coordinates)?, inverse))
    }
    /// Published [kx,ky,kz] order; the missing-neighbour sentinel is -1.
    pub fn neighbours_3x3(&self) -> Result<Vec<[i32; 27]>> {
        self.coordinates
            .len()
            .checked_mul(27 * size_of::<i32>())
            .context("sparse neighbour allocation overflow")?;
        self.coordinates
            .iter()
            .map(|&p| {
                let mut map = [-1; 27];
                for (tap, slot) in map.iter_mut().enumerate() {
                    let delta = [
                        (tap / 9) as i32 - 1,
                        ((tap / 3) % 3) as i32 - 1,
                        (tap % 3) as i32 - 1,
                    ];
                    let mut neighbour = p;
                    for axis in 0..3 {
                        neighbour[axis + 1] = p[axis + 1]
                            .checked_add(delta[axis])
                            .context("sparse neighbour coordinate overflow")?;
                    }
                    *slot = self.row(neighbour).unwrap_or(-1);
                }
                Ok(map)
            })
            .collect()
    }
    /// Children retain parent order; child bit zero is X, then Y, then Z.
    pub fn subdivide(
        &self,
        active: &[[bool; 8]],
        capacity: usize,
    ) -> Result<(Self, Vec<[u32; 2]>)> {
        self.subdivide_with_offsets(
            active,
            capacity,
            &std::array::from_fn(|child| std::array::from_fn(|axis| ((child >> axis) & 1) as i32)),
        )
    }
    pub fn subdivide_with_offsets(
        &self,
        active: &[[bool; 8]],
        capacity: usize,
        offsets: &[[i32; 3]; 8],
    ) -> Result<(Self, Vec<[u32; 2]>)> {
        ensure!(
            offsets.iter().flatten().all(|&x| matches!(x, 0 | 1))
                && (0..8).all(|child| !offsets[..child].contains(&offsets[child])),
            "invalid subdivision child offsets"
        );
        ensure!(
            active.len() == self.coordinates.len(),
            "subdivision mask/site count mismatch"
        );
        let count = active.iter().flatten().filter(|&&x| x).count();
        let parents = self.coordinates.len();
        ensure!(
            count > 0,
            "subdivision of {parents} sites has no active child"
        );
        ensure!(
            count <= capacity && count <= i32::MAX as usize,
            "subdivision of {parents} sites has {count} active children above a capacity of {capacity}"
        );
        // A child is `2 x parent + offset` on every axis: the sorted children follow the batch,
        // the first coordinate of the parent, its offset, the second coordinate, its offset, the
        // third coordinate and its offset. The parents of one batch and first coordinate are a
        // run of the sorted parents and those of one batch, first and second coordinate a run
        // inside it; every run of the first kind is walked once per x and y offset.
        let mut corner = [[[0usize; 2]; 2]; 2];
        for (child, offset) in offsets.iter().enumerate() {
            corner[offset[0] as usize][offset[1] as usize][offset[2] as usize] = child;
        }
        // The first row of the children of every parent.
        let mut first = Vec::with_capacity(active.len() + 1);
        let mut running = 0u32;
        first.push(running);
        for mask in active {
            running += mask.iter().filter(|&&on| on).count() as u32;
            first.push(running);
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let ranges = subdivision_ranges(
            &self.sorted,
            threads.min(self.sorted.len() / (1 << 16)).max(1),
        );
        // The first sorted entry of every range.
        let mut sorted_first = Vec::with_capacity(ranges.len() + 1);
        sorted_first.push(0usize);
        for &(start, end) in &ranges {
            let children: usize = self.sorted[start..end]
                .iter()
                .map(|&(_, row)| active[row as usize].iter().filter(|&&on| on).count())
                .sum();
            sorted_first.push(sorted_first[sorted_first.len() - 1] + children);
        }
        let mut coordinates: Vec<[i32; 4]> = Vec::with_capacity(count);
        let mut source: Vec<[u32; 2]> = Vec::with_capacity(count);
        let mut sorted: Vec<([i32; 4], i32)> = Vec::with_capacity(count);
        let addresses = (
            coordinates.spare_capacity_mut().as_mut_ptr() as usize,
            source.spare_capacity_mut().as_mut_ptr() as usize,
            sorted.spare_capacity_mut().as_mut_ptr() as usize,
        );
        subdivision_in_ranges(&ranges, &|part, start, end| {
            let mut out = sorted_first[part];
            let mut lines: Vec<(usize, usize)> = Vec::new();
            let mut column = start;
            while column < end {
                // `lines`: the runs of one second coordinate inside the column.
                lines.clear();
                let mut line = column;
                while line < end && self.sorted[line].0[..2] == self.sorted[column].0[..2] {
                    let mut line_end = line + 1;
                    while line_end < end && self.sorted[line_end].0[..3] == self.sorted[line].0[..3]
                    {
                        line_end += 1;
                    }
                    lines.push((line, line_end));
                    line = line_end;
                }
                let next_column = line;
                for by_y in &corner {
                    for &(line, line_end) in &lines {
                        for &pair in by_y {
                            for &(parent, parent_row) in &self.sorted[line..line_end] {
                                let parent_row = parent_row as usize;
                                let mask = active[parent_row];
                                for child in pair {
                                    if !mask[child] {
                                        continue;
                                    }
                                    let mut point = parent;
                                    for axis in 0..3 {
                                        point[axis + 1] = parent[axis + 1]
                                            .checked_mul(2)
                                            .and_then(|value| {
                                                value.checked_add(offsets[child][axis])
                                            })
                                            .context("subdivision coordinate overflow")?;
                                    }
                                    let child_row = first[parent_row]
                                        + mask[..child].iter().filter(|&&on| on).count() as u32;
                                    // SAFETY: a range writes the sorted entries and the child rows
                                    // of its own parents; no other range writes either.
                                    unsafe {
                                        (addresses.0 as *mut [i32; 4])
                                            .add(child_row as usize)
                                            .write(point);
                                        (addresses.1 as *mut [u32; 2])
                                            .add(child_row as usize)
                                            .write([parent_row as u32, child as u32]);
                                        (addresses.2 as *mut ([i32; 4], i32))
                                            .add(out)
                                            .write((point, child_row as i32));
                                    }
                                    out += 1;
                                }
                            }
                        }
                    }
                }
                column = next_column;
            }
            Ok(())
        })?;
        // SAFETY: the ranges wrote every child row and every sorted entry below `count`.
        unsafe {
            coordinates.set_len(count);
            source.set_len(count);
            sorted.set_len(count);
        }
        Ok((
            Self {
                coordinates,
                sorted,
            },
            source,
        ))
    }
    pub fn scaled_coordinates(&self, source_grid: u32, target_grid: u32) -> Result<Vec<[f32; 3]>> {
        self.scale_sites(source_grid, target_grid, |_, point| point)
    }

    fn scale_sites<T>(
        &self,
        source_grid: u32,
        target_grid: u32,
        map: impl Fn(i32, [f32; 3]) -> T,
    ) -> Result<Vec<T>> {
        ensure!(
            source_grid > 0 && target_grid > 1 && target_grid <= i32::MAX as u32,
            "invalid cascade grids"
        );
        let mut coordinates = Vec::with_capacity(self.coordinates.len());
        for &p in &self.coordinates {
            let mut result = [0.0; 3];
            for axis in 1..4 {
                ensure!(
                    (p[axis] as u32) < source_grid,
                    "cascade coordinate outside source grid"
                );
                let centered = p[axis] as f32 + 0.5;
                let scaled = (centered / source_grid as f32) * (target_grid - 1) as f32;
                ensure!(
                    scaled.is_finite() && scaled.round_ties_even() < i32::MAX as f32,
                    "quantized coordinate overflow"
                );
                result[axis - 1] = scaled;
            }
            coordinates.push(map(p[0], result));
        }
        Ok(coordinates)
    }
    pub fn round_unique(&self, source_grid: u32, target_grid: u32) -> Result<Self> {
        let mut coordinates = self.scale_sites(source_grid, target_grid, |batch, point| {
            let [x, y, z] = point.map(|v| v.round_ties_even() as i32);
            [batch, x, y, z]
        })?;
        coordinates.sort_unstable();
        coordinates.dedup();
        coordinates.shrink_to_fit();
        let sorted = coordinates
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i as i32))
            .collect();
        Ok(Self {
            coordinates,
            sorted,
        })
    }
}

#[cfg(test)]
mod tests;
