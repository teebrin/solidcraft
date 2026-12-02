//! The mesh of a terrain's edge: where its outline crosses the grid, the cells' triangles are cut
//! along the outline on the CPU, and walls stand on the outline. The heights stay in the texture:
//! the vertex shader places every vertex on the grid triangle under it, so the mesh depends on the
//! outline alone and the heights can change without rebuilding it.
//!
//! The grid's cells are classified once: whole (the shader draws them), outside (dropped) or on the
//! edge (drawn from this mesh). A cell on the edge is cut as the shader splits it, into its two
//! triangles (corners (0,0) (1,0) (1,1) and (0,0) (1,1) (0,1)), so that every piece of the mesh lies
//! on one plane of the surface.
use std::collections::HashMap;

use super::TerrainOutline;

/// A vertex of the edge mesh: `p` in grid points (point (i, j) at (i, j)), `n` a wall's outward
/// horizontal normal, `kind` one of the `KIND_*`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Vertex {
    pub p: [f32; 2],
    pub n: [f32; 2],
    pub kind: u32,
}

/// On the surface, lit with its normal.
pub(super) const KIND_TOP: u32 = 0;
/// At the bottom, facing down.
pub(super) const KIND_BOTTOM: u32 = 1;
/// A wall's top, on the surface, and its foot, at the bottom.
pub(super) const KIND_WALL_TOP: u32 = 2;
pub(super) const KIND_WALL_FOOT: u32 = 3;

/// A cell of the grid, in the mask the shader reads.
pub(super) const CELL_OUTSIDE: u8 = 0;
pub(super) const CELL_WHOLE: u8 = 1;
pub(super) const CELL_EDGE: u8 = 2;

pub(super) struct Mesh {
    pub vertices: Vec<Vertex>,
    /// One per grid cell, row by row (x fastest), `(size[0] - 1) × (size[1] - 1)` of them.
    pub mask: Vec<u8>,
}

/// The rings are nudged by this much (in grid points, a different amount along x and y) so that no
/// vertex of theirs falls exactly on a grid line or a cell's diagonal, and no edge along one: the
/// cut then has no exact coincidence to resolve, at no visible cost.
const NUDGE: [f64; 2] = [0.754_877_666e-6, 0.569_840_291e-6];
/// The deepest a cut piece is halved to open a ring lying wholly inside it.
const MAX_SPLITS: u32 = 24;

/// An edge of a ring: its ends, and where it lies in its ring.
#[derive(Clone, Copy)]
struct Edge {
    a: [f64; 2],
    b: [f64; 2],
    ring: usize,
    index: usize,
}

struct Region {
    extent: [[f64; 2]; 2],
    /// Whether any ring is given: without one, the whole extent is inside.
    ringed: bool,
    edges: Vec<Edge>,
    /// The number of edges in each ring.
    ring_lengths: Vec<usize>,
    /// The edges spanning each row of cells (row `first_row + k` at index k).
    first_row: i64,
    rows: Vec<Vec<usize>>,
    /// The edges crossing each cell.
    cells: HashMap<(i64, i64), Vec<usize>>,
}

impl Region {
    fn new(outline: &TerrainOutline) -> Self {
        let mut edges = Vec::new();
        let mut ring_lengths = Vec::new();
        for ring in &outline.rings {
            let mut points: Vec<[f64; 2]> = ring.iter().map(|p| [p[0] + NUDGE[0], p[1] + NUDGE[1]]).collect();
            points.dedup();
            if points.len() > 1 && points.first() == points.last() {
                points.pop();
            }
            if points.len() < 3 || points.iter().flatten().any(|v| !v.is_finite()) {
                continue;
            }
            let ring = ring_lengths.len();
            let n = points.len();
            for index in 0..n {
                edges.push(Edge { a: points[index], b: points[(index + 1) % n], ring, index });
            }
            ring_lengths.push(n);
        }
        let ringed = !ring_lengths.is_empty();
        let first_row = edges.iter().map(|e| e.a[1].min(e.b[1]).floor() as i64).min().unwrap_or(0);
        let last_row = edges.iter().map(|e| e.a[1].max(e.b[1]).floor() as i64).max().unwrap_or(-1);
        let mut rows = vec![Vec::new(); (last_row - first_row + 1).max(0) as usize];
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (k, e) in edges.iter().enumerate() {
            let (y0, y1) = (e.a[1].min(e.b[1]), e.a[1].max(e.b[1]));
            for row in y0.floor() as i64..=y1.floor() as i64 {
                rows[(row - first_row) as usize].push(k);
                // The part of the edge inside the row, and the cells it crosses.
                let (lo, hi) = ((row as f64).max(y0), ((row + 1) as f64).min(y1));
                let x_at = |y: f64| if e.b[1] == e.a[1] { None } else { Some(e.a[0] + (y - e.a[1]) * (e.b[0] - e.a[0]) / (e.b[1] - e.a[1])) };
                let (x0, x1) = match (x_at(lo), x_at(hi)) {
                    (Some(p), Some(q)) => (p.min(q), p.max(q)),
                    _ => (e.a[0].min(e.b[0]), e.a[0].max(e.b[0])),
                };
                for column in x0.floor() as i64..=x1.floor() as i64 {
                    cells.entry((column, row)).or_default().push(k);
                }
            }
        }
        Self { extent: outline.extent, ringed, edges, ring_lengths, first_row, rows, cells }
    }

    /// Whether `p` is inside the extent and, by the even-odd rule, inside the rings.
    fn inside(&self, p: [f64; 2]) -> bool {
        let [lo, hi] = self.extent;
        if !(p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1]) {
            return false;
        }
        if !self.ringed {
            return true;
        }
        let Some(row) = self.rows.get((p[1].floor() as i64 - self.first_row) as usize) else { return false };
        let mut inside = false;
        for &k in row {
            let e = &self.edges[k];
            if (e.a[1] <= p[1]) != (e.b[1] <= p[1]) && e.a[0] + (p[1] - e.a[1]) * (e.b[0] - e.a[0]) / (e.b[1] - e.a[1]) > p[0] {
                inside = !inside;
            }
        }
        inside
    }

    /// The x where the rings cross the line at height `y`, sorted.
    fn crossings(&self, y: f64, out: &mut Vec<f64>) {
        out.clear();
        if let Some(row) = self.rows.get((y.floor() as i64 - self.first_row) as usize) {
            for &k in row {
                let e = &self.edges[k];
                if (e.a[1] <= y) != (e.b[1] <= y) {
                    out.push(e.a[0] + (y - e.a[1]) * (e.b[0] - e.a[0]) / (e.b[1] - e.a[1]));
                }
            }
        }
        out.sort_by(f64::total_cmp);
    }
}

/// A convex piece being cut, counter-clockwise; `border[k]`: its edge from point k lies on the
/// extent's side, where a wall stands.
#[derive(Clone)]
struct Piece {
    points: Vec<[f64; 2]>,
    border: Vec<bool>,
}

impl Piece {
    /// The part of the piece where `f(p) >= 0` (`f` affine); the new edge along `f = 0` takes `border`.
    fn cut(&self, f: impl Fn([f64; 2]) -> f64, border: bool) -> Piece {
        let n = self.points.len();
        let mut out = Piece { points: Vec::new(), border: Vec::new() };
        for k in 0..n {
            let (p, q) = (self.points[k], self.points[(k + 1) % n]);
            let (fp, fq) = (f(p), f(q));
            if fp >= 0.0 {
                out.points.push(p);
                out.border.push(self.border[k]);
            }
            if (fp >= 0.0) != (fq >= 0.0) {
                let t = fp / (fp - fq);
                out.points.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
                // Entering keeps the edge's own side; leaving runs along the cut.
                out.border.push(if fp >= 0.0 { border } else { self.border[k] });
            }
        }
        out
    }

    fn centroid(&self) -> [f64; 2] {
        let n = self.points.len() as f64;
        let s = self.points.iter().fold([0.0, 0.0], |s, p| [s[0] + p[0], s[1] + p[1]]);
        [s[0] / n, s[1] / n]
    }

    /// The point at perimeter parameter `t` (edge `floor(t)`, then the fraction along it).
    fn at(&self, t: f64) -> [f64; 2] {
        let n = self.points.len();
        let k = (t.floor() as usize) % n;
        let f = t - t.floor();
        let (p, q) = (self.points[k], self.points[(k + 1) % n]);
        [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])]
    }

    /// The perimeter parameter of `p`, on edge `k`.
    fn parameter(&self, k: usize, p: [f64; 2]) -> f64 {
        let n = self.points.len();
        let (a, b) = (self.points[k], self.points[(k + 1) % n]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let len2 = d[0] * d[0] + d[1] * d[1];
        let f = if len2 > 0.0 { (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
        // Never quite the next vertex: its parameter belongs to the next edge.
        k as f64 + f.min(1.0 - 1e-12)
    }

    /// The part of `a`–`b` inside the piece: its ends' parameters along the segment, each with the
    /// piece's edge it crosses there (none for an end inside).
    fn clip(&self, a: [f64; 2], b: [f64; 2]) -> Option<((f64, Option<usize>), (f64, Option<usize>))> {
        let n = self.points.len();
        let (mut t0, mut t1) = ((0.0, None), (1.0, None));
        for k in 0..n {
            let (p, q) = (self.points[k], self.points[(k + 1) % n]);
            let side = |s: [f64; 2]| (q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0]);
            let (fa, fb) = (side(a), side(b));
            if fa < 0.0 && fb < 0.0 {
                return None;
            }
            if fa < 0.0 {
                let t = fa / (fa - fb);
                if t > t0.0 {
                    t0 = (t, Some(k));
                }
            } else if fb < 0.0 {
                let t = fa / (fa - fb);
                if t < t1.0 {
                    t1 = (t, Some(k));
                }
            }
        }
        (t1.0 - t0.0 > 1e-12).then_some((t0, t1))
    }
}

/// A run of a ring through a piece: its points, and the perimeter parameters of its ends when they
/// lie on the piece's edge (both or neither: a ring wholly inside the piece is a loop).
struct Chain {
    points: Vec<[f64; 2]>,
    ends: Option<[f64; 2]>,
}

/// A polygon of the region inside one plane of the surface, counter-clockwise, with whether a wall
/// stands on its edge from each point.
type Polygon = (Vec<[f64; 2]>, Vec<bool>);

/// The edge mesh and the cells' mask of a `size[0]` × `size[1]` grid cut by `outline`.
pub(super) fn build(outline: &TerrainOutline, size: [u32; 2]) -> Mesh {
    let region = Region::new(outline);
    let [lo, hi] = region.extent;
    let mut vertices = Vec::new();
    let (cells_x, cells_y) = (size[0].saturating_sub(1) as usize, size[1].saturating_sub(1) as usize);
    let mut mask = vec![CELL_OUTSIDE; cells_x * cells_y];
    if !(lo[0] < hi[0] && lo[1] < hi[1]) || lo.iter().chain(&hi).any(|v| !v.is_finite()) {
        return Mesh { vertices, mask };
    }
    // The cells on the edge: those the rings cross, and those the extent's sides cross.
    let (i0, i1) = (lo[0].floor() as i64, hi[0].ceil() as i64 - 1);
    let (j0, j1) = (lo[1].floor() as i64, hi[1].ceil() as i64 - 1);
    let mut edge: Vec<(i64, i64)> = region.cells.keys().copied().filter(|(i, j)| (i0..=i1).contains(i) && (j0..=j1).contains(j)).collect();
    let whole_in_extent = |i: i64, j: i64| i as f64 >= lo[0] && (i + 1) as f64 <= hi[0] && j as f64 >= lo[1] && (j + 1) as f64 <= hi[1];
    for i in i0..=i1 {
        for j in [j0, j0 + 1, j1 - 1, j1] {
            if (j0..=j1).contains(&j) && !whole_in_extent(i, j) && !region.cells.contains_key(&(i, j)) {
                edge.push((i, j));
            }
        }
    }
    for j in j0..=j1 {
        for i in [i0, i0 + 1, i1 - 1, i1] {
            if (i0..=i1).contains(&i) && !whole_in_extent(i, j) && !region.cells.contains_key(&(i, j)) {
                edge.push((i, j));
            }
        }
    }
    edge.sort_unstable();
    edge.dedup();

    // The grid's other cells are whole inside or outside: their centres tell.
    let mut crossings = Vec::new();
    for j in 0..cells_y {
        let y = j as f64 + 0.5;
        region.crossings(y, &mut crossings);
        let row = &mut mask[j * cells_x..(j + 1) * cells_x];
        if region.ringed {
            // Runs between crossings, for long rows.
            for [x0, x1] in crossings.as_chunks::<2>().0 {
                let first = (x0 - 0.5).ceil().max(0.0) as usize;
                let end = ((x1 - 0.5).ceil().max(0.0) as usize).min(cells_x);
                for (i, cell) in row.iter_mut().enumerate().take(end).skip(first) {
                    if whole_in_extent(i as i64, j as i64) {
                        *cell = CELL_WHOLE;
                    }
                }
            }
        } else {
            for (i, cell) in row.iter_mut().enumerate() {
                if whole_in_extent(i as i64, j as i64) {
                    *cell = CELL_WHOLE;
                }
            }
        }
    }

    for &(i, j) in &edge {
        if (0..cells_x as i64).contains(&i) && (0..cells_y as i64).contains(&j) {
            mask[j as usize * cells_x + i as usize] = CELL_EDGE;
        }
        let (x, y) = (i as f64, j as f64);
        let edges = region.cells.get(&(i, j)).map(Vec::as_slice).unwrap_or(&[]);
        for triangle in [[[x, y], [x + 1.0, y], [x + 1.0, y + 1.0]], [[x, y], [x + 1.0, y + 1.0], [x, y + 1.0]]] {
            let piece = Piece { points: triangle.to_vec(), border: vec![false; 3] };
            // Inside the extent; its sides carry walls.
            let piece = piece.cut(|p| p[0] - lo[0], true).cut(|p| hi[0] - p[0], true).cut(|p| p[1] - lo[1], true).cut(|p| hi[1] - p[1], true);
            if piece.points.len() < 3 {
                continue;
            }
            let mut polygons = Vec::new();
            cut(&region, &piece, edges, MAX_SPLITS, &mut polygons);
            for polygon in &polygons {
                emit(polygon, &mut vertices);
            }
        }
    }
    Mesh { vertices, mask }
}

/// The polygons of the region inside the convex `piece`, which `edges` may cross.
fn cut(region: &Region, piece: &Piece, edges: &[usize], splits: u32, out: &mut Vec<Polygon>) {
    let n = piece.points.len();
    if n < 3 {
        return;
    }
    // The rings' parts inside the piece, by their place in their ring.
    struct Part {
        ring: usize,
        index: usize,
        a: [f64; 2],
        b: [f64; 2],
        enters: Option<f64>,
        leaves: Option<f64>,
    }
    let mut parts: Vec<Part> = Vec::new();
    for &k in edges {
        let e = region.edges[k];
        let Some(((t0, k0), (t1, k1))) = piece.clip(e.a, e.b) else { continue };
        let at = |t: f64| [e.a[0] + t * (e.b[0] - e.a[0]), e.a[1] + t * (e.b[1] - e.a[1])];
        let (a, b) = (at(t0), at(t1));
        parts.push(Part { ring: e.ring, index: e.index, a, b, enters: k0.map(|k| piece.parameter(k, a)), leaves: k1.map(|k| piece.parameter(k, b)) });
    }
    if parts.is_empty() {
        if region.inside(piece.centroid()) {
            out.push((piece.points.clone(), piece.border.clone()));
        }
        return;
    }
    // Join the parts into chains: a part that ends inside goes on with the next edge of its ring.
    let by_place: HashMap<(usize, usize), usize> = parts.iter().enumerate().map(|(k, p)| ((p.ring, p.index), k)).collect();
    let next = |k: usize| {
        let p = &parts[k];
        by_place.get(&(p.ring, (p.index + 1) % region.ring_lengths[p.ring])).copied()
    };
    let mut used = vec![false; parts.len()];
    let mut chains = Vec::new();
    for start in 0..parts.len() {
        if parts[start].enters.is_none() {
            continue;
        }
        let mut points = vec![parts[start].a];
        let mut k = start;
        loop {
            used[k] = true;
            points.push(parts[k].b);
            if let Some(leaves) = parts[k].leaves {
                chains.push(Chain { points, ends: Some([parts[start].enters.unwrap_or(0.0), leaves]) });
                break;
            }
            match next(k) {
                Some(n) if !used[n] => k = n,
                // A broken run (rounding): it ends here.
                _ => break,
            }
        }
    }
    // What is left are rings wholly inside the piece: halve the piece through one to open it.
    if let Some(loop_start) = (0..parts.len()).find(|k| !used[*k]) {
        let mut sum = [0.0, 0.0];
        let mut count = 0.0;
        let mut k = loop_start;
        while !used[k] {
            used[k] = true;
            sum = [sum[0] + parts[k].a[0], sum[1] + parts[k].a[1]];
            count += 1.0;
            match next(k) {
                Some(n) => k = n,
                None => break,
            }
        }
        if splits > 0 {
            let c = sum[0] / count;
            cut(region, &piece.cut(|p| c - p[0], false), edges, splits - 1, out);
            cut(region, &piece.cut(|p| p[0] - c, false), edges, splits - 1, out);
            return;
        }
    }
    let chains: Vec<Chain> = chains.into_iter().filter(|c| c.ends.is_some()).collect();
    if chains.is_empty() {
        if region.inside(piece.centroid()) {
            out.push((piece.points.clone(), piece.border.clone()));
        }
        return;
    }
    // The chains' ends around the perimeter: the arcs between them are in and out by turns.
    let mut ends: Vec<(f64, usize, bool)> = Vec::new();
    for (c, chain) in chains.iter().enumerate() {
        let [s, e] = chain.ends.unwrap_or([0.0, 0.0]);
        ends.push((s, c, true));
        ends.push((e, c, false));
    }
    ends.sort_by(|a, b| a.0.total_cmp(&b.0));
    let m = ends.len();
    let place: HashMap<(usize, bool), usize> = ends.iter().enumerate().map(|(k, e)| ((e.1, e.2), k)).collect();
    let span = |from: f64, to: f64| (to - from).rem_euclid(n as f64);
    let first_inside = {
        let (from, to) = (ends[0].0, ends[1 % m].0);
        let mid = piece.at(from + 0.5 * span(from, to));
        let c = piece.centroid();
        region.inside([mid[0] + 1e-6 * (c[0] - mid[0]), mid[1] + 1e-6 * (c[1] - mid[1])])
    };
    let mut done = vec![false; m];
    for first in 0..m {
        if done[first] || (first % 2 == 0) != first_inside {
            continue;
        }
        let mut points = Vec::new();
        let mut border = Vec::new();
        let mut arc = first;
        for _ in 0..=m {
            if done[arc] {
                break;
            }
            done[arc] = true;
            // Along the perimeter, from this end to the next.
            let (from, to) = (ends[arc].0, ends[(arc + 1) % m].0);
            let length = span(from, to);
            points.push(piece.at(from));
            border.push(piece.border[from.floor() as usize % n]);
            let mut v = from.floor() + 1.0;
            while v - from < length {
                let k = v as usize % n;
                points.push(piece.points[k]);
                border.push(piece.border[k]);
                v += 1.0;
            }
            // Then along the chain met there, to its other end.
            let (_, chain, is_start) = ends[(arc + 1) % m];
            let run = &chains[chain].points;
            let run: Vec<[f64; 2]> = if is_start { run.clone() } else { run.iter().rev().copied().collect() };
            for p in &run[..run.len() - 1] {
                points.push(*p);
                border.push(true);
            }
            arc = place[&(chain, !is_start)];
        }
        out.push((points, border));
    }
}

/// The triangles of `polygon`'s top and bottom, and its walls.
fn emit((points, border): &Polygon, out: &mut Vec<Vertex>) {
    let v = |p: [f64; 2], n: [f64; 2], kind| Vertex { p: [p[0] as f32, p[1] as f32], n: [n[0] as f32, n[1] as f32], kind };
    for [a, b, c] in triangulate(points) {
        for kind in [KIND_TOP, KIND_BOTTOM] {
            out.extend([v(a, [0.0; 2], kind), v(b, [0.0; 2], kind), v(c, [0.0; 2], kind)]);
        }
    }
    let n = points.len();
    for k in 0..n {
        if !border[k] {
            continue;
        }
        let (p, q) = (points[k], points[(k + 1) % n]);
        let d = [q[0] - p[0], q[1] - p[1]];
        let length = d[0].hypot(d[1]);
        if length <= 0.0 {
            continue;
        }
        // The region is on the left: outward is to the right.
        let normal = [d[1] / length, -d[0] / length];
        out.extend([
            v(p, normal, KIND_WALL_TOP),
            v(q, normal, KIND_WALL_TOP),
            v(q, normal, KIND_WALL_FOOT),
            v(p, normal, KIND_WALL_TOP),
            v(q, normal, KIND_WALL_FOOT),
            v(p, normal, KIND_WALL_FOOT),
        ]);
    }
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// The triangles of a simple counter-clockwise polygon, by ear clipping. Points along a straight
/// edge are dropped: the polygon lies on one plane, so no crack opens there.
fn triangulate(points: &[[f64; 2]]) -> Vec<[[f64; 2]; 3]> {
    let mut ring: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for p in points {
        if ring.last().is_none_or(|q: &[f64; 2]| (q[0] - p[0]).abs() + (q[1] - p[1]).abs() > 1e-12) {
            ring.push(*p);
        }
    }
    while ring.len() > 1 && (ring[0][0] - ring[ring.len() - 1][0]).abs() + (ring[0][1] - ring[ring.len() - 1][1]).abs() <= 1e-12 {
        ring.pop();
    }
    let mut out = Vec::new();
    let eps = 1e-14;
    while ring.len() > 3 {
        let n = ring.len();
        let mut clipped = false;
        for k in 0..n {
            let (a, b, c) = (ring[(k + n - 1) % n], ring[k], ring[(k + 1) % n]);
            let turn = cross(a, b, c);
            if turn.abs() <= eps {
                // Straight (or doubling back): b adds nothing.
                ring.remove(k);
                clipped = true;
                break;
            }
            if turn < 0.0 {
                continue;
            }
            let blocked = ring.iter().enumerate().any(|(m, p)| {
                m != (k + n - 1) % n && m != k && m != (k + 1) % n && cross(a, b, *p) >= -eps && cross(b, c, *p) >= -eps && cross(c, a, *p) >= -eps
            });
            if !blocked {
                out.push([a, b, c]);
                ring.remove(k);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Rounding left no ear: a fan closes it.
            for k in 1..ring.len() - 1 {
                out.push([ring[0], ring[k], ring[k + 1]]);
            }
            return out;
        }
    }
    if ring.len() == 3 && cross(ring[0], ring[1], ring[2]).abs() > eps {
        out.push([ring[0], ring[1], ring[2]]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(vertices: &[Vertex], kind: u32) -> f64 {
        vertices
            .chunks_exact(3)
            .filter(|t| t[0].kind == kind)
            .map(|t| {
                let p = |v: &Vertex| [f64::from(v.p[0]), f64::from(v.p[1])];
                cross(p(&t[0]), p(&t[1]), p(&t[2])).abs() / 2.0
            })
            .sum()
    }

    /// The area drawn: the whole cells plus the edge mesh's top.
    fn drawn(mesh: &Mesh) -> f64 {
        mesh.mask.iter().filter(|c| **c == CELL_WHOLE).count() as f64 + area(&mesh.vertices, KIND_TOP)
    }

    fn walls(mesh: &Mesh) -> f64 {
        mesh.vertices
            .chunks_exact(6)
            .filter(|q| q[0].kind == KIND_WALL_TOP)
            .map(|q| f64::from(q[0].p[0] - q[1].p[0]).hypot(f64::from(q[0].p[1] - q[1].p[1])))
            .sum()
    }

    #[test]
    fn an_extent_alone_draws_its_rectangle_with_walls_around() {
        // Grid points 0..4 × 0..3, the extent half a cell beyond them.
        let outline = TerrainOutline { extent: [[-0.5, -0.5], [4.5, 3.5]], rings: Vec::new() };
        let mesh = build(&outline, [5, 4]);
        assert!(mesh.mask.iter().all(|c| *c == CELL_WHOLE));
        assert!((drawn(&mesh) - 5.0 * 4.0).abs() < 1e-6, "{}", drawn(&mesh));
        assert!((area(&mesh.vertices, KIND_BOTTOM) - (20.0 - 12.0)).abs() < 1e-6);
        assert!((walls(&mesh) - 18.0).abs() < 1e-6, "{}", walls(&mesh));
    }

    #[test]
    fn a_ring_keeps_its_inside_and_a_ring_in_it_is_a_hole() {
        let square = |lo: f64, hi: f64| vec![[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
        // Off the grid lines; a hole smaller than a cell across its diagonal, another wholly inside
        // one of its triangles.
        let inner = vec![[5.6, 5.1], [5.8, 5.1], [5.8, 5.3], [5.6, 5.3]];
        let outline = TerrainOutline { extent: [[-0.5, -0.5], [9.5, 9.5]], rings: vec![square(1.3, 7.6), square(4.1, 4.3), inner] };
        let mesh = build(&outline, [10, 10]);
        let expected = 6.3 * 6.3 - 2.0 * 0.2 * 0.2;
        assert!((drawn(&mesh) - expected).abs() < 1e-4, "{} vs {expected}", drawn(&mesh));
        assert!((walls(&mesh) - (4.0 * 6.3 + 8.0 * 0.2)).abs() < 1e-4, "{}", walls(&mesh));
        // Walls face out of the material: the outer ring's left side faces -x, the hole's +x.
        let left = mesh.vertices.iter().find(|v| v.kind == KIND_WALL_TOP && v.n[0].abs() > 0.5 && (v.p[0] - 1.3).abs() < 1e-4).unwrap();
        assert!(left.n[0] < -0.99);
        let hole = mesh.vertices.iter().find(|v| v.kind == KIND_WALL_TOP && v.n[0].abs() > 0.5 && (v.p[0] - 4.1).abs() < 1e-4).unwrap();
        assert!(hole.n[0] > 0.99);
    }

    #[test]
    fn a_ring_crossing_the_extent_is_cut_by_it() {
        // A diamond reaching past the extent's right side.
        let outline = TerrainOutline { extent: [[0.0, 0.0], [6.0, 6.0]], rings: vec![vec![[3.0, 0.5], [7.0, 3.0], [3.0, 5.5], [-1.0, 3.0]]] };
        let mesh = build(&outline, [7, 7]);
        // The diamond's area (20) less its two tips past x = 0 and x = 6: each 1 long, 1.25 wide.
        let expected = 20.0 - 2.0 * 0.625;
        assert!((drawn(&mesh) - expected).abs() < 1e-3, "{} vs {expected}", drawn(&mesh));
    }

    #[test]
    fn a_polygon_with_a_reflex_corner_is_triangulated_whole() {
        let l = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]];
        let triangles = triangulate(&l);
        let total: f64 = triangles.iter().map(|[a, b, c]| cross(*a, *b, *c)).sum::<f64>() / 2.0;
        assert!((total - 3.0).abs() < 1e-12);
        assert!(triangles.iter().all(|[a, b, c]| cross(*a, *b, *c) > 0.0));
    }
}
