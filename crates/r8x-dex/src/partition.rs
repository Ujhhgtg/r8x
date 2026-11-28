//! Multidex partitioner using deterministic Shard-Aware Method Clustering to pack `IrProgram`
//! classes into minimal DEX shards while respecting 65,536 ID limits.

use anyhow::{Result, bail};
use r8x_ir::{
    AnnotationValue, IrClass, IrInsn, IrProgram, RawAnnotation, class_internal_to_descriptor,
    internal_to_descriptor, parse_method_descriptor,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Per-DEX section entry limits (Android DEX `039` caps 16-bit table indices at 65,536).
#[derive(Clone, Copy, Debug)]
pub struct PartitionLimits {
    pub max_types: usize,
    pub max_fields: usize,
    pub max_methods: usize,
    pub max_protos: usize,
}

impl Default for PartitionLimits {
    fn default() -> Self {
        Self {
            max_types: 65_536,
            max_fields: 65_536,
            max_methods: 65_536,
            max_protos: 65_536,
        }
    }
}

/// Cap inverted-index neighbor propagation on ubiquitous stdlib IDs to keep clustering O(N).
const MAX_INVERTED_FANOUT: usize = 64;

#[derive(Default)]
struct ClassFootprint<'a> {
    types: FxHashSet<Cow<'a, str>>,
    protos: FxHashSet<&'a str>,
    fields: FxHashSet<(&'a str, &'a str, &'a str)>,
    methods: FxHashSet<(&'a str, &'a str, &'a str)>,
}

struct IndexedFootprint<'a> {
    orig_idx: usize,
    pkg: &'a str,
    outer_root: &'a str,
    pkg_id: Option<usize>,
    types: Vec<u32>,
    protos: Vec<u32>,
    fields: Vec<u32>,
    methods: Vec<u32>,
    edge_weight_sum: u32,
}

struct BitSet {
    words: Vec<u64>,
    count: usize,
}

impl BitSet {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            count: 0,
        }
    }

    #[inline]
    fn contains(&self, idx: u32) -> bool {
        let i = idx as usize;
        ((self.words[i >> 6] >> (i & 63)) & 1) != 0
    }

    #[inline]
    fn insert(&mut self, idx: u32) -> bool {
        let i = idx as usize;
        let mask = 1u64 << (i & 63);
        let word = &mut self.words[i >> 6];
        if (*word & mask) != 0 {
            return false;
        }
        *word |= mask;
        self.count += 1;
        true
    }

    #[inline]
    fn count_missing(&self, ids: &[u32], budget: usize) -> Option<usize> {
        let mut missing = 0usize;
        for &id in ids {
            if !self.contains(id) {
                missing += 1;
                if missing > budget {
                    return None;
                }
            }
        }
        Some(missing)
    }
}

struct BitShard<'a> {
    classes: Vec<&'a IrClass>,
    types: BitSet,
    protos: BitSet,
    fields: BitSet,
    methods: BitSet,
}

impl<'a> BitShard<'a> {
    fn new(n_types: usize, n_protos: usize, n_fields: usize, n_methods: usize) -> Self {
        Self {
            classes: Vec::new(),
            types: BitSet::new(n_types),
            protos: BitSet::new(n_protos),
            fields: BitSet::new(n_fields),
            methods: BitSet::new(n_methods),
        }
    }

    #[inline]
    fn fits(&self, fp: &IndexedFootprint<'_>, limits: PartitionLimits) -> bool {
        if self.methods.count + fp.methods.len() > limits.max_methods {
            let budget = limits.max_methods.saturating_sub(self.methods.count);
            if self.methods.count_missing(&fp.methods, budget).is_none() {
                return false;
            }
        }
        if self.types.count + fp.types.len() > limits.max_types {
            let budget = limits.max_types.saturating_sub(self.types.count);
            if self.types.count_missing(&fp.types, budget).is_none() {
                return false;
            }
        }
        if self.fields.count + fp.fields.len() > limits.max_fields {
            let budget = limits.max_fields.saturating_sub(self.fields.count);
            if self.fields.count_missing(&fp.fields, budget).is_none() {
                return false;
            }
        }
        if self.protos.count + fp.protos.len() > limits.max_protos {
            let budget = limits.max_protos.saturating_sub(self.protos.count);
            if self.protos.count_missing(&fp.protos, budget).is_none() {
                return false;
            }
        }
        true
    }

    #[inline]
    fn has_significant_headroom(&self, limits: PartitionLimits) -> bool {
        self.methods.count * 100 < limits.max_methods * 98
            && self.types.count * 100 < limits.max_types * 98
            && self.fields.count * 100 < limits.max_fields * 98
            && self.protos.count * 100 < limits.max_protos * 98
    }

    fn add(
        &mut self,
        cls: &'a IrClass,
        fp: &IndexedFootprint<'_>,
        new_methods_out: &mut Vec<u32>,
        new_fields_out: &mut Vec<u32>,
    ) {
        self.classes.push(cls);
        for &id in &fp.types {
            self.types.insert(id);
        }
        for &id in &fp.protos {
            self.protos.insert(id);
        }
        new_fields_out.clear();
        for &id in &fp.fields {
            if self.fields.insert(id) {
                new_fields_out.push(id);
            }
        }
        new_methods_out.clear();
        for &id in &fp.methods {
            if self.methods.insert(id) {
                new_methods_out.push(id);
            }
        }
    }
}

struct StrInterner<'a, T: Eq + std::hash::Hash> {
    map: FxHashMap<T, u32>,
    next: u32,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a, T: Eq + std::hash::Hash> StrInterner<'a, T> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            map: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            next: 0,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    fn intern(&mut self, val: T) -> u32 {
        if let Some(&id) = self.map.get(&val) {
            id
        } else {
            let id = self.next;
            self.next += 1;
            self.map.insert(val, id);
            id
        }
    }
}

#[derive(Clone, Copy)]
struct ClusterState<'cls, 's> {
    classes: &'cls [IrClass],
    fps: &'s [IndexedFootprint<'cls>],
    method_users: &'s [Vec<usize>],
    field_users: &'s [Vec<usize>],
    adj: &'s [Vec<(usize, u32)>],
    limits: PartitionLimits,
}

/// Partition `program` classes deterministically into 1 or more DEX shards within `limits`.
pub fn partition_program<'a>(
    program: &'a IrProgram,
    limits: PartitionLimits,
) -> Result<Vec<Vec<&'a IrClass>>> {
    let n = program.classes.len();
    if n == 0 {
        return Ok(vec![Vec::new()]);
    }

    let footprints: Vec<ClassFootprint<'a>> = program
        .classes
        .par_iter()
        .map(collect_class_footprint)
        .collect();

    // Canonical deterministic ordering independent of input slice order.
    let mut canon_order: Vec<usize> = (0..n).collect();
    canon_order.sort_unstable_by(|&a, &b| program.classes[a].name.cmp(&program.classes[b].name));

    for &orig_idx in &canon_order {
        let fp = &footprints[orig_idx];
        let cls = &program.classes[orig_idx];
        if fp.types.len() > limits.max_types
            || fp.fields.len() > limits.max_fields
            || fp.methods.len() > limits.max_methods
            || fp.protos.len() > limits.max_protos
        {
            bail!(
                "single class {} exceeds DEX limits (types={}, fields={}, methods={}, protos={})",
                cls.name,
                fp.types.len(),
                fp.fields.len(),
                fp.methods.len(),
                fp.protos.len()
            );
        }
    }

    // Intern all distinct IDs across the program in canonical order.
    let mut type_intern = StrInterner::with_capacity(n * 4);
    let mut proto_intern = StrInterner::with_capacity(n * 4);
    let mut field_intern = StrInterner::with_capacity(n * 4);
    let mut method_intern = StrInterner::with_capacity(n * 8);

    let mut name_to_canon: FxHashMap<&'a str, usize> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (ci, &orig_idx) in canon_order.iter().enumerate() {
        name_to_canon.insert(program.classes[orig_idx].name.as_str(), ci);
    }

    let mut fps: Vec<IndexedFootprint<'a>> = Vec::with_capacity(n);
    for (ci, &orig_idx) in canon_order.iter().enumerate() {
        let _ = ci;
        let cls = &program.classes[orig_idx];
        let raw = &footprints[orig_idx];

        let mut types: Vec<u32> = raw
            .types
            .iter()
            .map(|t| type_intern.intern(t.clone()))
            .collect();
        types.sort_unstable();
        types.dedup();

        let mut protos: Vec<u32> = raw.protos.iter().map(|&p| proto_intern.intern(p)).collect();
        protos.sort_unstable();
        protos.dedup();

        let mut fields: Vec<u32> = raw.fields.iter().map(|&f| field_intern.intern(f)).collect();
        fields.sort_unstable();
        fields.dedup();

        let mut methods: Vec<u32> = raw
            .methods
            .iter()
            .map(|&m| method_intern.intern(m))
            .collect();
        methods.sort_unstable();
        methods.dedup();

        let pkg = package_of(&cls.name);
        let outer_root = cls.name.split_once('$').map_or(cls.name.as_str(), |(r, _)| r);
        fps.push(IndexedFootprint {
            orig_idx,
            pkg,
            outer_root,
            pkg_id: None,
            types,
            protos,
            fields,
            methods,
            edge_weight_sum: 0,
        });
    }

    let n_types = type_intern.next as usize;
    let n_protos = proto_intern.next as usize;
    let n_fields = field_intern.next as usize;
    let n_methods = method_intern.next as usize;

    // Single-DEX fast path: skip graph construction when everything already fits in one shard.
    if n_types <= limits.max_types
        && n_fields <= limits.max_fields
        && n_methods <= limits.max_methods
        && n_protos <= limits.max_protos
    {
        return Ok(vec![program.classes.iter().collect()]);
    }

    // Build bounded inverted indices from methods/fields -> canonical class indices.
    let mut method_users: Vec<Vec<usize>> = vec![Vec::new(); n_methods];
    let mut field_users: Vec<Vec<usize>> = vec![Vec::new(); n_fields];
    for (ci, fp) in fps.iter().enumerate() {
        for &mid in &fp.methods {
            method_users[mid as usize].push(ci);
        }
        for &fid in &fp.fields {
            field_users[fid as usize].push(ci);
        }
    }

    // Build undirected weighted program affinity graph (inheritance, outer/inner, calls, fields, types).
    let mut raw_edges: Vec<FxHashMap<usize, u32>> = vec![FxHashMap::default(); n];
    let add_edge = |edges: &mut [FxHashMap<usize, u32>], a: usize, b: usize, w: u32| {
        if a != b {
            *edges[a].entry(b).or_insert(0) += w;
            *edges[b].entry(a).or_insert(0) += w;
        }
    };

    let mut outer_groups: FxHashMap<&'a str, Vec<usize>> = FxHashMap::default();
    for (ci, &orig_idx) in canon_order.iter().enumerate() {
        let cls = &program.classes[orig_idx];
        let raw = &footprints[orig_idx];
        outer_groups.entry(fps[ci].outer_root).or_default().push(ci);

        if let Some(sup) = &cls.super_name
            && let Some(&si) = name_to_canon.get(sup.as_str())
        {
            add_edge(&mut raw_edges, ci, si, 6);
        }
        for iface in &cls.interfaces {
            if let Some(&ii) = name_to_canon.get(iface.as_str()) {
                add_edge(&mut raw_edges, ci, ii, 6);
            }
        }
        for &(owner, _, _) in &raw.methods {
            if let Some(&oi) = name_to_canon.get(owner) {
                add_edge(&mut raw_edges, ci, oi, 4);
            }
        }
        for &(owner, _, _) in &raw.fields {
            if let Some(&oi) = name_to_canon.get(owner) {
                add_edge(&mut raw_edges, ci, oi, 3);
            }
        }
        for t in &raw.types {
            let internal = descriptor_to_internal(t.trim_start_matches('['));
            if let Some(&ti) = name_to_canon.get(internal) {
                add_edge(&mut raw_edges, ci, ti, 2);
            }
        }
    }

    for group in outer_groups.values() {
        if group.len() > 1 {
            let root = group[0];
            for k in 1..group.len() {
                add_edge(&mut raw_edges, root, group[k], 6);
                if k > 1 {
                    add_edge(&mut raw_edges, group[k - 1], group[k], 6);
                }
            }
        }
    }

    let mut adj: Vec<Vec<(usize, u32)>> = Vec::with_capacity(n);
    for (ci, map) in raw_edges.into_iter().enumerate() {
        let mut list: Vec<(usize, u32)> = map.into_iter().collect();
        list.sort_unstable_by_key(|&(nbr, _)| nbr);
        let sum: u32 = list.iter().map(|&(_, w)| w).sum();
        fps[ci].edge_weight_sum = sum;
        adj.push(list);
    }

    // Group non-empty packages and root package for coherent deterministic seeding.
    let mut non_empty_pkg_map: FxHashMap<&'a str, Vec<usize>> = FxHashMap::default();
    let mut root_pkg_members: Vec<usize> = Vec::new();
    for (ci, fp) in fps.iter().enumerate() {
        if fp.pkg.is_empty() {
            root_pkg_members.push(ci);
        } else {
            non_empty_pkg_map.entry(fp.pkg).or_default().push(ci);
        }
    }
    let mut pkg_groups: Vec<(&'a str, Vec<usize>)> = non_empty_pkg_map.into_iter().collect();
    pkg_groups.sort_unstable_by(|a, b| Reverse(a.1.len()).cmp(&Reverse(b.1.len())).then_with(|| a.0.cmp(b.0)));
    for (pi, (_, members)) in pkg_groups.iter().enumerate() {
        for &ci in members {
            fps[ci].pkg_id = Some(pi);
        }
    }
    root_pkg_members.sort_unstable_by(|&a, &b| {
        Reverse(fps[a].edge_weight_sum + fps[a].methods.len() as u32)
            .cmp(&Reverse(fps[b].edge_weight_sum + fps[b].methods.len() as u32))
            .then_with(|| a.cmp(&b))
    });

    let mut by_small_methods: Vec<usize> = (0..n).collect();
    by_small_methods.sort_unstable_by_key(|&ci| (fps[ci].methods.len(), ci));

    let state = ClusterState {
        classes: &program.classes,
        fps: &fps,
        method_users: &method_users,
        field_users: &field_users,
        adj: &adj,
        limits,
    };

    cluster_into_shards(
        state,
        &pkg_groups,
        &root_pkg_members,
        &by_small_methods,
        n_types,
        n_protos,
        n_fields,
        n_methods,
    )
}

#[allow(clippy::too_many_arguments)]
fn cluster_into_shards<'cls, 's>(
    st: ClusterState<'cls, 's>,
    pkg_groups: &[(&'cls str, Vec<usize>)],
    root_pkg_members: &[usize],
    by_small_methods: &[usize],
    n_types: usize,
    n_protos: usize,
    n_fields: usize,
    n_methods: usize,
) -> Result<Vec<Vec<&'cls IrClass>>> {
    let n = st.fps.len();
    let mut assigned = vec![false; n];
    let mut remaining = n;
    let mut pkg_remaining: Vec<usize> = pkg_groups.iter().map(|(_, m)| m.len()).collect();
    let mut pkg_rank_order: Vec<usize> = (0..pkg_groups.len()).collect();

    let mut shared_methods = vec![0u32; n];
    let mut shared_fields = vec![0u32; n];
    let mut edge_affinity = vec![0u32; n];
    let mut latest_score = vec![0u64; n];
    let mut failed_in_shard = vec![false; n];
    let mut active_pkgs: Vec<usize> = Vec::new();
    let mut active_pkg_seen = vec![false; pkg_groups.len()];
    let mut active_outers: FxHashSet<&'cls str> = FxHashSet::default();
    let mut touched_gen = vec![0u32; n];
    let mut cur_gen = 0u32;
    let mut touched = Vec::with_capacity(256);
    let mut new_methods = Vec::with_capacity(128);
    let mut new_fields = Vec::with_capacity(64);

    let mut shards: Vec<Vec<&'cls IrClass>> = Vec::new();

    while remaining > 0 {
        let mut shard = BitShard::new(n_types, n_protos, n_fields, n_methods);
        shared_methods.fill(0);
        shared_fields.fill(0);
        edge_affinity.fill(0);
        latest_score.fill(0);
        failed_in_shard.fill(false);
        active_pkgs.clear();
        active_pkg_seen.fill(false);
        active_outers.clear();

        pkg_rank_order.sort_unstable_by(|&a, &b| {
            Reverse(pkg_remaining[a])
                .cmp(&Reverse(pkg_remaining[b]))
                .then_with(|| pkg_groups[a].0.cmp(pkg_groups[b].0))
        });

        let mut heap: BinaryHeap<(u64, Reverse<usize>)> = BinaryHeap::new();

        let seed = pick_seed(
            &st,
            &shard,
            &assigned,
            &failed_in_shard,
            &active_pkgs,
            &pkg_rank_order,
            &pkg_remaining,
            pkg_groups,
            root_pkg_members,
        )
        .expect("at least one remaining class must fit in an empty shard");

        assign_to_shard(
            seed,
            &st,
            &mut shard,
            &mut assigned,
            &mut remaining,
            &mut pkg_remaining,
            &mut active_pkgs,
            &mut active_pkg_seen,
            &mut active_outers,
            &mut failed_in_shard,
            &mut shared_methods,
            &mut shared_fields,
            &mut edge_affinity,
            &mut latest_score,
            &mut touched_gen,
            &mut cur_gen,
            &mut touched,
            &mut new_methods,
            &mut new_fields,
            &mut heap,
        );

        while remaining > 0 {
            if let Some((pushed_score, Reverse(u))) = heap.pop() {
                if assigned[u] || failed_in_shard[u] || pushed_score != latest_score[u] {
                    continue;
                }
                if shard.fits(&st.fps[u], st.limits) {
                    assign_to_shard(
                        u,
                        &st,
                        &mut shard,
                        &mut assigned,
                        &mut remaining,
                        &mut pkg_remaining,
                        &mut active_pkgs,
                        &mut active_pkg_seen,
                        &mut active_outers,
                        &mut failed_in_shard,
                        &mut shared_methods,
                        &mut shared_fields,
                        &mut edge_affinity,
                        &mut latest_score,
                        &mut touched_gen,
                        &mut cur_gen,
                        &mut touched,
                        &mut new_methods,
                        &mut new_fields,
                        &mut heap,
                    );
                } else {
                    failed_in_shard[u] = true;
                }
                continue;
            }

            // Frontier exhausted: if substantial headroom remains, seed another connected family in same shard.
            if shard.has_significant_headroom(st.limits) {
                pkg_rank_order.sort_unstable_by(|&a, &b| {
                    Reverse(pkg_remaining[a])
                        .cmp(&Reverse(pkg_remaining[b]))
                        .then_with(|| pkg_groups[a].0.cmp(pkg_groups[b].0))
                });
                if let Some(next_seed) = pick_seed(
                    &st,
                    &shard,
                    &assigned,
                    &failed_in_shard,
                    &active_pkgs,
                    &pkg_rank_order,
                    &pkg_remaining,
                    pkg_groups,
                    root_pkg_members,
                ) {
                    assign_to_shard(
                        next_seed,
                        &st,
                        &mut shard,
                        &mut assigned,
                        &mut remaining,
                        &mut pkg_remaining,
                        &mut active_pkgs,
                        &mut active_pkg_seen,
                        &mut active_outers,
                        &mut failed_in_shard,
                        &mut shared_methods,
                        &mut shared_fields,
                        &mut edge_affinity,
                        &mut latest_score,
                        &mut touched_gen,
                        &mut cur_gen,
                        &mut touched,
                        &mut new_methods,
                        &mut new_fields,
                        &mut heap,
                    );
                    continue;
                }
            }

            // Near capacity or no whole-seed fits: bounded deterministic top-off pass on small candidates.
            let mut topped_off = false;
            let mut checked = 0usize;
            for &u in by_small_methods {
                if assigned[u] || failed_in_shard[u] {
                    continue;
                }
                checked += 1;
                if shard.fits(&st.fps[u], st.limits) {
                    assign_to_shard(
                        u,
                        &st,
                        &mut shard,
                        &mut assigned,
                        &mut remaining,
                        &mut pkg_remaining,
                        &mut active_pkgs,
                        &mut active_pkg_seen,
                        &mut active_outers,
                        &mut failed_in_shard,
                        &mut shared_methods,
                        &mut shared_fields,
                        &mut edge_affinity,
                        &mut latest_score,
                        &mut touched_gen,
                        &mut cur_gen,
                        &mut touched,
                        &mut new_methods,
                        &mut new_fields,
                        &mut heap,
                    );
                    topped_off = true;
                    break;
                } else {
                    failed_in_shard[u] = true;
                }
                if checked >= 1024 {
                    break;
                }
            }
            if !topped_off {
                break;
            }
        }

        shards.push(shard.classes);
    }

    Ok(shards)
}

#[allow(clippy::too_many_arguments)]
fn pick_seed(
    st: &ClusterState<'_, '_>,
    shard: &BitShard<'_>,
    assigned: &[bool],
    failed_in_shard: &[bool],
    active_pkgs: &[usize],
    pkg_rank_order: &[usize],
    pkg_remaining: &[usize],
    pkg_groups: &[(&str, Vec<usize>)],
    root_pkg_members: &[usize],
) -> Option<usize> {
    // 1. Prefer finishing packages already represented in the current shard.
    for &pi in active_pkgs {
        if pkg_remaining[pi] == 0 {
            continue;
        }
        for &ci in &pkg_groups[pi].1 {
            if !assigned[ci] && !failed_in_shard[ci] && shard.fits(&st.fps[ci], st.limits) {
                return Some(ci);
            }
        }
    }
    // 2. Otherwise pick the first fitting class in the largest remaining non-empty package.
    for &pi in pkg_rank_order {
        if pkg_remaining[pi] == 0 {
            break;
        }
        for &ci in &pkg_groups[pi].1 {
            if !assigned[ci] && !failed_in_shard[ci] && shard.fits(&st.fps[ci], st.limits) {
                return Some(ci);
            }
        }
    }
    // 3. Fallback to root package ("") ordered by connectivity + footprint.
    for &ci in root_pkg_members {
        if !assigned[ci] && !failed_in_shard[ci] && shard.fits(&st.fps[ci], st.limits) {
            return Some(ci);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn assign_to_shard<'cls, 's>(
    ci: usize,
    st: &ClusterState<'cls, 's>,
    shard: &mut BitShard<'cls>,
    assigned: &mut [bool],
    remaining: &mut usize,
    pkg_remaining: &mut [usize],
    active_pkgs: &mut Vec<usize>,
    active_pkg_seen: &mut [bool],
    active_outers: &mut FxHashSet<&'cls str>,
    failed_in_shard: &mut [bool],
    shared_methods: &mut [u32],
    shared_fields: &mut [u32],
    edge_affinity: &mut [u32],
    latest_score: &mut [u64],
    touched_gen: &mut [u32],
    cur_gen: &mut u32,
    touched: &mut Vec<usize>,
    new_methods: &mut Vec<u32>,
    new_fields: &mut Vec<u32>,
    heap: &mut BinaryHeap<(u64, Reverse<usize>)>,
) {
    let fp = &st.fps[ci];
    assigned[ci] = true;
    *remaining -= 1;
    if let Some(pi) = fp.pkg_id {
        pkg_remaining[pi] -= 1;
        if !active_pkg_seen[pi] {
            active_pkg_seen[pi] = true;
            active_pkgs.push(pi);
        }
    }
    active_outers.insert(fp.outer_root);

    shard.add(&st.classes[fp.orig_idx], fp, new_methods, new_fields);

    *cur_gen = cur_gen.wrapping_add(1);
    if *cur_gen == 0 {
        touched_gen.fill(0);
        *cur_gen = 1;
    }
    let g = *cur_gen;
    touched.clear();

    let mut mark = |u: usize| {
        if !assigned[u] && !failed_in_shard[u] && touched_gen[u] != g {
            touched_gen[u] = g;
            touched.push(u);
        }
    };

    for &mid in new_methods.iter() {
        let users = &st.method_users[mid as usize];
        if users.len() <= MAX_INVERTED_FANOUT {
            for &u in users {
                if !assigned[u] && !failed_in_shard[u] {
                    shared_methods[u] += 1;
                    mark(u);
                }
            }
        }
    }
    for &fid in new_fields.iter() {
        let users = &st.field_users[fid as usize];
        if users.len() <= MAX_INVERTED_FANOUT {
            for &u in users {
                if !assigned[u] && !failed_in_shard[u] {
                    shared_fields[u] += 1;
                    mark(u);
                }
            }
        }
    }
    for &(nbr, w) in &st.adj[ci] {
        if !assigned[nbr] && !failed_in_shard[nbr] {
            edge_affinity[nbr] += w;
            mark(nbr);
        }
    }

    for &u in touched.iter() {
        let s = compute_score(
            u,
            &st.fps[u],
            shared_methods[u],
            shared_fields[u],
            edge_affinity[u],
            active_outers.contains(st.fps[u].outer_root),
        );
        latest_score[u] = s;
        heap.push((s, Reverse(u)));
    }
}

#[inline]
fn compute_score(
    _u: usize,
    fp: &IndexedFootprint<'_>,
    sm: u32,
    sf: u32,
    ea: u32,
    same_outer: bool,
) -> u64 {
    let same_outer_bonus: u32 = if same_outer { 8 } else { 0 };
    let overlap = sm * 6 + sf * 3 + ea * 4 + same_outer_bonus;
    let est_new_methods = fp.methods.len().saturating_sub(sm as usize) as u64;
    let zero_cost_bonus = if est_new_methods == 0 { 1u64 << 28 } else { 0 };
    zero_cost_bonus + (((overlap as u64) << 10) / (4 + est_new_methods))
}

#[inline]
fn package_of(internal: &str) -> &str {
    internal.rsplit_once('/').map_or("", |(pkg, _)| pkg)
}

fn collect_class_footprint<'a>(cls: &'a IrClass) -> ClassFootprint<'a> {
    let mut fp = ClassFootprint::default();
    fp.types
        .insert(Cow::Owned(class_internal_to_descriptor(&cls.name)));
    if let Some(sup) = &cls.super_name {
        fp.types
            .insert(Cow::Owned(class_internal_to_descriptor(sup)));
    }
    for iface in &cls.interfaces {
        fp.types
            .insert(Cow::Owned(class_internal_to_descriptor(iface)));
    }
    for ann in &cls.annotations {
        record_annotation(&mut fp, ann);
    }

    for f in &cls.fields {
        fp.types.insert(Cow::Borrowed(f.descriptor.as_str()));
        fp.fields
            .insert((cls.name.as_str(), f.name.as_str(), f.descriptor.as_str()));
        for ann in &f.annotations {
            record_annotation(&mut fp, ann);
        }
    }

    for m in &cls.methods {
        record_method_ref(&mut fp, &cls.name, &m.name, &m.descriptor);
        for ann in &m.annotations {
            record_annotation(&mut fp, ann);
        }
        for param_anns in &m.parameter_annotations {
            for ann in param_anns {
                record_annotation(&mut fp, ann);
            }
        }
        for blk in &m.blocks {
            for ch in &blk.catch_handlers {
                if let Some(ct) = &ch.catch_type {
                    fp.types
                        .insert(Cow::Owned(class_internal_to_descriptor(ct)));
                }
            }
            for stmt in &blk.insns {
                match &stmt.insn {
                    IrInsn::ConstClass { descriptor, .. }
                    | IrInsn::NewInstance {
                        class_desc: descriptor,
                        ..
                    }
                    | IrInsn::NewArray {
                        array_desc: descriptor,
                        ..
                    }
                    | IrInsn::CheckCast {
                        type_desc: descriptor,
                        ..
                    }
                    | IrInsn::InstanceOf {
                        type_desc: descriptor,
                        ..
                    } => {
                        fp.types.insert(Cow::Borrowed(descriptor.as_str()));
                    }
                    IrInsn::GetStatic {
                        owner,
                        name,
                        descriptor,
                        ..
                    }
                    | IrInsn::PutStatic {
                        owner,
                        name,
                        descriptor,
                        ..
                    }
                    | IrInsn::GetField {
                        owner,
                        name,
                        descriptor,
                        ..
                    }
                    | IrInsn::PutField {
                        owner,
                        name,
                        descriptor,
                        ..
                    } => {
                        fp.types
                            .insert(Cow::Owned(class_internal_to_descriptor(owner)));
                        fp.types.insert(Cow::Borrowed(descriptor.as_str()));
                        fp.fields
                            .insert((owner.as_str(), name.as_str(), descriptor.as_str()));
                    }
                    IrInsn::ConstMethodType { descriptor, .. } => {
                        if fp.protos.insert(descriptor.as_str())
                            && let Some((params, ret)) = parse_method_descriptor(descriptor)
                        {
                            fp.types.insert(Cow::Borrowed(ret));
                            for p in params {
                                fp.types.insert(Cow::Borrowed(p));
                            }
                        }
                    }
                    IrInsn::ConstMethodHandle { handle, .. } => {
                        use r8x_ir::MethodHandleKind;
                        match handle.kind {
                            MethodHandleKind::GetField
                            | MethodHandleKind::GetStatic
                            | MethodHandleKind::PutField
                            | MethodHandleKind::PutStatic => {
                                fp.types
                                    .insert(Cow::Owned(class_internal_to_descriptor(&handle.owner)));
                                fp.types.insert(Cow::Borrowed(handle.descriptor.as_str()));
                                fp.fields.insert((
                                    handle.owner.as_str(),
                                    handle.name.as_str(),
                                    handle.descriptor.as_str(),
                                ));
                            }
                            _ => {
                                record_method_ref(
                                    &mut fp,
                                    &handle.owner,
                                    &handle.name,
                                    &handle.descriptor,
                                );
                            }
                        }
                    }
                    IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        ..
                    } => {
                        if *kind == r8x_ir::DexInvokeKind::Polymorphic {
                            let erased = r8x_ir::polymorphic_erased_descriptor(owner, name)
                                .unwrap_or(descriptor.as_str());
                            record_method_ref(&mut fp, owner, name, erased);
                            if fp.protos.insert(descriptor.as_str())
                                && let Some((params, ret)) = parse_method_descriptor(descriptor)
                            {
                                fp.types.insert(Cow::Borrowed(ret));
                                for p in params {
                                    fp.types.insert(Cow::Borrowed(p));
                                }
                            }
                        } else {
                            record_method_ref(&mut fp, owner, name, descriptor);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    fp
}

fn record_method_ref<'a>(
    fp: &mut ClassFootprint<'a>,
    owner: &'a str,
    name: &'a str,
    descriptor: &'a str,
) {
    if fp.methods.insert((owner, name, descriptor)) {
        fp.types
            .insert(Cow::Owned(class_internal_to_descriptor(owner)));
        if fp.protos.insert(descriptor)
            && let Some((params, ret)) = parse_method_descriptor(descriptor)
        {
            fp.types.insert(Cow::Borrowed(ret));
            for p in params {
                fp.types.insert(Cow::Borrowed(p));
            }
        }
    }
}

fn descriptor_to_internal(desc: &str) -> &str {
    desc.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc)
}

fn record_annotation<'a>(fp: &mut ClassFootprint<'a>, ann: &'a RawAnnotation) {
    fp.types.insert(Cow::Owned(internal_to_descriptor(&ann.descriptor)));
    for elem in &ann.elements {
        record_annotation_value(fp, &elem.value);
    }
}

fn record_annotation_value<'a>(fp: &mut ClassFootprint<'a>, val: &'a AnnotationValue) {
    match val {
        AnnotationValue::Class(desc) => {
            fp.types.insert(Cow::Owned(internal_to_descriptor(desc)));
        }
        AnnotationValue::Enum {
            type_desc,
            const_name,
        } => {
            fp.types.insert(Cow::Borrowed(type_desc.as_str()));
            let owner_internal = descriptor_to_internal(type_desc);
            fp.fields
                .insert((owner_internal, const_name.as_str(), type_desc.as_str()));
        }
        AnnotationValue::Method {
            owner,
            name,
            descriptor,
        } => {
            record_method_ref(fp, owner, name, descriptor);
        }
        AnnotationValue::Annotation(nested) => record_annotation(fp, nested),
        AnnotationValue::Array(items) => {
            for item in items {
                record_annotation_value(fp, item);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_ir::{
        BasicBlock, BlockId, DexInvokeKind, IrMethod, IrProgram, Stmt, Terminator, ValueId,
    };
    use r8x_symbols::KeepFlags;

    #[test]
    fn splits_classes_exceeding_method_limit_into_multiple_shards() {
        let mut classes = Vec::new();
        for c in 0..3 {
            let mut methods = Vec::new();
            for m in 0..30_000 {
                methods.push(IrMethod {
                    access_flags: 0x0001,
                    name: format!("m{m}"),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                });
            }
            classes.push(IrClass {
                access_flags: 0x0001,
                name: format!("com/example/Big{c}"),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: Vec::new(),
                methods,
            });
        }
        let prog = IrProgram { classes };
        let shards = partition_program(&prog, PartitionLimits::default()).unwrap();
        // 30k + 30k <= 65,536 fits in DEX 1; 3rd class (90k > 65,536) overflows into DEX 2!
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].len(), 2);
        assert_eq!(shards[1].len(), 1);
    }

    #[test]
    fn clusters_shared_method_families_into_fewer_shards_than_linear_greedy() {
        let mk_family_class = |name: &str, pool_owner: &str| {
            let insns: Vec<Stmt> = (0..400)
                .map(|i| Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: None,
                        kind: DexInvokeKind::Static,
                        owner: pool_owner.to_owned(),
                        name: format!("fn{i}"),
                        descriptor: "()V".to_owned(),
                        args: Vec::new(),
                    },
                })
                .collect();
            IrClass {
                access_flags: 0x0001,
                name: name.to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: Vec::new(),
                methods: vec![IrMethod {
                    access_flags: 0x0009,
                    name: "run".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns,
                        terminator: Terminator::Return(None::<ValueId>, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: Vec::new(),
                    ins_size: 0,
                }],
            }
        };

        // Interleave A and B families in different packages so linear packing would need 6 shards.
        let orig_classes = vec![
            mk_family_class("pa/A0", "ext/PoolA"),
            mk_family_class("pb/B0", "ext/PoolB"),
            mk_family_class("pc/A1", "ext/PoolA"),
            mk_family_class("pd/B1", "ext/PoolB"),
            mk_family_class("pe/A2", "ext/PoolA"),
            mk_family_class("pf/B2", "ext/PoolB"),
        ];
        let mut rev_classes = orig_classes.clone();
        rev_classes.reverse();

        let limits = PartitionLimits {
            max_methods: 500,
            ..PartitionLimits::default()
        };

        let prog1 = IrProgram {
            classes: orig_classes,
        };
        let shards1 = partition_program(&prog1, limits).unwrap();
        assert_eq!(shards1.len(), 2);
        let s0: FxHashSet<&str> = shards1[0].iter().map(|c| c.name.as_str()).collect();
        let s1: FxHashSet<&str> = shards1[1].iter().map(|c| c.name.as_str()).collect();
        assert!(
            (s0 == FxHashSet::from_iter(["pa/A0", "pc/A1", "pe/A2"])
                && s1 == FxHashSet::from_iter(["pb/B0", "pd/B1", "pf/B2"]))
                || (s1 == FxHashSet::from_iter(["pa/A0", "pc/A1", "pe/A2"])
                    && s0 == FxHashSet::from_iter(["pb/B0", "pd/B1", "pf/B2"])),
            "unexpected shard clustering: {s0:?} | {s1:?}"
        );

        let prog2 = IrProgram {
            classes: rev_classes,
        };
        let shards2 = partition_program(&prog2, limits).unwrap();
        let names1: Vec<Vec<&str>> = shards1
            .iter()
            .map(|sh| sh.iter().map(|c| c.name.as_str()).collect())
            .collect();
        let names2: Vec<Vec<&str>> = shards2
            .iter()
            .map(|sh| sh.iter().map(|c| c.name.as_str()).collect())
            .collect();
        assert_eq!(names1, names2);
    }
}
