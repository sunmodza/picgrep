use std::collections::BTreeMap;

use picgrep_core::{CostTier, Role};
use picgrep_dsl::{PackageRequirement, ResolvedQuery};
use serde::{Deserialize, Serialize};

/// A single inference stage in a cost-ordered execution plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanStage {
    pub order: usize,
    pub package_id: String,
    pub package_version: String,
    pub role: Role,
    pub cost: CostTier,
    /// Estimated or adaptively measured latency in milliseconds per image.
    pub est_ms: f32,
    /// `true` when `est_ms` came from adaptive hardware measurements in SQLite rather than manifest defaults.
    pub adaptive_timing: bool,
    pub conf_floor: f32,
    pub open_vocab_prompts: Vec<String>,
    pub enrich_targets: Vec<String>,
}

/// Deterministic, cost-ordered execution plan derived from a `ResolvedQuery` (FR-4.1, FR-5.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub query: String,
    pub stages: Vec<PlanStage>,
    pub notes: Vec<String>,
}

impl ExecutionPlan {
    /// Builds a cost-ordered execution plan using manifest default `est_ms` estimates.
    pub fn from_resolved(resolved: &ResolvedQuery) -> Self {
        Self::from_resolved_with_timings(resolved, &BTreeMap::new())
    }

    /// Builds a cost-ordered execution plan using adaptive hardware timings `(package_id, version) -> ema_ms`
    /// to break ties within the same `CostTier` (e.g. running `yolo/coco` 12ms before `ocr/rapid` 35ms).
    pub fn from_resolved_with_timings(
        resolved: &ResolvedQuery,
        adaptive_timings: &BTreeMap<(String, String), f32>,
    ) -> Self {
        let cost_by_pkg: BTreeMap<&str, CostTier> = resolved
            .requirements
            .iter()
            .map(|r| (r.package_id.as_str(), r.cost))
            .collect();

        let default_ms_by_pkg: BTreeMap<&str, f32> = resolved
            .requirements
            .iter()
            .map(|r| (r.package_id.as_str(), r.est_ms))
            .collect();

        let ms_by_pkg: BTreeMap<&str, f32> = resolved
            .requirements
            .iter()
            .map(|r| {
                let ms = adaptive_timings
                    .get(&(r.package_id.clone(), r.package_version.clone()))
                    .copied()
                    .unwrap_or(r.est_ms);
                (r.package_id.as_str(), ms)
            })
            .collect();

        let ms_for = |r: &PackageRequirement| -> (f32, bool) {
            if let Some(&measured) =
                adaptive_timings.get(&(r.package_id.clone(), r.package_version.clone()))
            {
                (measured, true)
            } else {
                (r.est_ms, false)
            }
        };

        let mut reqs: Vec<&PackageRequirement> = resolved.requirements.iter().collect();
        reqs.sort_by(|a, b| {
            let eff_a = effective_cost(a, &cost_by_pkg);
            let eff_b = effective_cost(b, &cost_by_pkg);
            let enrich_a = usize::from(!a.enrich_targets.is_empty());
            let enrich_b = usize::from(!b.enrich_targets.is_empty());
            // Quantize adaptive latency to 1ms buckets to prevent sub-millisecond jitter from thrashing plan order,
            // falling back cleanly to manifest `est_ms` before alphabetical `package_id`.
            let bucket_a = (effective_ms(a, &ms_by_pkg) * 1.0).round() as i64;
            let bucket_b = (effective_ms(b, &ms_by_pkg) * 1.0).round() as i64;
            let def_ms_a = effective_ms(a, &default_ms_by_pkg);
            let def_ms_b = effective_ms(b, &default_ms_by_pkg);
            eff_a
                .cmp(&eff_b)
                .then_with(|| bucket_a.cmp(&bucket_b))
                .then_with(|| def_ms_a.total_cmp(&def_ms_b))
                .then_with(|| enrich_a.cmp(&enrich_b))
                .then_with(|| a.package_id.cmp(&b.package_id))
        });

        let stages = reqs
            .into_iter()
            .enumerate()
            .map(|(idx, r)| {
                let (est_ms, adaptive_timing) = ms_for(r);
                PlanStage {
                    order: idx + 1,
                    package_id: r.package_id.clone(),
                    package_version: r.package_version.clone(),
                    role: r.role,
                    cost: r.cost,
                    est_ms,
                    adaptive_timing,
                    conf_floor: r.conf_floor,
                    open_vocab_prompts: r.open_vocab_prompts.clone(),
                    enrich_targets: r.enrich_targets.clone(),
                }
            })
            .collect();

        let notes = resolved.notes.iter().map(|n| n.message.clone()).collect();
        Self {
            query: resolved.source.clone(),
            stages,
            notes,
        }
    }

    /// Formats a human-readable Dry-Run Execution Plan for `--explain`.
    pub fn format_dry_run(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("Query Plan for: `{}`\n", self.query));
        if !self.notes.is_empty() {
            out.push_str("Notes:\n");
            for note in &self.notes {
                out.push_str(&format!("  - {note}\n"));
            }
        }
        out.push_str("Execution Stages (cheapest-first with short-circuiting):\n");
        out.push_str("  0. [metadata/cache] blake3 hash + SQLite WAL cache lookup\n");
        for s in &self.stages {
            let mut extra = String::new();
            if !s.enrich_targets.is_empty() {
                extra.push_str(&format!(" (enriches: {})", s.enrich_targets.join(", ")));
            }
            if !s.open_vocab_prompts.is_empty() {
                extra.push_str(&format!(" (prompts: {})", s.open_vocab_prompts.join(", ")));
            }
            let timing_tag = if s.adaptive_timing {
                format!("measured: {:.1}ms", s.est_ms)
            } else {
                format!("est: {:.1}ms", s.est_ms)
            };
            out.push_str(&format!(
                "  {}. {}@{} [role: {} · cost: {} · {} · cache_floor>={:.2}]{}\n",
                s.order,
                s.package_id,
                s.package_version,
                s.role,
                s.cost,
                timing_tag,
                s.conf_floor,
                extra
            ));
        }
        out
    }
}

fn effective_cost(req: &PackageRequirement, map: &BTreeMap<&str, CostTier>) -> CostTier {
    let mut c = req.cost;
    for target in &req.enrich_targets {
        if let Some(&tc) = map.get(target.as_str()) {
            if tc > c {
                c = tc;
            }
        }
    }
    c
}

/// For crop enrichers (e.g. `core/color` `0.4ms` enriching `yolo/coco` `12ms`),
/// schedules the enricher right after its target detector (`12.4ms`) and BEFORE slower siblings like `ocr/rapid` (`35ms`).
fn effective_ms(req: &PackageRequirement, map: &BTreeMap<&str, f32>) -> f32 {
    let self_ms = map
        .get(req.package_id.as_str())
        .copied()
        .unwrap_or(req.est_ms);
    if req.enrich_targets.is_empty() {
        return self_ms;
    }
    let max_target_ms = req
        .enrich_targets
        .iter()
        .filter_map(|t| map.get(t.as_str()).copied())
        .fold(0.0_f32, f32::max);
    max_target_ms + self_ms.max(0.01)
}
