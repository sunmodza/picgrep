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
    /// Builds a cost-ordered execution plan from a statically checked query.
    /// Cheapest packages run first (`VeryLow -> Low -> Medium -> High`), except crop enrichers
    /// which are scheduled right after their target detector(s).
    pub fn from_resolved(resolved: &ResolvedQuery) -> Self {
        let cost_by_pkg: BTreeMap<&str, CostTier> = resolved
            .requirements
            .iter()
            .map(|r| (r.package_id.as_str(), r.cost))
            .collect();

        let mut reqs: Vec<&PackageRequirement> = resolved.requirements.iter().collect();
        reqs.sort_by(|a, b| {
            let eff_a = effective_cost(a, &cost_by_pkg);
            let eff_b = effective_cost(b, &cost_by_pkg);
            let enrich_a = usize::from(!a.enrich_targets.is_empty());
            let enrich_b = usize::from(!b.enrich_targets.is_empty());
            eff_a
                .cmp(&eff_b)
                .then_with(|| enrich_a.cmp(&enrich_b))
                .then_with(|| a.package_id.cmp(&b.package_id))
        });

        let stages = reqs
            .into_iter()
            .enumerate()
            .map(|(idx, r)| PlanStage {
                order: idx + 1,
                package_id: r.package_id.clone(),
                package_version: r.package_version.clone(),
                role: r.role,
                cost: r.cost,
                conf_floor: r.conf_floor,
                open_vocab_prompts: r.open_vocab_prompts.clone(),
                enrich_targets: r.enrich_targets.clone(),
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
            out.push_str(&format!(
                "  {}. {}@{} [role: {} · cost: {} · conf>={:.2}]{}\n",
                s.order, s.package_id, s.package_version, s.role, s.cost, s.conf_floor, extra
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
