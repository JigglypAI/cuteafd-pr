//! Shared activation policy. Selecting a route never converts a weight or owns storage.
use serde::Serialize;
use std::{collections::BTreeSet, fmt, str::FromStr};

pub const ENV: &str = "CUTEAFD_FP8_PREFILL";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Auto,
    Off,
    Groups(BTreeSet<String>),
}
impl FromStr for Policy {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            _ => {
                let mut groups = BTreeSet::new();
                for group in value.split(',') {
                    if !matches!(group, "mla" | "index" | "attention" | "ffn" | "kda-in" | "kda-o" | "experts") {
                        return Err(format!("FP8_PREFILL must be auto, off or a projection group list; invalid group {group:?}"));
                    }
                    if !groups.insert(group.to_owned()) {
                        return Err(format!("FP8_PREFILL repeats group {group:?}"));
                    }
                }
                Ok(Self::Groups(groups))
            }
        }
    }
}
impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"), Self::Off => f.write_str("off"),
            Self::Groups(groups) => f.write_str(&groups.iter().map(String::as_str).collect::<Vec<_>>().join(",")),
        }
    }
}
impl Policy {
    pub fn from_env() -> Result<Self, String> {
        match std::env::var(ENV) {
            Ok(value) => value.parse(),
            Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            Err(error) => Err(format!("{ENV}: {error}")),
        }
    }
    pub fn requests(&self, group: Group) -> bool {
        match self {
            Self::Auto => group.auto,
            Self::Off => false,
            Self::Groups(groups) => groups.contains(group.name),
        }
    }
    /// `None` retains the package's format-aware default. In particular MXFP4
    /// arithmetic is not an FP8-weight projection and must not be overridden.
    pub fn experts(&self, fp8_weights: bool) -> Option<bool> {
        if !fp8_weights { return None; }
        match self {
            Self::Auto => None,
            Self::Off => Some(false),
            Self::Groups(groups) => groups.contains("experts").then_some(true),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Group {
    pub name: &'static str,
    pub auto: bool,
}
impl Group {
    pub const fn auto(name: &'static str) -> Self { Self { name, auto: true } }
    pub const fn opt_in(name: &'static str) -> Self { Self { name, auto: false } }
}
pub const GLMF_GROUPS: &[Group] = &[
    Group::auto("mla"), Group::auto("ffn"), Group::opt_in("kda-in"), Group::opt_in("kda-o"), Group::auto("experts"),
];

pub const GLM_GROUPS: &[Group] = &[Group::auto("mla"), Group::auto("index"), Group::auto("ffn"), Group::auto("experts")];
pub const ML4_GROUPS: &[Group] = &[Group::auto("index"), Group::auto("experts")];

/// Explicit groups must have a selectable program on this family. Native
/// formats without a choice (e.g. ModelOpt static W8A8) keep their own numerics.
pub fn validate_glm_groups(policy: &Policy, ml4: bool) -> Result<(), String> {
    let groups = if ml4 { ML4_GROUPS } else { GLM_GROUPS };
    if let Policy::Groups(requested) = policy {
        if let Some(group) = requested.iter().find(|name| !groups.iter().any(|group| group.name == name.as_str())) {
            return Err(format!("FP8_PREFILL group {group} has no selectable {} prefill program",
                if ml4 { "ML4" } else { "GLM 5.3" }));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode { W8a8, W8a16, Unchanged }

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Resolution {
    pub group: String,
    pub mode: Mode,
    /// Existing admitted program workspace; this record is never another charge.
    pub scratch_owner: Option<String>,
    pub hint: Option<String>,
}

/// Both planner and runtime supply resident-format and compiled-route facts.
/// A missing route cannot make an otherwise executable checkpoint unsupported.
pub fn resolve(policy: &Policy, group: Group, resident_fp8: bool,
    w8a8_available: bool, scratch_owner: Option<&str>) -> Resolution {
    let requested = policy.requests(group);
    let mode = if !resident_fp8 { Mode::Unchanged }
        else if requested && w8a8_available { Mode::W8a8 } else { Mode::W8a16 };
    Resolution {
        group: group.name.into(),
        scratch_owner: (mode == Mode::W8a8).then(|| scratch_owner.map(str::to_owned)).flatten(),
        hint: (resident_fp8 && requested && !w8a8_available).then(||
            format!("{}: no W8A8 prefill program for the admitted projection; using W8A16", group.name)),
        mode,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grammar_is_shared_and_strict() {
        for value in ["auto", "off", "mla,ffn", "experts", "kda-in,kda-o"] {
            let policy: Policy = value.parse().unwrap();
            assert_eq!(policy.to_string().parse::<Policy>().unwrap(), policy);
        }
        for value in ["", "all", "none", "auto,mla", "ffn,ffn", "mla,", " ml a"] {
            assert!(value.parse::<Policy>().is_err(), "{value}");
        }
    }
    #[test]
    fn glm_prefill_groups_follow_the_selectable_programs() {
        assert!(validate_glm_groups(&"mla,index,ffn,experts".parse().unwrap(), false).is_ok());
        assert!(validate_glm_groups(&"index,experts".parse().unwrap(), true).is_ok());
        assert!(validate_glm_groups(&"mla".parse().unwrap(), true).unwrap_err().contains("FP8_PREFILL"));
        assert!(validate_glm_groups(&"kda-in".parse().unwrap(), false).is_err());
        for groups in [GLM_GROUPS, ML4_GROUPS] {
            assert!(groups.iter().all(|&group| Policy::Auto.requests(group) && !Policy::Off.requests(group)));
        }
    }
    #[test]
    fn defaults_preserve_flash_and_non_fp8_weights() {
        for group in GLMF_GROUPS {
            assert_eq!(resolve(&Policy::Auto, *group, false, true, Some("scratch")).mode, Mode::Unchanged);
            assert_eq!(resolve(&Policy::Auto, *group, true, true, Some("scratch")).mode,
                if group.auto { Mode::W8a8 } else { Mode::W8a16 });
        }
    }
    #[test]
    fn fallback_has_no_extra_owner_or_refusal() {
        let resolution = resolve(&Policy::Auto, Group::auto("mla"), true, false, Some("scratch"));
        assert_eq!(resolution.mode, Mode::W8a16);
        assert!(resolution.scratch_owner.is_none());
        assert!(resolution.hint.is_some());
    }
    #[test]
    fn expert_scope_preserves_format_defaults() {
        for policy in [Policy::Auto, Policy::Off, "experts".parse().unwrap(), "mla".parse().unwrap()] {
            assert_eq!(policy.experts(false), None);
        }
        assert_eq!(Policy::Auto.experts(true), None);
        assert_eq!(Policy::Off.experts(true), Some(false));
        assert_eq!("experts".parse::<Policy>().unwrap().experts(true), Some(true));
        assert_eq!("mla".parse::<Policy>().unwrap().experts(true), None);
    }
}
