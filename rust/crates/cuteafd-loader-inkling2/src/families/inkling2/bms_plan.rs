//! BMS solver helpers and private Small BMS witness. The exact
//! owner substitutions occur before fixed-request and portable driver charges.
use super::bms_admission::{CandidateAdmission, RequestShape, format_pair};
use cuteafd_loader_placement::{placement::planner::Contract, placement::planner::Recipe, placement::planner::Receipt, placement::planner::Refusal, placement::planner::Request, placement::planner::ResolvedPlan};
use crate::{placement::families::inkling2::InklingInputs, placement::families::inkling2::AdmittedInkling};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{GqaBmsKvLayout, GqaRowServingLayout};
use serde_json::Value;

pub fn shape(sequences:u64, context:u64, decode_rows:u32,
    prefill:cuteafd_loader_placement::placement::planner::PrefillShape, marks:usize, pages:u64)->Result<RequestShape> {
    Ok(RequestShape {sequences:usize::try_from(sequences)?, context:usize::try_from(context)?,
        decode_rows:usize::try_from(decode_rows)?,prefill_rows:usize::try_from(prefill.rows)?,
        prefill_waves:usize::try_from(prefill.waves)?, mark_slots:marks,pool_pages:usize::try_from(pages)?})
}

/// Actual full-role manifest, not the diagnostic BMS-only subset. The ordinary
/// unchanged K1/SWA native records must also be present; selection of BMS
/// module charges is done by the fact gatherer with the *actual* BMS format.
pub fn validate_manifest(candidate:&CandidateAdmission, manifest:Option<&Value>,
    revision:&str)->Result<()> {
    ensure!(revision==pinned_revision()?, "Inkling BMS requires checkout's native pin");
    let manifest=manifest.context("Inkling BMS requires full pinned native manifest")?;
    candidate.validate_manifest(manifest,revision)?;
    for rank in &candidate.ranks {
        super::validate_integer_target_records(Some(manifest),rank.mini,rank.parts,
            rank.shape.decode_rows,format_pair(rank.layout)?.0,rank.swa_format)?;
    }
    Ok(())
}

pub fn guard(format:GqaRowServingLayout, graphs:bool, draft:Option<cuteafd_core::GqaPlaneKvLayout>, media:cuteafd_loader_plan::plan::MediaMode)
    ->Result<GqaBmsKvLayout> {
    ensure!(!graphs && matches!(draft, None | Some(cuteafd_core::GqaPlaneKvLayout::Fp8)) && matches!(media,cuteafd_loader_plan::plan::MediaMode::Off),
        "Inkling BMS needs eager text execution and optional FP8 verification");
    let layout=format.bms_layout().context("private Inkling request requires a BMS global layout")?;
    format_pair(layout)?;
    Ok(layout)
}

pub fn pinned_revision()->Result<String> {
    let lock:Value=serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json"))?;
    Ok(lock["revision"].as_str().context("native pin lacks revision")?.to_owned())
}
pub fn base_format(layout:GqaBmsKvLayout)->Result<GqaRowServingLayout> {Ok(format_pair(layout)?.0)}

fn refusal(e:anyhow::Error)->Refusal {Refusal::InvalidFact(format!("private Inkling BMS: {e:#}"))}

pub struct PreparedSmall {
    inputs:InklingInputs,
    layout:GqaBmsKvLayout,
    prototype:CandidateAdmission,
}

/// Only these solved wrappers cross to daemon request owners. Their candidate
/// cannot be recreated from a guessed page count, independently of admission.
pub struct SolvedSmall {
    inputs:InklingInputs,
    admitted:AdmittedInkling,
    candidate:CandidateAdmission,
    prototype:CandidateAdmission,
}

impl PreparedSmall {
    pub fn new(inputs:InklingInputs, layout:GqaBmsKvLayout)->Result<Self> {
        ensure!(inputs.kv_format==format_pair(layout)?.0
            && inputs.drafter.as_ref().is_none_or(|draft| draft.layout.runtime.len()==inputs.gpus
                && draft.layout.runtime.iter().all(|r| r.kv_cache==cuteafd_core::GqaPlaneKvLayout::Fp8))
            && inputs.vision.is_none() && inputs.graph_reserve.iter().all(|&b| b==0)
            && inputs.placement==cuteafd_loader_placement::placement::AttentionPlacement::Heads,
            "private Inkling base recipe has unsupported execution facts");
        let prototype=CandidateAdmission::small(&inputs.cfg,inputs.gpus,layout,inputs.swa_format,
            shape(inputs.sequences,inputs.context.maximum,inputs.decode_rows,inputs.prefill,
                inputs.prefix_mark_slots,1)?)?;
        Ok(Self {inputs,layout,prototype})
    }

    pub fn inputs(&self)->&InklingInputs {&self.inputs}
    pub fn prototype(&self)->&CandidateAdmission {&self.prototype}

    pub fn apply_spark_budgets(&mut self, bytes:&[u64])->Result<()> {
        cuteafd_loader_placement::serving_capacity::spark_memory::apply_rank_budgets(&mut self.inputs.budgets,bytes)
    }

    pub fn admit(self, request:Request)->Result<SolvedSmall,Refusal> {
        let solved=cuteafd_loader_placement::placement::sampled_baseline::solve_prepared(request,self.inputs.budgets.clone(),&self,
            &self.inputs.pool,"Inkling 2 BMS candidate")?;
        let placement=self.inputs.execution(&solved)?;
        let admitted=AdmittedInkling {onboard:placement.onboard_layers, draft_home:solved.decisions.draft_home,
            encoder:solved.decisions.encoder,placement,solved};
        let candidate=CandidateAdmission::small(&self.inputs.cfg,self.inputs.gpus,self.layout,self.inputs.swa_format,
            shape(self.inputs.sequences,self.inputs.context.maximum,self.inputs.decode_rows,self.inputs.prefill,
                self.inputs.prefix_mark_slots,admitted.solved.pool_tokens.div_ceil(64)).map_err(refusal)?).map_err(refusal)?;
        candidate.validate_solved(&admitted.solved).map_err(refusal)?;
        Ok(SolvedSmall {inputs:self.inputs,admitted,candidate,prototype:self.prototype})
    }
}
impl Recipe for PreparedSmall {
    fn prepare(&self,request:&Request)->Result<Contract,Refusal> {
        self.inputs.prepare_target(request,Some(&self.prototype))
    }
}


impl SolvedSmall {
    /// Check the physical BMS subset, including pinned mirrors, before
    /// returning the solver's original curves for all request owners.
    pub fn request_contract(&self, plan: &ResolvedPlan, receipts: &[Receipt]) -> Result<Contract> {
        let candidate = self.candidate();
        candidate.validate_solved(plan)?;
        let subset = receipts.iter().filter(|receipt| {
            let id = receipt.allocation.id.strip_prefix("retained.").unwrap_or(&receipt.allocation.id);
            candidate.ranks.iter().any(|rank| rank.owner(id).is_ok())
        }).cloned().collect::<Vec<_>>();
        candidate.reconcile(&subset)?;
        Ok(self.inputs.prepare_target(&self.solved().request, Some(&self.prototype))?)
    }
    pub fn inputs(&self)->&InklingInputs {&self.inputs}
    pub fn admitted(&self)->&AdmittedInkling {&self.admitted}
    pub fn candidate(&self)->&CandidateAdmission {&self.candidate}
    pub fn solved(&self)->&ResolvedPlan {&self.admitted.solved}
}

#[cfg(test)]
pub fn test_manifest()->Result<std::sync::Arc<Value>> {
    // Both sets are actual exported header/ABI receipts from the same
    // compact pin. This CPU-test combination supplies selected roles only;
    // it is not a publication or DSO.
    let mut bms:Value=serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"))?;
    let base:Value=serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/inkling2_bms_base_records.json"))?;
    ensure!(bms["sparkinfer_revision"]==base["sparkinfer_revision"] && bms["capability"]==base["capability"],
        "test native receipts differ in provenance");
    bms["programs"].as_array_mut().context("missing BMS records")?
        .extend(base["programs"].as_array().context("missing ordinary records")?.iter().cloned());
    Ok(std::sync::Arc::new(bms))
}

impl SolvedSmall {
    /// Return logical owner indices in execution order only after every
    /// physical stream and every rank's solved BMS inventory agree.
    pub fn request_ranks(&self, sampled:&[i32], streams:&[i32])->Result<(usize,Option<usize>)> {
        request_ranks(self.inputs(),self.solved(),self.candidate(),sampled,streams)
    }
}

pub fn request_ranks(inputs:&InklingInputs, solved:&ResolvedPlan, candidate:&CandidateAdmission,
    sampled:&[i32], streams:&[i32])->Result<(usize,Option<usize>)> {
    use cuteafd_loader_placement::{placement::LayerMode, placement::planner::CoordinatorDevices};
    let devices=CoordinatorDevices::new(sampled)?;
    let parts=inputs.gpus;
    ensure!(parts==sampled.len() && parts==streams.len() && parts==candidate.ranks.len(),
        "Small BMS rank count differs from pre-weight witnesses");
    ensure!(solved.pool_page_rows==64 && solved.decisions.attention.len()==inputs.cfg.layers
        && solved.decisions.attention.iter().all(|mode| match parts {
            1=>matches!(mode,LayerMode::Whole {gpu:0,..}),
            2=>*mode==LayerMode::HeadSplit,
            _=>false,
        }),"Small BMS requires whole or head-split placement");
    let expected=shape(inputs.sequences,inputs.context.maximum,inputs.decode_rows,inputs.prefill,
        inputs.prefix_mark_slots,solved.pool_tokens.div_ceil(64))?;
    for (index,(&stream,rank)) in streams.iter().zip(&candidate.ranks).enumerate() {
        ensure!(devices.logical_rank(stream)? as usize==index && usize::from(rank.rank)==index
            && rank.parts==parts && !rank.mini && rank.shape==expected
            && rank.layout==candidate.ranks[0].layout && rank.swa_format==inputs.swa_format,
            "Small BMS stream or candidate mismatch on rank {index}");
    }
    candidate.validate_solved(solved)?;
    Ok((0,(parts==2).then_some(1)))
}
