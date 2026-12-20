//! One explicitly selected RTX prefix and its Spark TP suffix.
use super::*;
use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
use cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging;

pub(super) struct Rank {
    assignment: SparkAssignment,
    workspace: SparkWorkspaceBytes,
    staging: u64,
}

impl Rank {
    pub(super) fn add(&self, contract: &mut p::Contract, activation: &p::Activation) {
        let rank = self.assignment.rank;
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let maximum = contract.maximum_pages;
        let resident = p::Lifetime::RESIDENT;
        let serve = p::Lifetime::TARGET;
        let load = p::Lifetime {
            first: p::Phase::Load,
            last: p::Phase::Load,
        };
        let io = self.assignment.io;
        let bytes = self.assignment.resident_bytes;
        let backing = format!("glmf.fitq2.spark.{rank}.arena");
        let curve = p::ByteCurve::fixed(bytes, maximum);
        let weight = p::ResidentWeight {
            id: backing.clone(),
            location,
            weights: ResidentWeights(bytes),
        };
        let mut component = p::Component::resident_weight(weight, curve.clone());
        component.activation = activation.clone();
        contract.components.push(component);
        contract.components.push(p::Component {
            activation: activation.clone(),
            bytes: curve,
            kind: p::ComponentKind::DriverPageTables {
                model: p::DriverPageTableModel::Sm121Arena,
                location,
                lifetime: resident,
                backing,
            },
        });
        // Forecast from physical capacity. The configured reserve replaces the
        // calibrated process owner. The arena page tables above are independent.
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        let reserve = policy
            .spark_reserve
            .unwrap_or(cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
        if reserve > 0 {
            contract.components.push(p::Component {
                activation: activation.clone(),
                bytes: p::ByteCurve::fixed(reserve, maximum),
                kind: p::ComponentKind::Allowance(p::Allowance {
                    location,
                    lifetime: resident,
                    bytes: reserve,
                    assumed: policy.spark_reserve.is_none(),
                    source: format!(
                        "spark{rank} {}",
                        cuteafd_core::memory_layout::spark_runtime_reserve_group()
                    ),
                }),
            });
        }
        // Intake is inside the execution owners. Only the serial reader is load-only.
        for (key, bytes, lifetime, category, group) in [
            (
                "arena",
                bytes,
                resident,
                Category::Experts,
                "FITQ Spark expert arena",
            ),
            (
                "reader",
                self.staging,
                load,
                Category::Staging,
                "FITQ Spark expert reader",
            ),
            (
                "execution",
                self.workspace.device_bytes,
                serve,
                Category::Workspace,
                "FITQ Spark execution and intake",
            ),
            (
                "routes",
                self.workspace.pinned_bytes,
                serve,
                Category::Staging,
                "FITQ Spark pinned routes",
            ),
            (
                "exchange",
                io.host_exchange,
                serve,
                Category::Transport,
                "Spark host exchange",
            ),
            (
                "indices",
                io.row_indices,
                serve,
                Category::Transport,
                "Spark row indices",
            ),
            (
                "rings",
                io.mapped_rings,
                serve,
                Category::Transport,
                "Spark mapped rings",
            ),
            (
                "endpoint",
                io.endpoint_staging,
                serve,
                Category::Transport,
                "Spark endpoint staging",
            ),
        ] {
            if bytes == 0 {
                continue;
            }
            let owner = p::Allocation::buffer(
                format!("glmf.fitq2.spark.{rank}.{key}"),
                location,
                bytes,
                lifetime,
                category,
                group,
            );
            let mut component = p::Component::allocation(
                owner,
                p::ByteCurve::fixed(bytes, maximum),
                false,
                maximum,
            );
            component.activation = activation.clone();
            contract.components.push(component);
        }
    }
}

/// Validate the split before either package is opened. A fully local target
/// uses the separate RTX admission path.
pub fn pinned_prefix(input: &GlmfInputs<'_>) -> Result<usize> {
    let Onboard::Layers(count) = input.onboard else {
        anyhow::bail!("FITQ split requires a pinned RTX prefix");
    };
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&input.spark_ranks),
        "invalid FITQ Spark world"
    );
    let dense = input
        .cfg
        .dense
        .get(..input.layers)
        .context("invalid FITQ layer inventory")?;
    ensure!(
        count < dense.iter().filter(|&&d| !d).count(),
        "missing FITQ Spark suffix"
    );
    Ok(count)
}

/// Bind a pinned split to the worker package planner before solving the combined
/// physical contract. The caller keeps the same worker selection for startup.
pub fn admit_pinned<'a, T>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    mut process: ProcessOwners,
    validate: impl FnOnce(
        &GlmfWorkingSet,
        SparkEndpointOwners,
        &[Vec<RoutedLayerStaging>],
        &[u64],
    ) -> Result<(T, Vec<SparkAssignment>, Vec<SparkWorkspaceBytes>)>,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>, T)> {
    let count = pinned_prefix(&input)?;
    let world = input.spark_ranks;
    ensure!(
        process.spark_rank_caps.len() >= world
            && process.links.is_empty()
            && process.spark_candidates.is_empty(),
        "invalid FITQ Spark owners"
    );
    let working = GlmfWorkingSet::candidate(&input, count)?;
    process.spark_link(&input, false)?;
    let endpoints = process
        .links
        .first()
        .context("missing FITQ Spark link")?
        .geometry()
        .endpoints;
    let (_, inventory) = routed_slices(view, world, true, rtx.policy.routed())?;
    let mut ranks = Vec::new();
    for rank in 0..world {
        let mut routed = plan_routed_staging(
            view,
            world,
            rank,
            true,
            rtx.policy.routed(),
            ExpertTileOrder::InputMajor,
        )?;
        let layers = routed_layers(input.cfg, &routed, &inventory)?
            .context("missing FITQ Spark inventory")?;
        let names = layers
            .get(count..)
            .context("invalid FITQ Spark suffix")?
            .iter()
            .map(|l| l.layer_prefix.clone())
            .collect::<Vec<_>>();
        ranks.push(
            names
                .into_iter()
                .map(|name| {
                    routed
                        .remove(&name)
                        .with_context(|| format!("missing staged FITQ Spark layer {name}"))
                })
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let (selection, assignments, owners) = validate(
        &working,
        endpoints,
        &ranks,
        &process.spark_rank_caps[..world],
    )?;
    ensure!(
        assignments.len() == world && owners.len() == world,
        "incomplete FITQ Spark owners"
    );
    let mut spark = Vec::new();
    for (rank, (assignment, workspace)) in assignments.into_iter().zip(owners).enumerate() {
        let plans = ranks[rank].iter().collect::<Vec<_>>();
        let layout = rank_arena_layout(0, "spark-fitq2", &plans)?;
        let io = working.rank_endpoints_io(
            rank,
            endpoints.geometry,
            &[endpoints.endpoint],
            endpoints.rings,
        )?;
        ensure!(
            assignment.rank as usize == rank
                && assignment.resident_bytes == layout.bytes() as u64
                && assignment.io == io
                && assignment.slices.len() == working.spark_layers.len(),
            "FITQ Spark assignment mismatch"
        );
        io.validate_workspace(workspace)?;
        let staging = plans
            .iter()
            .map(|layer| layer.transient_expert_staging_bytes)
            .max()
            .context("empty FITQ Spark plan set")?;
        spark.push(Rank {
            assignment,
            workspace,
            staging,
        });
    }
    drop(ranks);
    let (admitted, plans) = admit_target(view, input, sms, rtx, process, spark)?;
    ensure!(
        working == admitted.working,
        "solver changed pinned FITQ Spark assignment"
    );
    Ok((admitted, plans, selection))
}
