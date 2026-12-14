fn allocation(id: &str, bytes: u64) -> Allocation {
    Allocation::buffer(
        id,
        Location::coordinator(0),
        bytes,
        Lifetime::TARGET,
        Category::Workspace,
        "test",
    )
}
fn facts(allocations: Vec<Allocation>) -> Facts {
    Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
        phase_order: cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT,
        allocations,
        deferred: vec![],
        sequential: vec![],
        reservations: vec![], allowances: vec![],
    }
}
fn decisions(onboard: u64) -> Decisions {
    Decisions {
        encoder: None,
        spark_reply_formats: None,
        attention: vec![cuteafd_loader_placement::placement::LayerMode::Whole {
            gpu: 0,
            ffn: cuteafd_loader_placement::placement::FfnMode::Owner,
        }],
        onboard_layers: vec![(0..onboard as usize).collect()],
        expert_homes: (0..onboard as usize).map(|layer|
            (layer, ExpertDestination::Coordinator { gpus: vec![0] })).collect(),
        embedding: None,
        draft_home: None, draft_traffic_bytes_per_cycle: 0,
        head_home: None,
        intake_home: None,
        prefill: PrefillShape {
            rows: 4096,
            waves: 1,
        },
        lanes: 1,
    }
}
impl Recipe for Linear {
    fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
        let maximum = self.maximum / 64;
        let mut contract = Contract::fixed(
            64,
            maximum,
            1,
            facts(vec![allocation("kv", 64 + self.fixed)]),
        );
        contract.set_byte_extent("kv", ByteCurve::linear(64 + self.fixed, 64, maximum))?;
        contract.variables = vec![
            Variable::Attention {
                layer: 0,
                values: decisions(0).attention,
            },
            Variable::Prefill(vec![decisions(0).prefill]),
            Variable::Lanes(vec![1]),
        ];
        if self.onboard != 0 {
            let variable = contract.variables.len();
            contract.variables.push(Variable::Onboard {
                layers: (0..self.onboard as usize).collect(),
                destination: vec![0],
                counts: (0..=self.onboard as usize).collect(),
            });
            for layer in 0..self.onboard as usize {
                let mut component = Component::allocation(
                    allocation(&format!("expert.{layer}"), 64),
                    ByteCurve::fixed(64, maximum),
                    false,
                    maximum,
                );
                component.activation = Activation {
                    clauses: (layer + 1..=self.onboard as usize)
                        .map(|option| vec![Choice { variable, option }])
                        .collect(),
                };
                contract.components.push(component);
            }
        }
        Ok(contract)
    }
}
use cuteafd_core::memory_layout::Category;
fn request() -> Request {
    Request {
        context: (64).into(),
        pool: Pin::Auto,
        onboard: Pin::Auto,
        prefill: Pin::Auto,
        spark_reply_formats: Default::default(),
        operation: Operation::Serving, resident_weight_limit: None,
    }
}
struct Linear {
    onboard: u64,
    maximum: u64,
    fixed: u64,
}
impl Linear {
    fn new() -> Self {
        Self {
            onboard: 0,
            maximum: 2 << 20,
            fixed: 0,
        }
    }
}
fn budget(bytes: u64) -> Budget {
    Budget {
        id: "gpu".into(),
        locations: vec![Location::coordinator(0)],
        physical_bytes: bytes,
        logical_bytes: bytes,
        baseline: Baseline::Forecast {
            occupied: 0,
            source: "test witness".into(),
            assumed: false,
        },
        headroom: 0,
    }
}

fn with_reserve_components(maximum_pages: u64) -> Contract {
    let mut contract = Linear { maximum: 64 * maximum_pages, ..Linear::new() }.prepare(&request()).unwrap();
    contract.components.push(Component { activation: Activation::always(),
        bytes: ByteCurve::fixed(1000, maximum_pages), kind: ComponentKind::Allowance(Allowance {
            location: Location::coordinator(0), bytes: 1000, lifetime: Lifetime::RESIDENT,
            source: "estimated runtime growth".into(), assumed: true }) });
    let graphs = Allocation::buffer("graphs", Location::coordinator(0), 500, Lifetime::RESIDENT,
        Category::Runtime, "graphs");
    contract.components.push(Component::allocation(graphs, ByteCurve::fixed(500, maximum_pages), false, maximum_pages));
    contract
}


#[test]
fn graph_node_owner_and_padding_survive_reserve_override_once() {
    use cuteafd_loader_placement::{placement::graph_nodes::GraphNodeCharge, placement::graph_nodes::GraphNodeCounts, placement::graph_nodes::charge};
    use cuteafd_loader_glm5::serving_capacity::glm_graph_nodes::GLM_SM120_NODE_RATES;
    use cuteafd_core::memory_policy::MemoryPolicy;
    let nodes = GraphNodeCounts { nodes: 10, executables: 2 };
    let charged: GraphNodeCharge = charge("glm5", "sm_120", &nodes, &GLM_SM120_NODE_RATES,
        MemoryPolicy::default().graph_node_padding).unwrap();
    let graph = serving::startup_graph_component("test.0", Location::coordinator(0), charged.rank(), 1).unwrap();
    let mut contract = with_reserve_components(1);
    contract.components.push(graph);
    let mut budgets = vec![budget(1 << 30)];
    MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| {
        cuteafd_loader_placement::placement::planner::search::apply_reserve_override(&mut contract, &mut budgets);
    });
    let graphs: Vec<_> = contract.components.iter().filter_map(|component| match &component.kind {
        ComponentKind::Allowance(owner) => Some(owner), _ => None }).collect();
    assert_eq!(graphs.len(), 1);
    assert_eq!(graphs[0].bytes, charged.packed_bytes);
    assert!(graphs[0].source.contains("GRAPH_NODE_PADDING=5854 bytes"));
}

