use tempfile::TempDir;
use cuteafd_loader_placement::push_load::builder::test_helpers::{land, real_pattern_headroom, snapshot};

#[test]
fn resolved_exl3_loads_match_per_destination_plan_bytes() {
    use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
    let directory = TempDir::new().unwrap();
    let (tensors, _) = qwen4_exl3(1, 4);
    let tensors: Vec<_> = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
        || tensor.0.contains(".experts.0.")).collect();
    let mut config = qwen4_config(1);
    config["text_config"]["num_experts"] = serde_json::json!(1);
    config["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
    write_snapshot(directory.path(), &config, &tensors, None);
    let catalog = crate::read_expert_catalog(directory.path()).unwrap();
    for world in [2, 5] {
        let residency = catalog.exl3().unwrap()
            .balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), world, 0).unwrap();
        let (offsets, bytes) = residency.device_arena_layout().unwrap();
        let destination = Destination { rank: 0, offset: 0, bytes: bytes as u64 };
        let mut actual = Builder::new(directory.path(), vec![bytes as u64]);
        actual.exl3_residency(&catalog, &residency, &offsets, destination).unwrap();
        let mut expected = Builder::new(directory.path(), vec![bytes as u64]);
        for load in &residency.loads {
            for &(buffer, relative) in &load.destinations {
                let target = Destination { offset: (offsets[buffer] + relative) as u64,
                    bytes: load.bytes as u64, ..destination };
                if let Some(units) = &residency.unit_map {
                    expected.exl3(&catalog, &load.tensor, units, load.expert.unwrap(), target).unwrap();
                } else {
                    let slice = catalog.exl3_tensor_slice(&load.tensor, world, 0).unwrap();
                    expected.rows(&Builder::v41_source(&catalog, &load.tensor).unwrap(),
                        slice.column_start_bytes as u64, slice.rows as u32,
                        slice.selected_row_bytes as u32, slice.source_row_bytes as u64,
                        slice.selected_row_bytes as u64, target).unwrap();
                }
            }
        }
        assert_eq!(serde_json::to_vec(&actual.finish().unwrap().plan).unwrap(),
            serde_json::to_vec(&expected.finish().unwrap().plan).unwrap(), "TP{world}");
    }
}

#[test]
fn real_exl3_tp4_tp6_bytes_match_existing_gathers() {
    let Some(snapshot) = snapshot("CUTEAFD_PUSH_EXL3") else {
        return;
    };
    let catalog = crate::read_expert_catalog(&snapshot).unwrap();
    let shape = catalog.routed_experts();
    let layer = shape.first_layer;
    // Manifest naming differs by family; existing tensor names are canonical.
    let names = catalog
        .tensors()
        .iter()
        .filter(|t| {
            t.metadata.name.contains(&format!(".{layer}."))
                && t.metadata.name.contains(".experts.0.")
        })
        .map(|t| t.metadata.name.clone())
        .collect::<Vec<_>>();
    assert!(!names.is_empty());
    for world in [4, 6] {
        let mut jobs = Vec::new();
        let mut sizes = vec![0u64; world];
        for rank in 0..world {
            let units = cuteafd_core::tp_units::RankUnits::new(
                cuteafd_core::tp_units::balanced_rule(128, shape.intermediate / 128, world),
                shape.experts,
                shape.intermediate,
                128,
                layer,
                world,
                rank,
            )
            .unwrap();
            for name in &names {
                let gather = catalog.exl3_tensor_gather(name, &units, 0).unwrap();
                let destination = Destination {
                    rank: rank as u32,
                    offset: sizes[rank],
                    bytes: gather.bytes() as u64,
                };
                sizes[rank] += destination.bytes;
                jobs.push((units.clone(), name, destination, gather));
            }
        }
        let resident = (0..world)
            .map(|rank| {
                catalog
                    .exl3()
                    .unwrap()
                    .balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let layouts = resident
            .iter()
            .map(|r| r.device_arena_layout().unwrap())
            .collect::<Vec<_>>();
        let mut resident_builder =
            Builder::new(&snapshot, layouts.iter().map(|(_, n)| *n as u64).collect());
        for (rank, (residency, (offsets, bytes))) in resident.iter().zip(&layouts).enumerate() {
            resident_builder
                .exl3_residency(
                    &catalog,
                    residency,
                    offsets,
                    Destination {
                        rank: rank as u32,
                        offset: 0,
                        bytes: *bytes as u64,
                    },
                )
                .unwrap();
        }
        let resident_plan = resident_builder.finish().unwrap();
        real_pattern_headroom(&resident_plan, "EXL3 serving residency");
        for (rank, residency) in resident.iter().enumerate() {
            let expected = cuteafd_core::tp_units::RankUnits::new(
                cuteafd_core::tp_units::balanced_rule(128, shape.intermediate / 128, world),
                shape.experts, shape.intermediate, 128, layer, world, rank).unwrap();
            if let Some(actual) = &residency.unit_map { assert_eq!(actual, &expected); }
        }
        let entry = resident_plan.plan.entries.iter().max_by_key(|e|
            nest_push::proto::encode(&resident_plan.plan.patterns[e.pattern as usize]).len()).unwrap();
        let tensor = catalog.tensors().iter().find(|t|
            t.shard == resident_plan.plan.files[entry.file as usize]
            && entry.src_base >= t.metadata.byte_offset
            && entry.src_base < t.metadata.byte_offset + t.metadata.byte_length).unwrap();
        eprintln!("EXL3 TP{world} largest serving pattern tensor {}", tensor.metadata.name);
        eprintln!(
            "EXL3 TP{world} full layer: {} checked entries, {} patterns",
            resident_plan.plan.entries.len(),
            resident_plan.plan.patterns.len()
        );
        let mut builder = Builder::new(&snapshot, sizes);
        for (units, name, destination, _) in &jobs {
            builder
                .exl3(&catalog, name, units, 0, *destination)
                .unwrap();
        }
        let plan = builder.finish().unwrap();
            real_pattern_headroom(&plan, "native checkpoint");
        assert_eq!(plan.plan.entries.len(), jobs.len());
        let landed = land(&plan, &snapshot);
        for (units, name, target, gather) in jobs {
            let mut expected = vec![0; gather.bytes()];
            let mut scratch = vec![0; gather.scratch_bytes()];
            catalog
                .read_exl3_tensor_units_into(name, &units, 0, &mut expected, &mut scratch)
                .unwrap();
            assert_eq!(
                expected,
                landed[target.rank as usize]
                    [target.offset as usize..(target.offset + target.bytes) as usize],
                "TP{world} {name}"
            );
        }
        eprintln!(
            "EXL3 TP{world}: {} entries, {} patterns, byte-exact",
            plan.plan.entries.len(),
            plan.plan.patterns.len()
        );
    }
}

