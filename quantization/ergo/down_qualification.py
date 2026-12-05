"""Source-bound native normalized-down qualification for a clean Ergo restart.

The frozen E167 packet is a real-data regression witness, never a producer
stage or a fit reused in the new run. The final fork/extension are explicitly
selected externally before this single fixed-recipe fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
from types import SimpleNamespace

from . import recipe
from kimi_k3.uniform_k2.storage import sha256_file, atomic_json

PACKET_SHA = "00f05a5ac4d8445b302af7d783bf967588db3912b3c5d3b6f77a2b5098b32540"
CORPUS_SHA = "0c7e3c09782f014ebddaf940c66d1596f69dfdd22729a248b19b57e63bbdf490"
OLD_FORK = "f7d0ca40783d7ae801f1dc58fe88c9227584643d"
NUM_FIX_R2 = "e85e5731c8ab3a1affc4597d8bc59af43d880b97"
LAYER, EXPERT = 56, 167
BLOCK_ROWS = 2048
SCHEMA = "ergo192-source-native-down-qualification-v2"
NAMES = tuple(f"layers.{LAYER}.feed_forward.experts.{EXPERT}.{p}_proj" for p in ("up", "down"))
NATIVE_HASHES = {
    "up_proj": "3dc41ad6989cf8cdd2ad692506e25be53d7b55aadee48871a4d422ddda82ed28",
    "down_proj": "6638d586cce25c4a13cf341e7e02768ccbdfbffe518fef1996382bd786b812ec",
}
ROW_HASHES = {
    "calibration": {"bf16_rows_sha256": "7c04b54e16ade2e2181b4040c730a94275243f0526c11ee6e3d00701e98c595f",
                    "count": 29215, "gamma_sha256": "89c01d7bfa671dfa52682868e0d6b4c0b0e9c0589cb738304b26f957c8b6bf97",
                    "rows_sha256": "5a362a2016a8179e813008d4462d44db4bca3aae9bdc6af028a2c44dc88be858"},
    "heldout": {"bf16_rows_sha256": "a7bee9bd4e4a3f51c2e71adcde5b51849eba5ecee883f4c84a77c2159ebe389d",
                "count": 5837, "gamma_sha256": "42ce5f0f4dd2f4341ac29bd4598dc1b1dccc3aab613a445f2e597c24b3faad17",
                "rows_sha256": "1df597062b4a2e2b9cfc051ac69ac96c6bc9e844506c132a17f4618f45acc2ac"},
}
SELECTION = "9aec77b0c831bae3f912f50b8520e56d"
# Read from the pinned official source header and E167 F32 row, not a
# reconstructed/test norm or a claimed value in the replay packet.
NORM_SHA = "1a94827b339c877733e93e508928f405ae99aa0434185fbf3e0d9337a89db708"
NORM_EPS = 1e-12
PAIR_LEAF = "down-qualification-pair.safetensors"
SELECTION_LEAF = "down-qualification-preheldout.json"

def need(condition, detail):
    if not condition:
        raise ValueError("Ergo down qualification: " + detail)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def regular(path):
    path = Path(path)
    need(path.is_absolute() and path.resolve() == path and path.is_file()
         and not any(p.is_symlink() for p in (path, *path.parents)), "noncanonical receipt/artifact path")
    return path


def read(path):
    return json.loads(Path(path).read_bytes())


def sealed_json(path, expected):
    raw=regular(path).read_bytes()
    need(re.fullmatch("[0-9a-f]{64}", expected or "") and hashlib.sha256(raw).hexdigest() == expected,
         "externally pinned receipt SHA differs")
    return json.loads(raw)


def packet_manifest(packet):
    manifest = sealed_json(Path(packet) / "manifest.json", PACKET_SHA)
    need(manifest["schema"] == "ergo192-e167-exact-frozen-replay-packet-v1"
         and manifest["model_revision"] == recipe.SOURCE_REVISION
         and manifest["corpus_manifest_sha256"] == CORPUS_SHA
         and (manifest["layer"], manifest["expert"]) == (LAYER, EXPERT)
         and {k:v["sha256"] for k,v in manifest["native_pair"]["tensors"].items()} == NATIVE_HASHES
         and {s:v["row_hash"] for s,v in manifest["splits"].items()} == ROW_HASHES, "unexpected real replay witness")
    return manifest


def binding(*, producer_revision, fork, extension, extension_receipt_sha256, code, reference, software):
    need(re.fullmatch("[0-9a-f]{40}", producer_revision or "") and fork["revision"] != OLD_FORK
         and re.fullmatch("[0-9a-f]{40}", fork["revision"])
         and re.fullmatch("[0-9a-f]{64}", fork["source_tree_sha256"]), "unfixed or incomplete producer provenance")
    need(extension["fork"] == fork["revision"] and extension["architecture"] == "12.0"
         and extension["torch"] == software["torch"] and extension["cuda"] == software["cuda"],
         "extension/runtime does not bind the final fork")
    return dict(producer_revision=producer_revision, code_sha256=digest(code), fork=fork,
                extension=extension, extension_receipt_sha256=extension_receipt_sha256, software=software,
                source_repo=recipe.SOURCE_REPO, source_revision=recipe.SOURCE_REVISION,
                source_index_sha256=recipe.INDEX_SHA256, source_config_sha256=recipe.CONFIG_SHA256,
                corpus_manifest_sha256=CORPUS_SHA, reference=reference, replay_packet_sha256=PACKET_SHA,
                layer=LAYER, expert=EXPERT, seed=787, sigma=.025, codebook="mul1", bits=4,
                hessian_block_rows=BLOCK_ROWS, down_objective=recipe.DOWN_SENSITIVITY,
                heldout_objective=recipe.DOWN_GATE, heldout_bar=.01)


def check_coordinates(records, global_rows, record_ordinals, positions, token_ids):
    """The packet is compacted real routed rows; prove original corpus coordinates."""
    offsets = [0]
    for record in records:
        offsets.append(offsets[-1] + len(record["input_ids"]))
    previous = -1
    for row, ordinal, position, token in zip(global_rows, record_ordinals, positions, token_ids, strict=True):
        need(type(row) is int and type(ordinal) is int and type(position) is int and type(token) is int
             and 0 <= ordinal < len(records)
             and 0 <= position < len(records[ordinal]["input_ids"])
             and row == offsets[ordinal] + position and row > previous
             and records[ordinal]["input_ids"][position] == token, "routed row coordinate or token differs")
        previous = row


def check_pair_metrics(metrics, energies, norm_eps):
    from .finish import check_metric
    need([r["module"] for r in metrics] == list(NAMES)
         and set(energies) == {"up", "normalized_down", "raw_down"}, "wrong metric inventory")
    for values in energies.values():
        need(len(values) == 2 and all(type(x) in (int,float) and math.isfinite(x) for x in values)
             and values[0] >= 0 and values[1] > 0, "invalid heldout SSE/reference energy")
    for row, label in zip(metrics, ("up", "normalized_down"), strict=True):
        check_metric(row)  # Same final package native/K4 gate, not a weaker surrogate.
        sse, reference = energies[label]
        need(row["bits"] == 4 and row["heldout_nmse"] == sse/reference
             and row["heldout_reference_energy"] == reference and row["heldout_rows"] == ROW_HASHES["heldout"]["count"]
             and row["heldout_natural_rows"] == ROW_HASHES["heldout"]["count"]
             and row["heldout_selection"] == "natural"
             and row["natural_rows"] == row["hessian_rows"] == ROW_HASHES["calibration"]["count"]
             and row["augmented_rows"] == row["identity_rows"] == 0
             and row["selection_xxh3_128"] == SELECTION and row["hessian_regularization_sigma"] == .025
             and row["hessian_metric_status"] == "ok" and row["hessian_domain"] == "dequantized_weight_space",
             "measured production gate/provenance differs")
    down = metrics[1]
    raw_sse, raw_reference = energies["raw_down"]
    need(type(norm_eps) in (int,float) and math.isfinite(norm_eps) and norm_eps > 0
         and down["post_expert_rms_eps"] == norm_eps
         and down["heldout_raw_error_energy"] == raw_sse
         and down["heldout_raw_reference_energy"] == raw_reference
         and down["heldout_raw_nmse"] == raw_sse/raw_reference, "native normalization/diagnostic evidence differs")


def check_packed_artifact(path, hashes):
    """CPU check of actual packed geometry, MUL1 and every raw tensor extent."""
    from core_export import packed_specs
    from .export import verify_packed_refs
    from kimi_k3.uniform_k2.storage import read_header
    expected={}
    for name, (inputs, outputs) in zip(NAMES, ((8192,4096),(4096,8192)),strict=True):
        expected.update(packed_specs(name,dict(in_features=inputs,out_features=outputs,
                        stored_out_features=outputs,bits=4,codebook="mul1")))
    header,base=read_header(path)
    header.pop("__metadata__",None)
    need(set(header)==set(expected)==set(hashes),"packed qualification tensor inventory differs")
    verify_packed_refs(expected,{name:(path,name) for name in expected})
    with path.open("rb") as f:
        for name,row in header.items():
            start,end=row["data_offsets"]
            f.seek(base+start)
            h=hashlib.sha256()
            remaining=end-start
            while remaining:
                data=f.read(min(remaining,4<<20))
                need(data,"truncated packed tensor bytes")
                h.update(data);remaining-=len(data)
            need(h.hexdigest()==hashes[name],"raw packed tensor hash differs")


def validate_receipt(path, expected_sha, expected_binding, *, norm_eps):
    """Production refuses unpinned, failed, altered or unrelated actual receipts."""
    path = regular(path)
    receipt = sealed_json(path, expected_sha)
    need(receipt.get("schema") == SCHEMA and receipt.get("status") == "passed"
         and receipt.get("binding") == expected_binding and receipt.get("native_pair_sha256") == NATIVE_HASHES
         and receipt.get("row_hashes") == ROW_HASHES and receipt.get("norm_eps") == norm_eps,
         "receipt status, exact source/fork/runtime or real witness binding differs")
    need(receipt.get("native_norm_sha256")==NORM_SHA and norm_eps==NORM_EPS
         and re.fullmatch("[0-9a-f]{64}",receipt.get("new_up_covariance_sha256","")),
         "source norm or newly computed covariance hash differs")
    before = sealed_json(path.parent / SELECTION_LEAF, receipt["preheldout_sha256"])
    need(before["schema"] == SCHEMA and before["status"] == "packed-before-heldout"
         and before["binding"] == expected_binding and before["native_pair_sha256"] == NATIVE_HASHES
         and before["native_norm_sha256"] == receipt["native_norm_sha256"]
         and before["norm_eps"] == norm_eps and before["new_up_covariance_sha256"] == receipt["new_up_covariance_sha256"]
         and before["calibration_row_hash"] == ROW_HASHES["calibration"]
         and before["packed_sha256"] == receipt["packed_sha256"]
         and before["packed_file_sha256"] == receipt["packed_file_sha256"]
         and before["reconstruction_sha256"] == receipt["reconstruction_sha256"]
         and len(before["reconstruction_sha256"])==2
         and all(re.fullmatch("[0-9a-f]{64}",x) for x in before["reconstruction_sha256"]),
         "preheldout packed selection differs")
    need(set(before["packed_sha256"]) == {f"{n}.{s}" for n in NAMES for s in ("trellis","suh","svh","mul1")}
         and all(re.fullmatch("[0-9a-f]{64}",x) for x in before["packed_sha256"].values())
         and sha256_file(regular(path.parent / PAIR_LEAF)) == receipt["packed_file_sha256"],
         "packed qualification artifact differs")
    check_packed_artifact(regular(path.parent / PAIR_LEAF),receipt["packed_sha256"])
    need(before["fit_metrics"] == receipt["fit_metrics"] and len(before["fit_metrics"]) == 2
         and all(all(r.get(k)==v for k,v in old.items()) for r,old in
                 zip(receipt["metrics"],before["fit_metrics"],strict=True)),
         "fitted metrics changed after heldout")
    check_pair_metrics(receipt["metrics"],receipt["heldout_energies"],norm_eps)
    return expected_sha


def tensor_hash(value):
    import torch
    data=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def load_witness(packet, manifest, corpus, split):
    import torch
    from safetensors.torch import load_file
    from panel_corpus import load_token_records
    file=regular(Path(packet)/(split+".safetensors"))
    desc=manifest["files"][file.name]
    need(file.stat().st_size==desc["bytes"] and sha256_file(file)==desc["sha256"], "replay split bytes differ")
    record=manifest["splits"][split]
    values=load_file(str(file),device="cpu")
    need(set(values)==set(record["tensors"]), "replay tensor inventory differs")
    for name,value in values.items():
        spec=record["tensors"][name]
        need(list(value.shape)==spec["shape"] and str(value.dtype)==spec["dtype"]
             and tensor_hash(value)==spec["sha256"], "replay tensor hash/shape differs")
    records=load_token_records(corpus,split,full=True)
    need(len(records)==record["records"] and sum(len(r["input_ids"]) for r in records)==record["total_tokens"],
         "replay corpus record census differs")
    check_coordinates(records,*(values[k].tolist() for k in ("global_row","record_ordinal","position_in_record","token_id")))
    x,gamma=values["X"],values["gamma"]
    need(x.dtype==torch.bfloat16 and x.shape==(ROW_HASHES[split]["count"],recipe.HIDDEN)
         and gamma.dtype==torch.float32 and gamma.shape==(len(x),)
         and bool(torch.isfinite(x).all()) and bool(torch.isfinite(gamma).all()) and bool((gamma>=0).all())
         and torch.equal(gamma,gamma.to(torch.bfloat16).float()), "native BF16 route gain/rows differ")
    # Packet raw_H belongs to the old block-128 solver, not a new fit input.
    # The new production block-2048 accumulator is always recomputed.
    return x,gamma


class WitnessRows:
    """Compact storage of exact chronological natural rows, with local indices."""
    def __init__(self, x, gamma, device):
        import torch
        self.x,self.gamma,self.device=x,gamma,device
        self.rows=torch.arange(len(x),dtype=torch.int64)
    def expert(self, expert):
        need(expert==EXPERT,"wrong qualification expert")
        return self.rows,self.gamma
    def select(self, rows):
        import torch
        need(torch.equal(rows,self.rows),"qualification row order changed")
        def chunks(count):
            need(count==len(self.x),"qualification row count changed")
            for block in self.x.split(BLOCK_ROWS):
                yield block.to(self.device)
        return chunks


def qualify(args):
    import torch
    import copy
    from safetensors.torch import save_file,load_file
    from ernie55_flash.identity import fork_identity,committed_files
    from ernie55_flash.routing import recovered_covariance
    from . import forward,run
    from .dataflow import ExpertSource,load_core_layer
    from .experts import ExpertFit,ProjectionBuffers,fit_projection,decode,SUFFIXES
    from .hessian import FastHessianAccumulator

    repo=Path(__file__).resolve().parents[2]
    need(socket.gethostname().split(".")[0].lower()=="maxq"
         and os.environ.get("NVIDIA_TF32_OVERRIDE")=="0" and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")=="0",
         "real MaxQ qualification with explicit IEEE FP32 policy required")
    head=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    need(head==args.producer_sha and not subprocess.check_output(
        ["git","-C",str(repo),"status","--porcelain","--untracked-files=all"],text=True).strip(),
        "exact clean externally approved integrated producer required")
    fork=fork_identity(repo)
    need(fork["revision"]==args.fork_sha and fork["source_tree_sha256"]==args.fork_tree_sha256
         and fork["revision"] != OLD_FORK,"wrong externally approved final fork")
    subprocess.run(["git","-C",str(repo/"third_party/gptqmodel"),"merge-base","--is-ancestor",NUM_FIX_R2,"HEAD"],check=True)
    code=committed_files(repo,*run.NUMERICAL_FILES)
    need(sha256_file(args.corpus/"manifest.json")==CORPUS_SHA
         and args.snapshot.name==recipe.SOURCE_REVISION
         and sha256_file(args.snapshot/"config.json")==recipe.CONFIG_SHA256
         and sha256_file(args.snapshot/"model.safetensors.index.json")==recipe.INDEX_SHA256,"pinned source/corpus differs")
    cfg=read(args.snapshot/"config.json")
    manifest=packet_manifest(args.packet)
    ext=read(regular(args.extension))
    lib=regular(args.extension.parent/ext["library"])
    need(Path(ext["library"]).name==ext["library"] and sha256_file(lib)==ext["sha256"],"extension library differs")
    software=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    bound=binding(producer_revision=head,fork=fork,extension=ext,extension_receipt_sha256=sha256_file(args.extension),
                  code=code,reference=forward.REFERENCE_FILES,software=software)
    output=args.output
    run_parent=Path("/home/tj/Developer/cuteafd/peerswarm.state/caches/ergo-mc-192/run")
    need(output.parent.parent==run_parent and output.is_absolute() and output.resolve()==output and output.parent.is_dir()
         and not any(p.is_symlink() for p in (output,*output.parents))
         and output.name=="down-qualification.json" and output.parent.name.startswith("qualification-80-20-gptqfix-"+fork["revision"][:12]+"-")
         and not any((output.parent/f).exists() for f in (output.name,PAIR_LEAF,SELECTION_LEAF)),
         "qualification must use a fresh task-owned qualification leaf")
    torch.ops.load_library(str(lib))
    free,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(total,free+torch.cuda.memory_reserved())/total)
    family=forward.load_family(args.reference,args.snapshot,"cuda:0")
    module=load_core_layer(family,LAYER)
    norm=module.mlp.experts.post_expert_norm
    need(norm.eps==cfg["rms_norm_eps"]==NORM_EPS,"source native RMS epsilon differs")
    native_norm=tensor_hash(norm.weight[EXPERT])
    need(native_norm==NORM_SHA,"fresh official source norm differs")
    with ExpertSource(family,LAYER) as source:
        native=source(EXPERT)
        native_hashes={k:tensor_hash(v) for k,v in zip(("up_proj","down_proj"),native,strict=True)}
        need(native_hashes==NATIVE_HASHES,"fresh official BF16 native pair differs from frozen witness")
        x,gamma=load_witness(args.packet,manifest,args.corpus,"calibration")
        train=WitnessRows(x,gamma,family.device)
        evidence={k:v for k,v in manifest["splits"]["calibration"]["evidence"].items()
                  if k not in ("raw_hessian_count","raw_hessian_finalized","hessian_storage","accumulation_contract")}
        need(evidence["natural_rows"]==len(x) and evidence["augmented_rows"]==evidence["identity_rows"]==0
             and evidence["selection_xxh3_128"]==SELECTION,"real calibration route evidence differs")
        # Fit exactly one fixed recipe from calibration, then seal bytes and
        # fit metrics before opening heldout. No tuning or candidate search.
        acc=FastHessianAccumulator(recipe.HIDDEN,family.device,block_rows=BLOCK_ROWS)
        chunks=train.select(train.rows)
        for chunk in chunks(len(x)):acc.add(chunk)
        raw=recovered_covariance(acc,evidence)
        new_cov_hash=tensor_hash(raw["H"])
        del acc
        up_values,up,up_metric=fit_projection(NAMES[0],native[0],raw,evidence)
        del raw
        buf=ProjectionBuffers(BLOCK_ROWS,recipe.HIDDEN,4096,family.device)
        worker=SimpleNamespace(norm=norm)
        down_values,down,down_metric=ExpertFit._fit_down_with(
            worker,NAMES[1],native[1],up,train.rows,gamma,evidence,chunks,buf,None,BLOCK_ROWS)
        metrics=[up_metric,down_metric]
        packed={k:v.detach().cpu().contiguous() for k,v in (up_values|down_values).items()}
        pair=output.parent/PAIR_LEAF
        temporary=pair.with_suffix(".partial")
        need(not temporary.exists(),"unexpected prior partial qualification")
        save_file(packed,str(temporary))
        with temporary.open("rb") as f:os.fsync(f.fileno())
        os.link(temporary,pair);temporary.unlink()
        receipt=dict(schema=SCHEMA,status="packed-before-heldout",binding=bound,native_pair_sha256=native_hashes,
                     native_norm_sha256=native_norm,norm_eps=norm.eps,new_up_covariance_sha256=new_cov_hash,
                     calibration_row_hash=ROW_HASHES["calibration"],packed_sha256={k:tensor_hash(v) for k,v in packed.items()},
                     packed_file_sha256=sha256_file(pair),fit_metrics=copy.deepcopy(metrics),
                     reconstruction_sha256=[tensor_hash(v) for v in (up,down)])
        selection=output.parent/SELECTION_LEAF
        atomic_json(selection,receipt)
        before_sha=sha256_file(selection)
        # Score only the actual sealed payload bytes, not an in-memory candidate.
        saved=load_file(str(pair),device="cpu")
        need({k:tensor_hash(v) for k,v in saved.items()}==receipt["packed_sha256"],"sealed packed data differs")
        restored=tuple(decode({s:saved[f"{name}.{s}"] for s in SUFFIXES},w)
                       for name,w in zip(NAMES,native,strict=True))
        need([tensor_hash(v) for v in restored]==receipt["reconstruction_sha256"],"sealed packed decode differs")
        del saved,packed,up_values,down_values,up,down
        # Single original production score against the sealed true native/gain
        # witness; no fitting/metric threshold changes from here onward.
        hx,hg=load_witness(args.packet,manifest,args.corpus,"heldout")
        held=WitnessRows(hx,hg,family.device)
        worker.held=held
        failed=None
        try:
            ExpertFit._score_with(worker,EXPERT,native,restored,metrics,buf,held)
        except ValueError as exc:
            failed=str(exc)
        energy=dict(zip(("up","normalized_down","raw_down"),buf.energy.tolist(),strict=True))
        result=receipt|dict(status="failed" if failed else "passed",preheldout_sha256=before_sha,row_hashes=ROW_HASHES,
                            metrics=metrics,heldout_energies=energy,detail=failed)
        if not failed:check_pair_metrics(metrics,energy,norm.eps)
        need(sha256_file(pair)==receipt["packed_file_sha256"] and sha256_file(selection)==before_sha,
             "frozen packed qualification changed")
        atomic_json(output,result)
        if failed:raise ValueError(failed)
        validate_receipt(output,sha256_file(output),bound,norm_eps=norm.eps)
        print(json.dumps(dict(status="passed",receipt=str(output),sha256=sha256_file(output),
                              metrics=metrics),sort_keys=True),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","reference","corpus","extension","packet","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("producer-sha","fork-sha","fork-tree-sha256"):
        p.add_argument("--"+name,required=True)
    args=p.parse_args()
    import torch
    with torch.inference_mode():
        qualify(args)

if __name__=="__main__":main()
