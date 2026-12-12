"""Immutable placement groups and two-view sets. No implicit store or current link."""

JOBS = "scripts/build/placement-jobs.json"
PMUL_IMPORTER = "scripts/build/import-pmul-aot.py"
PMUL_VERIFIER = "scripts/build/verify-sparkinfer-source.py"  # verified_authority subprocess
PMUL_MODULES = (PMUL_IMPORTER, PMUL_VERIFIER, "scripts/build/package-pmul-programs.py",
                "scripts/qualify/deepseek_v41/inspect-cute-object.py", "scripts/build/kernel-records.py")
