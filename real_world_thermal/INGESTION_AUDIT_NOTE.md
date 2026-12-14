This branch contains the corrected CSV reader that filters BMC records before DataFrame construction and writes bmc_preparation_audit.json with per-file outcomes. This note exists to make the validation change auditable; it does not represent experimental results.

Latest validation includes duplicate-column protection and AAU delimiter/header normalisation. See bmc_preparation_audit.json and aau_preparation_audit.json for file-level audit evidence.
