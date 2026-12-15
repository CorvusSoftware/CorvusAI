# Core boundaries

Risk: STANDARD. Move the only application-dependent training pilot into an
optional experiments package. Keep its explicit public symbols and module
CLI available from the legacy path; preserve its implementation and reports.
P0: clean interpreter imports core without applications; legacy exports and
both pilot command help paths; existing plain-text and contextual chain tests.
P1: Ruff and full Python CI, new contextual workflow command. Keep new
project configuration and datasets for separate changes.

