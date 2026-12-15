# Findings

V2.0 CI #223 passed 174 tests. Reuse agent_runtime approved_files and capture
rather than creating a second filesystem policy. Approval digest is an integrity
binding, not authentication. One-file staging avoids multi-file rollback complexity.
Stable local checkout required; races and special metadata are not fully handled.
Local GitHub clone remains unavailable (DNS failure).
