# CorvusAgent V3.3 — Execution Engine (experimental)

Run a fixed pytest command over an explicitly reviewed, bounded copy of
selected Python files. Do not execute generated code. The model has no
execution tool and cannot approve a run. The operator must independently
review every source, test, dependency and the local image.

Requires Linux with a trusted local Docker daemon at /var/run/docker.sock
and a trusted image containing /usr/local/bin/python and pytest. Prepare
the image yourself; use its exact local sha256 image ID, not a mutable tag.
The engine never installs dependencies, builds images, or pulls images.
Image-declared volumes are rejected. There is no host execution fallback.

```sh
corvuscode execute preview --repo . --file main.py --file test_main.py --test test_main.py --image sha256:YOUR_LOCAL_IMAGE_ID > execution.json
corvuscode execute run --repo . --file main.py --file test_main.py --test test_main.py --image sha256:YOUR_LOCAL_IMAGE_ID --preview execution.json --approve REVIEWED_SHA256
```

Replace the placeholders with actual values. The approval digest binds the
resolved checkout, all source hashes, ordered test paths, image ID, runner
command-template hash and policy. It is an integrity binding, not authentication. Run
revalidates the same bytes and stages them outside the checkout. The
original repository, Git metadata, host credentials and Docker socket are
not mounted. Only approved Python files (maximum 12, 16 KiB each) are
copied. Select explicit test_*.py files; missing dependencies are not
discovered automatically. Pytest uses a fixed invocation, no conftest or
third-party plugin autoload, and no caller-supplied arguments.

## Isolation and evidence

The container is configured with no network, a read-only root filesystem
and source bind mount, non-root UID/GID 65534, no added capabilities,
no-new-privileges, 256 MiB memory/swap total, one CPU, 64 processes and
a 16 MiB temporary filesystem. The client bounds output and wall time
(1–120 seconds for the test invocation, plus bounded setup/cleanup).
Container cleanup is attempted even after failure or timeout. No host
shell is invoked; no generated source is executed on the host.

The JSON result contains exit code, source hashes and bounded JUnit XML,
its SHA-256 and test counts. PASS requires a successful process with
nonempty valid JUnit and no failures/errors/skips; skipped tests yield
PARTIAL and failures BLOCKED. Missing or invalid evidence cannot pass.
Errors such as timeout or Docker unavailability raise instead of falling
back. The XML may include source/test details; keep results private.
The Verification Engine can compare the returned XML against a baseline
from an independently reviewed equivalent run. Extract junit_xml to a
separate file, without overwriting source.

## Trust boundary

This is defense in depth for reviewed code, not a sandbox certified for
hostile or model-generated programs. Docker shares the host kernel;
daemon access is privileged. Resource enforcement depends on Docker and
host configuration. A daemon failure may prevent cleanup; inspect the
named container if removal fails. Do not run this on a sensitive host
or with an untrusted daemon/image. Prefer a disposable VM and independent
review before extending the execution boundary. No remote Docker context
or arbitrary commands are accepted. No claim is made of complete
isolation, authenticated JUnit provenance or automatic code correctness.

A separate CI workflow builds a test image from Python and pytest and
runs an original reviewed fixture to check real execution, read-only
source, non-root UID, network interface scope, environment and mount
boundaries. It is a smoke test, not a security audit.
