# Security Policy

## Reporting a Vulnerability

Please do **not** open a public issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's private vulnerability reporting on this repository's **Security** tab (`Security` → `Report a vulnerability`).

Include as much detail as is safe to share:

- the affected FreezeReplay version or commit SHA
- steps to reproduce the issue (using fake/redacted data, never real secrets)
- the impact you observed or expect

## In Scope

We welcome reports involving:

- **Redaction bypasses** in built-in credential formats, secret fields, emails, or the pre-write final scan
- **Secret leaks** (for example, unredacted values appearing in written files, error messages, logs, or `check --json` output)
- **Path traversal** when reading or writing runs, frozen runs, configs, or policy files
- **Parser DoS** when parsing YAML, JSON, run files, or frozen runs
- **Unintended live calls during replay** where a call routed through FreezeReplay hits a live model or tool instead of replaying from the frozen recording

## Non-Goals and Known Limits

- **Frozen runs are not tamper-evident.** They have no cryptographic digest or signature. Review changes to frozen runs in Git.
- **Automated redaction is best-effort.** It cannot catch every secret, name, phone number, or piece of personal data. Human review of every recording before committing it remains required.
- **Network isolation is not enforced.** Only model and tool calls routed through FreezeReplay are replayed; code inside your agent or tools can still access the network.
