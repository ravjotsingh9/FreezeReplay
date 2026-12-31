# Changelog

All notable changes to FreezeReplay are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

First version of FreezeReplay (`freezereplay` package, version `0.1.0`).

### Added

- **SDK adapters and decorators**: `freezereplay.openai.wrap` and `freezereplay.anthropic.wrap` for sync and async clients, `freezereplay.litellm.wrap` for Gemini and other providers through LiteLLM, plus `@freezereplay.tool` and `@freezereplay.agent`. Every setting that can change a model's answer is compared, and a replayed response has every recorded field.
- **Python and pytest**: In-process `freezereplay.check()`, and a pytest plugin with the `freezereplay_check` fixture, `frozen_cases()`, and `--freezereplay-update`.
- **CLI commands**: `freezereplay check`, `freezereplay freeze`, and `freezereplay compare`, plus `freezereplay check --json` for machine-readable verdicts (with human output and agent stdout redirected to stderr) and `freezereplay check --update` to record again in one command.
- **Recording**: Public OpenTelemetry recording helpers (`record_run`, `setup_tracing`, `attr_value`, `write_run`, `decode_attribute`, `SCHEMA_VERSION`) capturing GenAI span trees (`freezereplay.run.v1`), including attachment to an existing `TracerProvider`. A tool value that cannot be stored stops the recording, not the tool.
- **Freezing**: Conversion from live run files to frozen runs (`freezereplay.frozen.v2`) that store each message once, with saved paths and parallel-call group detection; refuses recordings with no model or tool calls and task IDs that escape the frozen runs directory.
- **Replay**: Deterministic replay against frozen runs for both synchronous and `async def` agent entry points, preserving empty or non-text final answers, re-raising recorded tool errors, comparing `gen_ai.system_instructions` and `gen_ai.tool.definitions`, and failing if an agent calls `sys.exit`. Calls from worker threads without a context are answered from the recording too, or refused if they could belong to more than one run.
- **Comparison and policy**: Span tree normalization and comparison (`freezereplay.compare.v1`), strict-by-default policy evaluation (`freezereplay.policy.v1`) via `freezereplay.yaml` (or JSON) with unknown-key rejection, `allowed_changed_fields`, and token/cost limits via `--reference` on run files. Token counts cover model and tool calls only.
- **Changing values**: The opt-in policy setting `changing_values` lets a check ignore values that change on every run: `date`, `time`, `uuid`, and patterns of your own. The result says how many were ignored.
- **Input validation**: PyYAML-based parsing for policy files and agent configs (`freezereplay.agent.v1`), protection against replay output paths that collide with check inputs, and run-file validation in `compare` and `--reference`.
- **Redaction**: Modular `freezereplay.redact` package (`Redactor`, `Rules`, `load_rules`, `RedactionError`) with built-in secret-field, email, and credential-format rules (including Slack app, SendGrid, DigitalOcean, and Perplexity keys), custom `redact_*` policy rules, and a pre-write final scan.
- **Type hints**: The package includes its type hints (`py.typed`).
- **Examples and docs**: Offline refund agent demo (`examples/refund/`), an example that records and replays the open-source HolmesGPT agent on a real Kubernetes cluster (`examples/holmesgpt/`), and documentation (`docs/guide.md`, `docs/recordings.md`, `docs/architecture.md`, `docs/glossary.md`).
