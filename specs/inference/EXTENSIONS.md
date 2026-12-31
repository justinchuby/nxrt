# Independently versioned capabilities

**Target contract · v3** · [Core](../INFERENCE_METADATA.md) · [Contract index](../contracts/README.md)

A contract is identified by its boundary and exact `namespace.name@revision`.
A provider advertisement is evidence for that boundary only. Do not select
the nearest revision, try parsers in sequence or infer support from a model
name. Multiple providers may implement one contract. A package cannot
install a provider or grant privileges.

| Declaration | Scope | If unavailable |
| --- | --- | --- |
| `components.*.host` | Every invocation reaching that step, including possible branch arms | Exclude dependent entries |
| `interfaces.*.contract` | Application driver, optional by default | Exclude the interface, or block package admission if required |
| Output `protocol` | Delivery of that output | Exclude dependent entries |
| Top-level `extensions` | Map keyed by identity, each value containing typed `parameters` and optional `requirement` | Required by default across the package. An optional entry may be ignored only if omission preserves the reference behavior. |

Reject duplicate declaration keys. An identity-keyed map such as
`extensions` can define each identity once. References are reusable.
Different interface keys may use the same driver revision with different
bindings and parameters, as in the four audio views of
[ACE Music](../../examples/inference_metadata/v3/29-ace-music-package.yaml).
Validate and cache each binding independently. Validate recognized parameter
schemas even for optional declarations. Unknown optional payloads remain
inert and unavailable. Do not use their contents to justify an optimization,
initialize a required value, grant authority or skip validation.

A published revision must specify its fields and defaults, permitted
values, role signatures, effects, asset identities, observable behavior,
error cases and positive and negative fixtures. Resolve these checks into
typed data before use. Changing units, defaults or observable semantics
requires a new revision. Keep the metadata wire revision, graph opsets
and contract revisions independent.

**Portability test.** Freeze a reader. Author a new model using familiar
operators, a new function body and a direct projection. It must run with
no model registration. Add an unknown optional driver and repeat. Make it
required and expect rejection with its identity. Change a known parameter
to an invalid type and expect a field-specific error even when optional.
