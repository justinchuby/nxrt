# nxrt-hub

Follow [RULES.md](../../RULES.md), especially Rules 1, 7 and 11.

## Owns
- Transport-independent Hub identity, bounded listings, immutable file plans, integrity checks and content-addressed local file installation.
- Shared validation for serving and native clients.

## Does not own
- HTTP, authentication, background scheduling, user consent, graph or tokenizer decoding, variant ranking, execution or UI.

## Dependency boundary
- Leaf library with no workspace dependencies. Format-specific selection stays in model I/O. Callers grant an application-private storage root and choose limits.
