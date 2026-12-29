# Security Policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub Security
Advisories: open the repository's **Security** tab and choose
**Report a vulnerability**
(<https://github.com/lgy1027/intentkit/security/advisories/new>).
Do not open a public issue for a security problem, and do not
include real secrets, user utterances, or production state in a
report — a minimal reproduction with synthetic data is enough.

You should get an acknowledgement within a few days. Fixes land
on the development branch first and are noted in `CHANGELOG.md`;
please give us a reasonable window to ship a fix before public
disclosure.

## Scope notes

intentkit is a library: the host application owns authentication,
rate limiting, and where logs/state are stored. The security
boundaries the framework itself maintains — state HMAC signing,
adapter refusal to serve unsigned state, log masking by default,
ReDoS screening of taxonomy patterns, bounded endpoint reads —
are documented in [the integration guide](docs/INTEGRATION.md) and [the state contract](docs/MULTI-TURN.md).
Reports that a documented host responsibility (e.g. exposing the
WSGI adapter to the public internet without a gateway) is unsafe
are welcome as documentation issues, but they are not framework
vulnerabilities.
