# Attested release isolation

The production gateway and validator are not release builders. The legacy
`gateway` and `validator` evidence domain names remain stable schema identifiers.
They do not identify hosts or grant access. Each domain still needs three clean
builds of each physical role, and all six measurements must agree.

Workflow jobs, source selection, toolchain pinning and the artifact boundary are
owned by `.github/workflows/attested-v2-release.yml`, `.github/scripts/` and
`tests/test_attested_*.py`. Source configuration alone does not prove that the
external runner, environment and IAM controls are configured.

## Release admission

Release publication must remain unavailable until all of these checks pass:

1. A repository administrator configures the `attested-release` environment.
   It permits only `main` and requires manual approval from a configured reviewer.
   The initiating user may approve when listed as a reviewer. Administrator
   bypass remains disabled.
2. Builder B runs on a fresh RunsOn Linux x64 runner in the existing dedicated
   `leadpoet-ci` account `899952150628`, separate from production `493765492819`.
   Its release runner label is
   `runs-on=<run-id>-attested-v2-b-<attempt>/runner=attested-v2-isolated/spot=false/retry=false`.
   The repository's `.github/runs-on.yml` defines the release-only runner with
   no cache extras, persistent disk, SSH or inherited runner/image hooks.
   It uses no `pool=` selector. Runtime guards reject warm-pool/sticky-disk/EFS
   markers, external cache brokers and Docker registry mirrors before a build.
   Check stack mandatory extras and the inherited `ubuntu24-full-x64` image
   definition separately; local configuration does not prove their absence.
   Check the installation, main-workflow restriction, repository access and
   network/IAM boundaries. The existing leadpoet-site installation does not
   prove access for this repository. The build helper checks its AWS account
   before historical source runs, then clears inherited AWS credential settings.
   Do not substitute either production host or a GitHub runner for Builder B.
3. A separate fresh GitHub-hosted publisher uses a short-lived GitHub OIDC role.
   Its trust permits only this repository's approved release workflow on `main`
   and the protected environment. Environment-only default OIDC subjects omit
   the branch. Enforce the branch in environment rules and bind the workflow/ref
   in a reviewed custom subject before enabling publication.
4. The role can read and create only
   `s3://leadpoet-attested-v2-artifacts-493765492819/attested-v2/releases/*`.
   Its only required object actions are `s3:GetObject`, `s3:PutObject`, and
   `s3:PutObjectRetention` for the existing COMPLIANCE retention headers.
   It has no production host, secret, IAM, deletion or bucket-policy authority.
   Check bucket Object Lock and policy requirements before granting access.
5. Remove the production hosts' corresponding publication authority after the
   replacement path is proved. An inactive runner service alone is not IAM
   isolation.

Do not enable publication through a repository variable alone. The external
environment, OIDC trust, runner restrictions and actual reproduction must be
verified first. Do not add a production-host fallback.

## Builder traps

- The installed `init`, `linuxkit` and `nsm.ko` differ from the upstream 1.4.2 Git
  tag. Do not replace them with the upstream tag's files during reproduction.
- Do not source Nitro env.sh: it attempts to load a kernel driver.
- Never run production reclamation or memory
  cleanup scripts on an isolated builder as a substitute for sizing it.
- Do not restart or replace the serving enclave
  to make its measurement match the reproduction.
- Artifact JSON and a green workflow do not
  prove that either builder was isolated; retain external runner/account evidence.
