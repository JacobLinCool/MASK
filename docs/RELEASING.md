# Releasing MILK Transcribe

MILK Transcribe's direct-download release is an Apple Silicon `arm64` app distributed as
a Developer ID-signed, notarized, and stapled ZIP and DMG through GitHub
Releases. A strict `vX.Y.Z` tag supplies `CFBundleShortVersionString`; the
GitHub Actions run number supplies `CFBundleVersion`.

Project generation is intentionally pinned to XcodeGen `2.45.4`; changing that
version is a reviewed release-infrastructure change.

The pipeline deliberately has separate trust boundaries:

1. CI tests the locked Swift package graph and builds the app on fresh
   `macos-26` arm64 runners.
2. The protected `release` environment exposes Apple credentials only to the
   signing/notarization job, which has no GitHub Releases write permission.
3. A separate job downloads and verifies the attested artifacts, creates a
   draft Release, verifies its complete asset set, and only then publishes it.

## GitHub environment and repository rules

Create an environment named `release`, add a required reviewer, restrict it to
protected release tags, and store the Apple secrets below in that environment.

Also configure repository rules:

- Protect `main` and require both CI checks: `Swift tests` and
  `App build and automation checks`.
- Protect the `v*` tag namespace so only release maintainers can create,
  update, or delete tags.
- Require CODEOWNERS review for workflow, release-script, project-signing, and
  entitlement changes.
- Enable immutable GitHub Releases after verifying the first release.

Workflow ancestry validation is defense in depth; it does not replace these
GitHub-side protections.

## Release environment secrets

| Secret | Value |
| --- | --- |
| `APPLE_TEAM_ID` | Ten-character team ID expected in the final signature |
| `DEVELOPER_ID_CERT_P12_BASE64` | Base64 Developer ID Application certificate export |
| `DEVELOPER_ID_CERT_PASSWORD` | Password for the `.p12` |
| `AC_API_KEY_P8_BASE64` | Base64 App Store Connect API private key dedicated to notarization |
| `AC_API_KEY_ID` | App Store Connect API key ID |
| `AC_API_ISSUER_ID` | App Store Connect issuer ID |

The workflow generates a one-run keychain password, writes credentials only
under `RUNNER_TEMP` with `umask 077`, and removes both files and keychain in an
`always()` cleanup step.

Encode binary credentials without placing their contents in shell history:

```sh
base64 -i DeveloperIDApplication.p12 | pbcopy
base64 -i AuthKey_KEYID.p8 | pbcopy
```

Paste each clipboard value into its matching environment secret.

## Publish a release

Run the complete local gates before tagging:

```sh
make check
```

Commit and push the exact source to release, then create a strict semantic
version tag:

```sh
git tag v1.0.0
git push origin main
git push origin v1.0.0
```

The tag must point to a commit contained in `origin/main`. The workflow will:

1. Run Swift tests and an independent Xcode app build.
2. Build an exact-arm64 app using the checked-in `Package.resolved`.
3. Apply Developer ID signing, Hardened Runtime, a secure timestamp, and only
   the reviewed audio-input entitlement.
4. Reject `get-task-allow`, a wrong Team ID, wrong version/build, missing MLX
   Metal resources, or missing server resources.
5. Notarize the app archive, staple and Gatekeeper-assess the app, then rebuild
   the ZIP around the stapled app.
6. Sign, notarize, staple, and Gatekeeper-assess the DMG separately.
7. Generate and verify `SHA256SUMS`, add GitHub build provenance attestations,
   and transfer the artifacts to a no-Apple-secrets publishing job.
8. Publish only after the draft Release contains exactly the DMG, ZIP, and
   checksum manifest.

The Xcode build skips interactive plugin and macro trust prompts only for the
dependency graph frozen by `Package.resolved`. The currently pinned
`mlx-swift` `CudaBuild` plugin has been reviewed and is a no-op on macOS; the
currently pinned `mlx-swift-lm` Hugging Face macros have also been reviewed and
perform only deterministic SwiftSyntax expansion. A lockfile change therefore
requires these executable build dependencies to be reviewed again.

Published releases are treated as immutable. A failed run may resume its draft
and replace draft assets, but it will never overwrite an already published
release.

## Local packaging validation

Without credentials, this exercises the complete build, bundle-resource,
architecture, entitlement, ZIP, DMG, and checksum path:

```sh
APP_VERSION=1.0.0 BUILD_NUMBER=1 make package
(cd dist && shasum -a 256 -c SHA256SUMS)
```

The output includes `dist/VALIDATION_ONLY`; those artifacts must not be
published.

For a local notarized package, first create a notarytool profile:

```sh
xcrun notarytool store-credentials milk-transcribe-notary \
  --key /secure/path/AuthKey_KEYID.p8 \
  --key-id KEYID \
  --issuer ISSUER_ID
```

Then run:

```sh
APPLE_TEAM_ID=ABCDE12345 \
APP_VERSION=1.0.0 \
BUILD_NUMBER=1 \
SIGN_IDENTITY="Developer ID Application: NAME (ABCDE12345)" \
NOTARY_PROFILE=milk-transcribe-notary \
  make package
```

Successful distribution output contains:

```text
dist/MILK Transcribe-1.0.0-macOS-arm64.dmg
dist/MILK Transcribe-1.0.0-macOS-arm64.zip
dist/SHA256SUMS
```

Verify GitHub provenance after downloading a release:

```sh
gh attestation verify MILK Transcribe-1.0.0-macOS-arm64.dmg \
  --repo JacobLinCool/MASK
```

## Scope

This pipeline covers notarized GitHub direct downloads. It intentionally does
not copy Resonance's Mac App Store job or App Sandbox entitlements: MILK Transcribe's
localhost server, file access, model storage, and audio capture require a
separate App Store design and validation effort.
