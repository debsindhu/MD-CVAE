# Before public release

- [ ] Confirm authors, copyright owner, funding and acknowledgments.
- [ ] Obtain institutional software release and manuscript-related approvals, where applicable.
- [ ] Choose an approved license and add the actual LICENSE file; check third-party attribution obligations.
- [ ] Complete manuscript citation, DOI, data availability and corresponding-author information; create CITATION.cff only with verified metadata.
- [ ] Verify raw data access and exact manuscript figure reproduction. Archive appropriate input data/checksums and weights through an approved repository.
- [ ] Review legacy notebooks and source for confidentiality and third-party code rights.
- [ ] Resolve historical environment and execute modern TensorFlow integration tests; confirm GitHub Actions passes.
- [ ] Review the documented scientific changes and determine which implementation supports manuscript claims.
- [ ] Add `docs/assets/social-preview.png` in GitHub Settings → Social preview (upload manually).
- [ ] Create a release tag and archive via a DOI service if appropriate.

Create an empty GitHub repository (private until approval), then from the extracted root:

```bash
git init -b main
git add .
git status
git commit -m "Organize MD-CVAE research software"
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Suggested repository name: `MD-CVAE`. Suggested description: Convolutional variational autoencoder workflows for molecular dynamics distance matrices and conformational latent-space analysis.
