# Upload to GitHub

1. Extract this ZIP.
2. Create a private empty repository named MD-CVAE at https://github.com/new.
3. Open Terminal in the extracted MD-CVAE folder and run:

```bash
git init -b main
git add .
git commit -m "Initial manuscript companion release"
git remote add origin https://github.com/YOUR_USERNAME/MD-CVAE.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username or organization. Authenticate when prompted.

For the social preview, open Settings > General > Social preview and upload docs/assets/social-preview.png. The README displays the same image automatically.

Before making public, complete docs/RELEASE_CHECKLIST.md, including software release approval, licensing, citation and scientific validation.
