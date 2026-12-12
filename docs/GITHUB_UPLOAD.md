# Publish ADEPT 2.0 to a New GitHub Repository

## Recommended: GitHub Desktop

1. Download and extract the ADEPT 2.0 ZIP archive.
2. Open GitHub Desktop and sign in to your GitHub account.
3. Select **File -> Add local repository** if you already created an empty local repository, or select **File -> New repository** and choose the extracted ADEPT project folder as the local path.
4. Create a new public repository on GitHub named `ADEPT-2.0` (or another name you prefer). Do not reuse the old v1.1.0 repository.
5. In GitHub Desktop, publish the local repository to GitHub.
6. Check that `README.md`, `app.py`, `mating_engine/`, `image_phenotyping/`, `config_templates/`, `docs/`, and `tests/` are visible on the GitHub page.
7. Keep the `workspace/`, user datasets, checkpoints, and run outputs out of the repository. The included `.gitignore` excludes common runtime and study-data files.

## Alternative: Git command line

Open a terminal in the extracted `ADEPT_2.0.0` folder and run:

```bash
git init
git add .
git commit -m "Initial ADEPT 2.0 integrated prototype"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/ADEPT-2.0.git
git push -u origin main
```

Replace `YOUR_ACCOUNT` with your GitHub username and create the empty repository first. Do not paste a password or access token into the source code.

## Important

- Upload the **extracted project contents**, not only the ZIP file, so that GitHub can display the source tree and README.
- Do not upload study genotypes, phenotypes, images, masks, checkpoints, or private result files to a public repository.
- This package is labelled `2.0.0-preview.1`; keep the preview label until the remaining integration and regression work is completed.

For updating the already-created `130688lxf/ADEPT-2.0` repository with a newer package, follow `GITHUB_UPDATE.md`. Do not run `git init` again in the existing local repository.
