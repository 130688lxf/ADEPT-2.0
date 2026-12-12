# Update the existing ADEPT-2.0 GitHub repository

The repository `130688lxf/ADEPT-2.0` already exists. Do not create another repository and do not run `git init` again.

1. Download the new `ADEPT_System_v2.0.0.zip` archive and extract it to a temporary folder.
2. Copy the contents of the extracted `ADEPT_2.0.0` directory into the existing local Git working directory. Replace matching project files, but do not delete the existing `.git` directory.
3. Open Git Bash in the existing local repository directory and run:

```bash
git status
git add -A
git commit -m "Integrate ADEPT 2.0 advanced results and reporting"
git push origin main
```

4. After confirming the updated files are visible on GitHub, optionally create the release tag:

```bash
git tag -a v2.0.0 -m "ADEPT 2.0.0 integrated research release"
git push origin v2.0.0
```

Do not publish a formal GitHub Release until the authors have reviewed the software scope and selected an appropriate software license.
