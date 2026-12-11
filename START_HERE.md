# Three GitHub-ready ML repositories

Each subfolder is an independent repository. Create three empty repositories on GitHub using the folder names. Open a terminal inside the desired folder:

```bash
git init
git add .
git commit -m "Initial project release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/REPOSITORY_NAME.git
git push -u origin main
```

Do not upload the top-level portfolio ZIP as a file. Extract it first. Review `docs/PUBLISHING.md` and pick a code license only if you own the code. The separate local-assets ZIP mirrors the repository folder names; extract it alongside these folders to restore ignored checkpoints and local processed data. Original raw datasets were absent from all three input archives. The historical baseline for HAR has results and a checkpoint but no original training code. Original duplicates, nested output archives and Python cache files were not copied. No metrics were invented or retrained. The source code has been reorganized and path references made portable, with small CLI adjustments; core model/training algorithms were retained.
