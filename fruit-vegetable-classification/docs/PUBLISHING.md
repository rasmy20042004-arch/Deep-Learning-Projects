# Publishing checklist

- Review ownership of source code, dataset terms and the right to publish plots/reports derived from third-party data.
- Keep `data/`, `runs/`, virtual environments and model checkpoints out of Git; the `.gitignore` covers them.
- No software license was supplied; choose one yourself if you own the code and want to grant reuse rights. Dataset terms remain separate.
- The optional private local-assets bundle is for local reproduction; do not upload it to a public repository unless redistribution is authorized.
- Historical results are under `results/`; new training runs use `runs/` so they cannot overwrite archived metrics.

The original DOCX report is preserved unchanged; review embedded example images and document metadata before public upload.
