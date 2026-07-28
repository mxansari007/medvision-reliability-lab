# Data directory

Raw PathMNIST files are downloaded into `data/raw/` and ignored by Git:

```bash
medvision-audit download --output data/raw/pathmnist.npz
```

The downloader validates the official MD5 digest
`a8b06965200029087d5bd730944a56c1`. Do not commit the `.npz` file or derivative
images. PathMNIST is CC BY 4.0; see `docs/DATA_CARD.md` and the upstream terms.
