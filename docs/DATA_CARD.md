# Data card: PathMNIST

## Source and task

PathMNIST is the nine-class colorectal histopathology subset of
[MedMNIST](https://github.com/MedMNIST/MedMNIST). MedMNIST describes:

- 89,996 training patches;
- 10,004 validation patches;
- 7,180 test patches;
- RGB images resized to 28×28 pixels;
- tissue labels from adipose through colorectal adenocarcinoma epithelium.

Training and validation originate from NCT-CRC-HE-100K. The official test split is
CRC-VAL-HE-7K from a different clinical centre. This project preserves those split
roles and does not reshuffle test observations into training.

## Acquisition and integrity

The downloader uses the official Zenodo URL and MD5 recorded by MedMNIST:

- URL: `https://zenodo.org/records/10519652/files/pathmnist.npz?download=1`
- MD5: `a8b06965200029087d5bd730944a56c1`

Raw and derived image files are excluded from Git.

## Licence

- PathMNIST data: CC BY 4.0
- MedMNIST repository code: Apache-2.0
- This repository's independent code: MIT

Users must cite MedMNIST and the original source dataset as required upstream. A code
licence does not grant a licence to a dataset.

## Intended use

- reproducible medical-image classification research;
- class-imbalance and probability-calibration experiments;
- external-centre and controlled-corruption stress analysis;
- teaching trustworthy evaluation practices.

## Out-of-scope use

- clinical diagnosis, treatment, prognosis, or triage;
- claims of clinical safety or generalisation;
- patient-level inference (the samples are image patches);
- demographic fairness conclusions without demographic metadata.

## Limitations

- 28×28 patches remove much histological detail and slide context.
- Patch labels and sampling may not represent deployment prevalence.
- The different-centre test is one particular shift, not all laboratories.
- Appearance clusters have no validated clinical meaning.
- Upstream label, acquisition, and selection biases remain.
