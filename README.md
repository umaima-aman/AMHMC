 <div align="center">

# Out-of-Distribution Detection via Efficient Outlier Synthesis

### AMHMC

<p>
  <img src="https://img.shields.io/badge/AMHMC-Research%20Framework-374151?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Domain-Out--of--Distribution%20Detection-475569?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Approach-Efficient%20Outlier%20Synthesis-64748b?style=for-the-badge" />
</p>

</div>

---

## Abstract

Deep neural networks can produce confident predictions for inputs that do not belong to their training distribution. Reliable out-of-distribution (OOD) detection is therefore essential for deploying these models in unfamiliar environments.

This project presents **AMHMC**, an approach to OOD detection through efficient outlier synthesis. Rather than depending exclusively on naturally occurring OOD examples, the framework explores the generation of informative synthetic outliers to support representation learning and improve the separation between in-distribution (ID) and OOD samples.

The framework is evaluated using CIFAR-10 and CIFAR-100 as in-distribution datasets, with SVHN, MNIST, Places365, and DTD used as out-of-distribution datasets. The objective is to investigate whether efficient outlier synthesis can improve OOD detection while maintaining reliable in-distribution classification.

---

## Dataset Availability

The experiments use the following publicly available datasets.

### In-distribution datasets

**CIFAR-10 and CIFAR-100**

https://www.cs.toronto.edu/~kriz/cifar.html

### Out-of-distribution datasets

**SVHN — Street View House Numbers**

http://ufldl.stanford.edu/housenumbers/

**MNIST — Handwritten Digit Dataset**

https://www.openml.org/d/554

**Places365 — Scene Recognition Dataset**

http://places2.csail.mit.edu/download.html

**DTD — Describable Textures Dataset**

https://www.robots.ox.ac.uk/~vgg/data/dtd/

Download the datasets from their respective sources and organize them according to the directory structure.

---

## Getting Started

### 1. Clone the repository

```bash
git clone <AMHMC_REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare datasets

Download the required ID and OOD datasets using the links provided in the Dataset Availability section.

Ensure that the datasets are placed in the directories expected by the experiment scripts.

---

## Starting an Experiment

AMHMC experiments are organized into separate training and evaluation scripts.

### Training

To train the AMHMC model using CIFAR-10:

```bash
sh scripts/ood/amhmc/train/cifar10_train_amhmc.sh
```

### Evaluation

After training, evaluate the trained model using:

```bash
sh scripts/ood/amhmc/test/cifar10_test_amhmc.sh
```

Evaluation outputs are saved in:

```text
./results
```

---

## Experimental Evaluation

The framework is evaluated across multiple ID/OOD dataset combinations.

- **In-distribution classification:** Measures classification performance on ID samples.
- **OOD detection:** Evaluates the ability to distinguish ID samples from OOD inputs.
- **Detection metrics:** Reports relevant OOD detection metrics across different dataset combinations.

Numerical results should be reported from the corresponding experiment outputs.

---

## Reference Code

This project is related to the original HamOS implementation:

https://github.com/Fir-lat/HamOS_OOD

AMHMC is maintained as a separate implementation with its own experiment scripts and outlier-synthesis workflow.

---

## Acknowledgements

We acknowledge the original HamOS project and the broader research community for their contributions to out-of-distribution detection and outlier-synthesis research.


