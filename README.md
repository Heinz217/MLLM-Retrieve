# MLLM-Retriever

This repository contains the code for the ACL ARR 2026 submission: 
**"Generative Giants, Retrieval Weaklings: Why do Multimodal Large Language Models Fail at Multimodal Retrieval?"**

## Installation

```bash 
conda create -n MLLM-Retrieve python=3.10 -y
conda activate MLLM-Retrieve

pip install -r requirements.txt

pip install ninja

cd MLLM-Retrieve
```

## SAE Training Process

### Data Preparation

Download the COCO dataset from https://huggingface.co/datasets/lmms-lab/COCO-Caption.

After downloading the data, organize the data in `./coco-caption` as follows:

```bash 
.
├── val-00000-of-00013.parquet
├── val-00001-of-00013.parquet
├── val-00002-of-00013.parquet
├── val-00003-of-00013.parquet
├── val-00004-of-00013.parquet
├── val-00005-of-00013.parquet
├── val-00006-of-00013.parquet
├── val-00007-of-00013.parquet
├── val-00008-of-00013.parquet
├── val-00009-of-00013.parquet
├── val-00010-of-00013.parquet
├── val-00011-of-00013.parquet
└── val-00012-of-00013.parquet
```

### Training SAEs

Our SAE training implementation is based on https://github.com/KempnerInstitute/overcomplete.

We currently support the training SAEs on Qwen2-VL-7B-Instruct, Qwen3-VL-8B-Instruct, paligemma2-3b-mix-224 and Chameleon-7B.

To start training:

```bash 
sh sae_train/qwen2_sae_train.sh
```

## MLLM as Retriever Evaluation

### Data Preparation

Download the test set of M-BEIR benchmark from https://huggingface.co/MRBench.

After downloading all of them, organize the data in `./M-BEIR`. For example:

```
./mbeir_cirr_task7/
├── README.md
├── corpus-00000-of-00001.parquet
├── gitattributes
├── qrels-00000-of-00001.parquet
└── query-00000-of-00001.parquet
./mbeir_infoseek_task6
├── README.md
├── corpus-00000-of-00001.parquet
├── gitattributes
├── qrels-00000-of-00001.parquet
└── query-00000-of-00001.parquet
./mbeir_mscoco_task4
├── README.md
├── corpus-00000-of-00001.parquet
├── gitattributes
├── qrels-00000-of-00001.parquet
└── query-00000-of-00001.parquet
...
```

### Evaluation

To start evaluating:

```bash 
sh retrieve/qwen2_re.sh
```

## Acknowledgements

Many thanks to the code bases from https://github.com/Code-kunkun/LamRA and https://github.com/KempnerInstitute/overcomplete.
