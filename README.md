# Ask Before You Look: A conversational multi-level pathology segmentation framework

**COMPASS** combines natural-language instructions with features from multiple
layers of SAM to segment tumor tissue and cell nuclei. For tumor segmentation,
**Ask Before You Look (ABYL)** checks whether the tumor is present before
generating a mask.

[![COMPASS pipeline: tumor-presence verification, multi-level feature fusion, mask prediction, and a textual rationale](imgs/figures/Pipeline.png)](imgs/figures/Pipeline.png)

## Data sources

| Dataset | Task | Train | Validation | Test |
|---|---|---:|---:|---:|
| [METU-CCTGS](https://eakbas.github.io/metu-cctgs/) | Colorectal tumor segmentation | 11,279 | 629 | 1,502 |
| [AGGC2022](https://aggc22.grand-challenge.org/Schedule/) | Prostate tumor segmentation | 47,512 | 1,097 | 24,923 |
| [CoNIC](https://conic-challenge.grand-challenge.org/Data/) | Six-class nuclei segmentation | 3,983 | 499 | 499 |
| [PathVQA](https://github.com/sarahESL/PathVQA) | Pathology visual question answering | 19,654 | — | — |

Counts refer to image–mask pairs for segmentation and question–answer pairs
for VQA. A dash indicates a split not used in the reported experiments.

Request METU-CCTGS directly from the provider; we cannot redistribute it.
For AGGC2022, request the complete dataset, including test annotations.

## Data preparation

Run the commands from the repository root. Set `DATASET_ROOT` to the path
you will pass to `--dataset_dir` during training.

```bash
export DATASET_ROOT=/path/to/dataset
mkdir -p "$DATASET_ROOT"
```

Follow the [step-by-step preparation guide](data_preprocess_scripts/steps.md)
for the notebook settings, Git LFS download, archive checksum, and assembly commands.

1. Obtain the original AGGC and CCTGS whole-slide images and annotations.
   Configure and run the [AGGC](data_preprocess_scripts/AGGC/extract_patch.ipynb)
   and [CCTGS](data_preprocess_scripts/CCTGS/extract_patch.ipynb) notebooks with the
   provided [WSI split lists](data_preprocess_scripts/WSI_Splits). They produce
   paired image patches and segmentation masks.
2. Use the CoNIC development data and the [official preprocessing tools](https://github.com/TissueImageAnalytics/CoNIC)
   to obtain `images.npy`, `labels.npy`, and `patch_info.csv`. Then run the
   [CoNIC notebook](data_preprocess_scripts/CoNIC/conic_proc.ipynb) to create the splits.
3. Match the PathVQA image filenames to the supplied training JSONs.
   The archive is stored in Git LFS as parts under
   `data_preprocess_scripts/PathVQA/`; download and reconstruct it as described
   in the dataset preparation guide.
4. Assemble [TumorVQA](data_preprocess_scripts/TumorVQA_Annotations/train_vqa.json)
   or [TumorVQA+](data_preprocess_scripts/TumorVQA+Annotations/train_vqa.json) using
   [prepare_vqa.py](data_preprocess_scripts/prepare_vqa.py). Each JSON already
   includes PathVQA records. Use one per run; do not concatenate them. Provide image directories for
   PathVQA and for **all** tumor patches referenced by the JSON. The later
   notebook cells extract additional VQA patches with stride 1024 and retain
   tumor-negative patches; see the preparation guide. The script reports
   missing images and filename conflicts.
5. Assemble [ReasonPath](data_preprocess_scripts/ReasonPath_Annotations) with
   [collect_reason_path.py](data_preprocess_scripts/ReasonPath_Annotations/collect_reason_path.py),
   using the supplied train, validation and test JSONs and the matching image
   patches and masks. Train and test are filtered; validation is the original
   unfiltered split and can be used for separate evaluation.

The prepared directories should look like this:

```text
DATASET_ROOT/
├── aggc2022_10x_1024/   # images/ and annotations/ by split
├── cctgs_10x_1024/      # images/ and annotations/ by split
├── conic/               # images/ and annotations/ by split
├── vqa/                 # PathVQA + TumorVQA
├── vqa_plus/            # PathVQA + TumorVQA+
└── PathInstruct/        # ReasonPath: train/, validation/, test/
```

Select the VQA variant with `--vqa_data vqa` or `--vqa_data vqa_plus`.
For ReasonPath fine-tuning, use `--reason_seg_data 'PathInstruct|train'`.
Please follow each source dataset's access and usage terms.

## Checkpoints

The [COMPASS model repository](https://huggingface.co/xqc3x/COMPASS) is public.
To download the weights, sign in to Hugging Face and request access on the
model page. Requests are reviewed manually.

| Checkpoint | Training |
|---|---|
| [Segment](https://huggingface.co/xqc3x/COMPASS/tree/main/Segment) | Joint training on tissue and nuclei segmentation, PathVQA, and TumorVQA |
| [Reason](https://huggingface.co/xqc3x/COMPASS/tree/main/Reason) | Fine-tuned from Segment with ReasonPath and TumorVQA |
| [Reason_VQA_Explain](https://huggingface.co/xqc3x/COMPASS/tree/main/Reason_VQA_Explain) | Fine-tuned independently from Segment with ReasonPath and TumorVQA+ |

## Citation

```bibtex
@article{mao2026ask,
  title={Ask Before You Look: A conversational multi-level pathology segmentation framework},
  author={Mao, Hexiang and Wang, Yichen and Yue, Xiaodong and Ma, Liyan and Zhang, Wenhua and Shi, Jun},
  journal={Medical Image Analysis},
  pages={104380},
  year={2026},
  publisher={Elsevier}
}
```
