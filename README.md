# HalLoc: Token-level Localization of Hallucinations for Vision-Language Models

[![CVPR 2025](https://img.shields.io/badge/CVPR-2025-blue)](https://openaccess.thecvf.com/CVPR2025)

Official codebase and dataset for the CVPR 2025 paper:  
**"HalLoc: Token-level Localization of Hallucinations for Vision-Language Models"**  
[Eunkyu Park\*, Minyeong Kim\*, Gunhee Kim](https://vision.snu.ac.kr), Seoul National University  
(\* equal contribution)

📄 **[Paper PDF](https://arxiv.org/abs/XXXX.XXXXX)** | 📊 **[Project Page](https://dbsltm.github.io/HalLoc.github.io/)** | 📦 **[Huggingface Dataset Download](https://huggingface.co/datasets/uunicee/HalLoc)**

---

## 🔍 Overview

**HalLoc** introduces a benchmark and detection model for **token-level hallucination localization** in vision-language model (VLM) outputs.  
Unlike prior works, HalLoc supports:

- **Fine-grained hallucination detection** (object, attribute, relationship, scene)
- **Probabilistic outputs**, enabling nuanced interpretation
- **Real-time detection**, designed for plug-and-play integration with VLMs

The dataset includes **155K token-level annotated samples** across:
- Visual Question Answering (VQA)
- Instruction Following
- Image Captioning

We also provide a lightweight hallucination detection model, **HalLocalizer**, which can be used independently or embedded into existing VLMs.

---

## 📂 Repository Structure


---
## 🧠 Training HalLocalizer
---
## 📊 Pretrained Models
---
## 📑 Citation

If you find this work helpful, please consider citing:

```bibtex
@inproceedings{park2025halloc,
  title={HalLoc: Token-level Localization of Hallucinations for Vision-Language Models},
  author={Park, Eunkyu and Kim, Minyeong and Kim, Gunhee},
  booktitle={CVPR},
  year={2025}
}
```
## ✨ Acknowledgements

This work was supported by Seoul National University and grants from MSIT/IITP (South Korea).  

---

## 📬 Contact

For questions or collaborations, feel free to open an issue or email us at:  
📧 eunkyu.park@vision.snu.ac.kr 
