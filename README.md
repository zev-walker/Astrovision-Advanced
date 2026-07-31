# 🌌 AstroVision Advanced
### Fine-tuned Galaxy Morphology Classifier + Research Assistant

An upgraded version of [AstroVision](https://github.com/zev-walker/Astrovision), replacing the zero-shot CLIP model with **Zoobot** — a deep learning model specifically built and fine-tuned for galaxy morphology classification.

---

## What Changed From AstroVision v1?

| | AstroVision (v1) | AstroVision Advanced |
|---|---|---|
| **Classifier** | CLIP (zero-shot, general-purpose) | Zoobot (fine-tuned on galaxy images) |
| **Training data** | None — text prompts only | 17,736 labeled galaxy images (Galaxy10 DECals) |
| **Architecture** | Vision Transformer (ViT-B/32) | ConvNeXT Nano |
| **Accuracy** | Moderate | Significantly higher |
| **Research module** | Google Gemini | Google Gemini (unchanged) |

---

## Features

### 🔭 Module 1 — Galaxy Classifier (Zoobot)

Upload a galaxy image and the app classifies it into one of **5 morphological types**:

- Spiral Galaxy
- Elliptical Galaxy
- Edge-on Disk
- Irregular Galaxy
- Merger

The model was fine-tuned on Galaxy10 DECals — a real dataset of galaxy images labeled by volunteers through the Galaxy Zoo citizen science project. Class probabilities are displayed as a confidence score and a bar chart.

### 📄 Module 2 — Research Assistant (Gemini)

Upload an astronomy research paper (PDF) and interact with it using Google Gemini:

- **Summarization** — three detail levels: Brief Abstract, Key Findings, or Comprehensive Analysis
- **Q&A** — ask technical questions; Gemini answers based strictly on the paper content

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/zev-walker/AstroVision-Advanced.git
cd AstroVision-Advanced
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-gemini-api-key-here"
```

Get a free key at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

### 4. Fine-tune the model (one-time step)

```bash
python train.py
```

This will:
- Download the Galaxy10 DECals dataset (~2.5GB) into `data/`
- Fine-tune Zoobot (ConvNeXT Nano) for 10 epochs on your GPU or CPU
- Save the model to `model/zoobot_finetuned.ckpt`

> On an RTX 3050 Laptop GPU, training takes approximately 30–60 minutes.
> On CPU only, it will take longer — consider using Google Colab with a free T4 GPU.

### 5. Run the app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Project Structure

```
AstroVision-Advanced/
├── app.py              # Streamlit application
├── train.py            # One-time fine-tuning script
├── requirements.txt    # Python dependencies
├── README.md
├── .gitignore
├── data/               # Galaxy10 dataset (gitignored — auto-downloaded by train.py)
└── model/
    └── zoobot_finetuned.ckpt   # Saved model weights (after running train.py)
```

---

## How the Model Works

**Zoobot** is a foundation model for galaxy morphology created by Mike Walmsley, trained on millions of Galaxy Zoo volunteer classifications. This project uses Zoobot's pretrained **ConvNeXT Nano encoder** as a feature extractor and attaches a small classifier head on top, fine-tuned on Galaxy10 DECals.

**Galaxy10 DECals** contains 17,736 galaxy images across 10 classes. These are remapped to 5 classes for this project:

| Galaxy10 Original Classes | Mapped To |
|---|---|
| Barred Spiral, Unbarred Tight Spiral, Unbarred Loose Spiral | Spiral Galaxy |
| Round Smooth, In-between Smooth, Cigar Shaped Smooth | Elliptical Galaxy |
| Edge-on without Bulge, Edge-on with Bulge | Edge-on Disk |
| Disturbed Galaxies | Irregular Galaxy |
| Merging Galaxies | Merger |

---

## Deploying to Streamlit Cloud

1. Push to a public GitHub repository (note: `model/zoobot_finetuned.ckpt` must be included or hosted separately — see note below)
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repo
3. Under **Advanced settings → Secrets**, add your `GEMINI_API_KEY`
4. Deploy

> **Note on model weights:** The `.ckpt` file is ~100–150MB. Options for hosting:
> - **Git LFS** — push to GitHub using Large File Storage
> - **Hugging Face Hub** — upload and download at runtime
> - **Direct GitHub** — works if under GitHub's 100MB file limit

---

## Tech Stack

| Component | Library |
|---|---|
| App framework | Streamlit |
| Galaxy classifier | Zoobot (`zoobot[pytorch]`) |
| Model architecture | ConvNeXT Nano |
| Training framework | PyTorch Lightning |
| Training dataset | Galaxy10 DECals (via `h5py`) |
| LLM (Research module) | Google Gemini (`google-generativeai`) |
| PDF parsing | PyPDF2 |
| Image handling | Pillow |

---

**Built on [Zoobot](https://github.com/mwalmsley/zoobot) by Mike Walmsley · [AstroVision v1](https://github.com/zev-walker/Astrovision)**
