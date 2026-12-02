# brAIn: Brain Tumour MRI Screening with Explainable AI

brAIn is a Flask web app that classifies a brain MRI slice as **tumorous** or **non-tumorous** with a fine-tuned **VGG19** transfer-learning model. It shows a **Grad-CAM** heatmap of the regions behind each prediction and asks an LLM (Llama 3.3 70B served by Groq) to explain the result in plain, non-alarming language. Around the classifier it adds OTP-verified user accounts, per-user scan history, a follow-up chatbot, a survivor-stories board, a donation-request board and a directory of neurology hospitals in India. The model was trained in [`notebooks/brain_tumour.ipynb`](notebooks/brain_tumour.ipynb), and the same pipeline is also available as a script.

> **Disclaimer:** this is an educational project, not a medical device. Its output is not a diagnosis.

## Features

- **MRI classification:** VGG19 (ImageNet) backbone with a custom head, trained in two phases (frozen backbone, then fine-tuning the last 40 layers).
- **Explainability:** Grad-CAM on the last convolutional layer (`block5_conv4`), drawn over the uploaded scan.
- **LLM explanation and chatbot:** the predicted label and confidence are turned into a calm explanation with next steps. A chatbot answers follow-up questions using the last result as context. Only the label and confidence are sent to the LLM, never the image.
- **Accounts:** sign-up with an e-mailed one-time password, hashed passwords (Werkzeug), and password reset that requires a verified OTP.
- **Scan history:** each prediction is stored per user and compared with that user's previous result.
- **Community pages:** survivor stories, donation requests (with an optional proof image) and a searchable hospital directory.
- **Zero-setup database:** the SQLite database and tables are created automatically on first run.

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Training (notebook / scripts/train.py)"]
        A[Raw MRI<br/>yes / no] --> B[Offline augmentation<br/>balance classes]
        B --> C[Crop to brain region<br/>threshold + largest contour]
        C --> D[Split<br/>train / test / valid]
        D --> E[VGG19 + custom head<br/>phase 1: frozen backbone]
        E --> F[Phase 2: fine-tune<br/>last 40 layers, SGD]
        F --> G[(final_model.keras)]
    end

    subgraph App ["Flask app (brain_app/)"]
        U[User uploads MRI] --> P[Preprocess<br/>RGB 240x240 / 255]
        P --> M[TumorClassifier]
        G -.loaded lazily.-> M
        M --> R[Label + confidence]
        M --> H[Grad-CAM overlay]
        R --> L[Groq LLM<br/>plain-language report]
        R --> DB[(SQLite<br/>history)]
        R & H & L --> UI[Results dashboard + chatbot]
    end
```

## Tech stack

| Area | Tools |
|---|---|
| Model | TensorFlow / Keras, VGG19 (ImageNet weights), Grad-CAM |
| Image processing | OpenCV, Pillow, NumPy |
| Web | Flask, Jinja2, vanilla JS/CSS, Font Awesome |
| LLM | Groq API (`llama-3.3-70b-versatile`) |
| Storage / auth | SQLite, Werkzeug password hashing, SMTP OTP e-mails |
| Tooling | pytest, Jupyter |

## Project structure

```
brain_tumour/
├── app.py                    # entry point: python app.py
├── brain_app/                # Flask package
│   ├── __init__.py           # create_app() factory
│   ├── config.py             # settings from environment variables / .env
│   ├── db.py                 # SQLite schema, auto-created on startup
│   ├── inference.py          # preprocessing, TumorClassifier, Grad-CAM
│   ├── llm.py                # Groq prompts and client
│   ├── mailer.py             # OTP generation and SMTP e-mail
│   ├── auth.py               # login, sign-up, OTP, password reset routes
│   ├── predict.py            # /predict and /chat routes
│   ├── views.py              # page routes (stories, donations, directory...)
│   ├── templates/            # Jinja2 pages
│   └── static/               # CSS and illustrations
├── training/
│   ├── preprocessing.py      # augmentation, brain-region crop, split
│   └── model.py              # VGG19 model, callbacks, fine-tuning helper
├── scripts/
│   ├── train.py              # end-to-end training (script version of the notebook)
│   ├── evaluate.py           # test accuracy + confusion matrix
│   └── predict.py            # classify one image from the CLI, save Grad-CAM
├── notebooks/
│   └── brain_tumour.ipynb    # original EDA + training notebook (with outputs)
├── tests/                    # pytest suite (CPU only, no model or dataset needed)
├── docs/images/              # figures exported from the notebook
├── models/                   # put final_model.keras here (git-ignored)
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

## Setup

```bash
git clone https://github.com/divyajnanakshi-cloud/brain_tumour.git
cd brain_tumour
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # then fill in the values
```

1. **Model:** download `final_model.keras` (about 160 MB) from the repository's [GitHub Releases page](https://github.com/divyajnanakshi-cloud/brain_tumour/releases) and put it in `models/`, or point `MODEL_PATH` at it. The app starts without it, but `/predict` returns `503` until the file is there.
2. **Environment variables** (in `.env`):

| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | Flask session signing key | random per run |
| `MODEL_PATH` | Path to the Keras model | `models/final_model.keras` |
| `DATABASE_PATH` | SQLite file, created automatically | `instance/app.db` |
| `GROQ_API_KEY` | Enables the AI explanation and chatbot | unset (a fallback message is shown) |
| `LLM_MODEL` | Groq model name | `llama-3.3-70b-versatile` |
| `SMTP_SERVER` / `SMTP_PORT` | Mail server for OTP e-mails | `smtp.gmail.com` / `587` |
| `SMTP_USER` / `SMTP_PASSWORD` | Sender account (a Gmail App Password works) | unset (sign-up and reset are disabled) |

## Usage

**Run the web app**

```bash
python app.py            # http://127.0.0.1:5000
```

Sign up (an OTP is e-mailed to you), open **Upload MRI**, drop in a scan and click **Start Deep Scan**. The dashboard then shows the prediction, the confidence, the Grad-CAM overlay and the AI explanation, and the chatbot takes follow-up questions.

**Command-line prediction**

```bash
python scripts/predict.py path/to/mri.jpg --out gradcam.jpg
# Prediction: tumorous  Confidence: 91.03%
```

**Retrain**

Download the dataset (see References) and arrange it as `data/raw/yes` and `data/raw/no`, then run:

```bash
pip install -r requirements-dev.txt
python scripts/train.py --raw-dir data/raw --work-dir data --output models/final_model.keras
python scripts/evaluate.py --test-dir data/tumorous_and_nontumorous/test
```

**Tests**

```bash
pip install pytest
python -m pytest -q
```

The tests cover preprocessing, the brain-region crop, the data split, Grad-CAM helpers, OTP and prompt building, and the Flask routes (auth flow, password-reset protection, missing-model handling). They use a temporary database and need neither the model nor the dataset.

## Results

All numbers below are copied from the outputs saved in [`notebooks/brain_tumour.ipynb`](notebooks/brain_tumour.ipynb).

| Stage | Detail |
|---|---|
| Raw dataset | 253 images: 155 tumorous, 98 non-tumorous |
| After augmentation | 4,128 images: 2,169 tumorous (52.5%), 1,959 non-tumorous (47.5%) |
| Model size | 20.36 M parameters, of which 0.33 M are trainable in phase 1 |
| Phase 1 (frozen VGG19, Adam 1e-4) | test accuracy **89.03%** (loss 0.3025) |
| Phase 2 (fine-tune last 40 layers, SGD 1e-5) | best validation accuracy 92.23%; final **test accuracy 90.00%** (loss 0.2968) on 620 test images |

| Class balance (raw → augmented) | Brain-region crop | Grad-CAM (notebook output) |
|---|---|---|
| <img src="docs/images/class_balance_raw.png" width="120"> <img src="docs/images/class_balance_augmented.png" width="120"> | <img src="docs/images/skull_crop.png" width="260"> | <img src="docs/images/gradcam_example.png" width="380"> |

## Limitations and future work

- **Possible data leakage:** the dataset was augmented *before* the train/test split, so augmented copies of the same original scan can land in both the training and the test set. The 90% test accuracy is therefore probably optimistic. A cleaner protocol is to split by original image first, augment only the training set, and report k-fold results.
- **Small source dataset:** 253 original images from one public dataset. The model has not been validated on external or clinical data.
- **Preprocessing gap:** training images were cropped to the brain region, but the web app classifies the uploaded image uncropped. Applying `training.preprocessing.crop_brain_region` at inference time would match the two.
- **Grad-CAM is coarse:** VGG19's last conv layer is 15×15, and in the example above the heatmap does not line up closely with the lesion. Treat it as a rough attention map, not a segmentation.
- **Binary only:** the model gives tumour vs. no tumour, not the tumour type (glioma, meningioma, pituitary).
- **Production hardening still needed:** CSRF protection, rate limiting on the OTP endpoints, and a real database and model server.

## References and acknowledgements

- Built as a team project; the original app is at [sinchana-kt/Braintumorapp](https://github.com/sinchana-kt/Braintumorapp). This repository is a cleaned-up, documented and tested version of that work.
- Dataset: [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) (Kaggle, `yes`/`no` folders).
- Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG), 2014. Pretrained ImageNet weights via `tf.keras.applications`.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- LLM responses come from Meta's Llama 3.3 70B, served by [Groq](https://groq.com/).
- The illustrations in `brain_app/static/` are decorative artwork for the UI.

## License

[MIT](LICENSE) © 2026 Divya J
