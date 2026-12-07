# OncoRisk — Streamlit Edition

The same OncoRisk multi-cancer risk assessment tool (lung + cervical + breast, with
personalized "what to do next" suggestions), rebuilt in **pure Python + Streamlit**
so you can host it free on **Streamlit Community Cloud**.

> Educational tool — **not** a medical device and **not** a diagnosis.

## What's inside

```
oncorisk-streamlit/
├── app.py               Streamlit UI (sidebar questionnaire -> results + suggestions)
├── oncorisk_core.py     Risk engine: logistic regression + random forest + breast checklist
│                        (pure Python, zero dependencies, unit-tested against the web version)
├── models/
│   ├── lung.json        Trained logistic regression (AUC 0.934)
│   └── cervical.json    Trained random forest (150 trees)
├── requirements.txt     streamlit + pandas (that's all)
├── .streamlit/
│   └── config.toml      Teal theme
└── README.md            This file
```

## Run it locally

```bash
cd oncorisk-streamlit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
# -> opens http://localhost:8501 automatically
```

## Deploy FREE on Streamlit Community Cloud (step by step)

Streamlit Cloud only hosts Python/Streamlit apps — that's why this edition exists.
The whole process takes about 10 minutes and costs nothing.

### Step 1 — Put the code on GitHub

1. Create a free account at https://github.com (skip if you have one).
2. Click **+** (top right) → **New repository**:
   - Repository name: `oncorisk` (or anything you like)
   - Visibility: **Public** (required for the free plan)
   - Do NOT add a README (we already have one)
   - Click **Create repository**
3. On the next screen click **"uploading an existing file"** (link in the middle).
4. Drag in **everything inside this folder** — `app.py`, `oncorisk_core.py`,
   `requirements.txt`, `README.md`, the `models/` folder (with both JSON files)
   and the `.streamlit` folder.
   - Windows note: to drag the `.streamlit` folder, first enable hidden items in
     Explorer (View → Show → Hidden items), or create the folder on GitHub via
     **Add file → Create new file** and type `.streamlit/config.toml` as the name.
5. Click **Commit changes**.

Your repo should look like:
```
app.py
oncorisk_core.py
requirements.txt
README.md
models/lung.json
models/cervical.json
.streamlit/config.toml
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io and click **Continue with GitHub** (sign in
   and authorize when asked).
2. Click **Create app** (or "New app").
3. Fill in:
   - **Repository**: `your-username/oncorisk`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - App URL: pick anything you like (this becomes `yourname-oncorisk.streamlit.app`)
4. Click **Deploy**. Wait 2–5 minutes while it installs `requirements.txt`
   (only streamlit + pandas, so it's fast).
5. Done — your app is live at `https://yourchoice.streamlit.app`. Share the link
   with anyone.

### Step 3 — Updating later

Edit the files on GitHub (or re-upload), and the app **redeploys automatically**
on every commit. Logs and settings are under the hamburger menu (bottom right)
→ "Manage app".

## Good to know about free Streamlit Cloud

| Thing | Detail |
|---|---|
| Cost | Free for public apps |
| Sleeps | After ~1 week with no visitors; wakes on the next click (first load ~30 s) |
| Resources | 1 GB RAM shared — plenty for this app |
| Custom domain | Possible on paid plans |
| Limits | Public source code required (don't put secrets in the repo) |

## Differences from the Next.js version

- The **AI chat assistant ("Aria") is not included** here — it needs an LLM API
  key, which should never be committed to a public GitHub repo. The Next.js
  deployment has the chat; this Streamlit edition focuses on the assessment.
- Same models, same risk bands, same suggestions engine — verified numerically
  identical (`scripts/test_core.py` cross-checks against the web engine's outputs).
- Everything runs in one page with a sidebar instead of multi-step pages.

## Retraining the models (optional)

The models in `models/` were trained with scikit-learn from public datasets
(Survey Lung Cancer from Kaggle; UCI Cervical Cancer Risk Factors). If you want
to retrain: use the training scripts in the main OncoRisk offline package and
copy the new `lung.json` / `cervical.json` here.

## Medical disclaimer

OncoRisk is an educational screening-awareness tool. It does not diagnose cancer.
Risk outputs are population-level estimates from public datasets and must never
replace professional medical advice. Keep this framing visible if you deploy it
publicly, and check regulations that apply in your country.
