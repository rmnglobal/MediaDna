---
title: MediaDNA
emoji: 🎬
sdk: gradio
sdk_version: 5.49.1
python_version: '3.11'
app_file: app.py
license: mit
---
# MediaDNA
Open-source visual media recognition prototype using Qwen2.5-VL-3B and DDGS without a reference database. Results are unverified candidates, not exact frame matches. CPU inference may take minutes; search queries are sent to external providers.

## Run locally
Install dependencies with `pip install -r requirements.txt`, install `gradio==5.49.1`, then run `python app.py`. Model weights download on first recognition request.

## Hosting
GitHub Actions publishes the app to Hugging Face Spaces. Live integration testing is pending.
