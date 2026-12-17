---
title: MediaDNA
emoji: 🎬
sdk: gradio
app_file: app.py
license: mit
---
# MediaDNA
Open-source universal visual media recognition engine prototype. Uses Qwen2.5-VL-3B and DDGS without a reference database. Results are unverified candidates, not exact frame matches. CPU inference may take minutes; search queries are sent to external providers.

## Run locally
Install Python dependencies with `pip install -r requirements.txt`, then run `python app.py`. Model weights download on first recognition request.

## Hosting
Copy app.py, requirements.txt, README.md and LICENSE to a Gradio Hugging Face Space. Live integration testing is pending.
