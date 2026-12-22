#!/bin/sh
# Fetch pinned versions of the model (Apache-2.0) and MedQuAD (NIH medical Q&A).
set -e
cd "$(dirname "$0")"
.venv/bin/huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen2.5-0.5b-instruct
.venv/bin/huggingface-cli download lavita/MedQuAD --repo-type dataset --revision 84ea67f83cec9692ad254eaa02c9731b24ecfe4c --local-dir data/medquad
