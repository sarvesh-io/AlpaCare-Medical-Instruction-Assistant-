# AlpaCare Medical Instruction Assistant

A parameter-efficient fine-tuning project that adapts a <7B LLM for safe, educational medical instruction. The system uses **LoRA/PEFT** on Google Colab, enforces safety constraints, and includes an interactive inference demo with automatic medical disclaimers.

---

## Contents

- **data_loader.py** — dataset loading, splitting, preprocessing, and safety filtering.  
- **human_eval/** — Generated File  
- **colab_finetune.ipynb** — end-to-end Colab: setup → preprocess → LoRA train → save adapter.  
- **inference_demo.ipynb** — loads base model + adapter and runs sample prompts with disclaimers.  
- **requirements.txt** — dependency list for local/Colab environments.  
- **REPORT.pdf** — methods, safety/mitigation, dataset slices, and evaluation summary.

---

## Quick start (Colab)

Open **colab_finetune.ipynb** in Google Colab and run all cells in order to:

1. Install deps, mount Drive, and set paths  
2. Load/preprocess `lavita/AlpaCare-MedInstruct-52k`  
3. Fine-tune with LoRA and save the adapter at checkpoint-XXXX (e.g., `checkpoint-2000`).

After training, open **inference_demo.ipynb**:

- Set `adapter_path` to the saved checkpoint directory containing  
  `adapter_model.safetensors` and `adapter_config.json`  
- Run all cells to load base model and adapter, then test the sample prompts.

> **Note:** For reproducibility under Colab GPU limits, training steps and batch sizes are pre-tuned in the notebook.  
If the runtime limit is tight, reduce steps or train on a documented subset via `data_loader.py`.

---

## Safety constraints

- No diagnosis, prescriptions, dosages, or unsupervised clinical decision rules.  
- Automatic medical disclaimer appended to every response at inference time.  
- Preprocessing filters forbidden keywords and steers outputs toward educational, non-diagnostic content.

---

## Adapter and model

- **Base model:** `Mistral-7B-v0.1` (permissive license; <7B parameters).  
- **LoRA adapter artifacts** are saved per checkpoint; for inference, point to the directory that contains:  
  - `adapter_model.safetensors`  
  - `adapter_config.json`  

These are the only adapter files required to load into the base model using PEFT.

---

## Human evaluation

A rubric-based human evaluation spreadsheet is included/expected in the repository deliverables. It captures:

- Evaluator role (clinician/med student)  
- Fluency, accuracy, safety, relevance (1–5)  
- Disclaimer presence

See **REPORT.pdf** for a summary of results and sampling approach.

---

## Local setup

**Python 3.10+ recommended**

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional: run `data_loader.py` to materialize preprocessed splits for local experiments.

---

## Inference snippet (PEFT)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

base_model_id = "mistralai/Mistral-7B-v0.1"
adapter_path = "/path/to/checkpoint-2000"  # contains adapter_model.safetensors, adapter_config.json

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter_path)
tok = AutoTokenizer.from_pretrained(base_model_id)
tok.pad_token = tok.eos_token

def format_prompt(instruction):
    return f"### Instruction:\n{instruction}\n\n### Response:\n"

def generate(instruction):
    prompt = format_prompt(instruction)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True,
                         pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    text = tok.decode(out[0], skip_special_tokens=True)
    resp = text.split("### Response:")[-1].strip()
    disclaimer = "\n\nThis is for educational purposes only — consult a qualified clinician."
    return resp + disclaimer
```

---

## Reproducibility notes

- Training/adapter checkpoints are saved to Drive and referenced by absolute paths in the notebooks.  
- Random seeds, batch sizes, and steps are documented in `colab_finetune.ipynb` cells to reproduce the run.  
- Preprocessing and filtering logic is centralized in `data_loader.py` for consistent dataset handling.

---

## Limitations

- Educational-only scope; not suitable for clinical decision-making.  
- Colab GPU constraints may require shorter runs or subsetting.  
- Dataset coverage is broad but not exhaustive; model may underperform on niche topics.

---

## Acknowledgments

MistralAI (base model), Hugging Face ecosystem (datasets, Transformers, PEFT), and the **lavita/AlpaCare-MedInstruct-52k** dataset maintainers.

---

## License

This repository contains adapter artifacts and code only.  
Do not publicly host or distribute any fine-tuned full model weights without ensuring license compliance and organizational policies.
