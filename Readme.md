# LLaMA 3.2 Fine-Tuning on Medical Dataset

Fine-tuned **LLaMA 3.2 3B Instruct** using QLoRA (LoRA + 4-bit quantization) 
on a medical flashcard dataset for accurate medical Q&A responses.

## Project Overview

The base LLaMA 3.2 model was fine-tuned to answer medical questions in a 
clear, structured format. Training was done efficiently on a 6GB GPU using 
Unsloth's optimized training framework.

## Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | LLaMA 3.2 3B Instruct |
| Dataset | medalpaca/medical_meadow_medical_flashcards |
| Training Examples | 5000 |
| LoRA Rank (r) | 8 |
| LoRA Alpha | 16 |
| Target Modules | q_proj, k_proj, v_proj, o_proj |
| Epochs | 2 |
| Learning Rate | 2e-4 |
| Batch Size | 2 (effective: 8 with grad accumulation) |
| Quantization | 4-bit (QLoRA) |
| GPU | NVIDIA RTX 4050 Laptop (6GB VRAM) |
| Peak VRAM Usage | ~5.2GB |

## Training Results

| Step | Training Loss | Validation Loss |
|------|--------------|-----------------|
| 100  | 0.946        | 0.956           |
| 300  | 0.754        | 0.734           |
| 500  | 0.730        | 0.717           |
| 700  | 0.671        | 0.710           |
| 800  | 0.655        | 0.707           |

Consistent downward trend with minimal gap between train and validation 
loss — no overfitting observed.

## Example Output

**Input:**
**Input:**
What is the difference between Type 1 and Type 2 diabetes?

**Output:**
Type 1 diabetes is an autoimmune condition where the pancreas produces
little to no insulin. Type 2 diabetes is a metabolic disorder where the
body becomes resistant to insulin or doesn't produce enough...
## Setup & Usage

```bash
git clone https://github.com/naveedpn/LLAMA-FINETUNE-ON-MEDICAL-DATASET
cd LLAMA-FINETUNE-ON-MEDICAL-DATASET
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Open `Finetunemedical.ipynb` in VS Code and run cells sequentially.

## Tech Stack

- [Unsloth](https://github.com/unslothai/unsloth) — 2x faster fine-tuning
- [HuggingFace Transformers](https://huggingface.co/transformers)
- [PEFT](https://github.com/huggingface/peft) — LoRA implementation
- [TRL](https://github.com/huggingface/trl) — SFTTrainer
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit quantization

## Author

Naveed PN — MSc Artificial Intelligence, CUSAT  
[GitHub](https://github.com/naveedpn)
