## kemcho-gemma: Finetuning Gemma 3 on Gujarati

This project fine-tunes `google/gemma-3-1b-it` on Gujarati instruction data and publishes a merged model to Hugging Face.

- Model card: [Kemcho-Gemma-3-1B-IT](https://huggingface.co/shalinm/Kemcho-Gemma-3-1B-IT)

### Repo structure

- `finetune.ipynb`: end-to-end notebook (data prep, LoRA config, training, eval, merge + push to HF)
  - Adjust hyperparams (LoRA rank/dropout/targets), dataset paths, and training args inside the notebook.
  - Expects `HF_TOKEN` in the environment to push to Hugging Face.
- `checkpoints/`: optional local checkpoints.

### Setup

```bash
uv sync
# export your Hugging Face token
export HF_TOKEN=your_token_here
```

### Data

- [Alpaca-Gujarati](https://huggingface.co/datasets/Tensoic/Alpaca-Gujarati)
- Primary format (SFT):
  - Fields: `instruction`, `input`, `output`
  - Example:
    - instruction: "આપેલ વાક્યોને એક વાક્યમાં ભેગા કરો."
    - input: "હું કામ માટે મોડો પડ્યો હતો. મારે મારા બાળકોને શાળાએ લઈ જવાનું હતું."
    - output: "હું કામ માટે મોડો પડ્યો હતો કારણ કે મારે મારા બાળકોને શાળાએ લઈ જવાનું હતું."

### Loss curves

![Training and validation loss](images/output.png)

### Notes

- Avoid loading model in 4-bits since it leads to unstable training.
- Training works fine in in `bfloat16`.
- Use LoRA during training and merge into base weights for deployment.
