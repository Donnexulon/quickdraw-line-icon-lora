# Evaluation protocol

## Fixed prompt suite

Use the 24 prompts in `src/quickdraw_lora/prompts.py`. Generate one base-SD-1.5 output and one LoRA output per prompt with the same seed, inference steps, guidance scale, and negative prompt.

## Blinded scoring

Run:

```powershell
quickdraw-lora make-blind-set --adapter checkpoints/quickdraw-icons-r16
```

Score each randomized pair in `scorecard.csv` without opening `mapping.private.json`. For every prompt, select `A` or `B` for:

1. line-icon style consistency;
2. requested-object recognition; and
3. fewer visible artifacts.

Record ties as `tie` and describe failures in `notes`. After scoring, unblind the mapping and calculate LoRA win rates. Do not report a metric before that comparison has been completed.
