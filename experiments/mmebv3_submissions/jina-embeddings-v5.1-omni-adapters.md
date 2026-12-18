# MMEB-V3 adapter for jina-embeddings-v5.1-omni

Both nano and small use the `retrieval` LoRA adapter for every task in the submitted reports. We evaluated all four adapters during development. The scores here use the same adapter across all tasks and both models.

The evaluation script defaults to `JINA_TASK=retrieval`.

```bash
JINA_TASK=retrieval bash experiments/public/eval/eval_1gpu_jina_omni.sh
```

The leaderboard averages 190 of the 193 entries in each report. It uses linear nDCG@5 for text and visual documents and hit@1 for the other modalities.
