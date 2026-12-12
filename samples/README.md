# Sample Runs

Generate both required live sample runs (`Data Analyst, Bangalore` and `Engineer, Texas`) once your `.env` credentials are configured:

```bash
python scripts/generate_samples.py
```

This creates:
- `samples/clear_request/` (`brief.json`, `brief.md`, `interaction.json`)
- `samples/ambiguous_request/` (`brief.json`, `brief.md`, `interaction.json` showing the clarifying pause and plan approval)
