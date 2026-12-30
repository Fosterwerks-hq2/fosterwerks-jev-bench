# Fast model first, Claude for the hard ones

**Sending only the uncertain cases to Claude kept 94% of its accuracy at about a third of the cost.**

Many business decisions are the same question asked over and over: is this lead worth a call? Asking a large model every time is accurate but slower and more expensive. This benchmark lets a small, fast classifier (TypeSafe's Jev) answer first and passes a case to Claude only when Jev is unsure. It uses 290 real prospect decisions about Detroit organizations, with 203 held back for the final test.

| | Accuracy | Cost per 1,000 | Median time |
|---|---|---|---|
| Jev alone | 69.5% | $0.04 | 0.2 s |
| **Jev first, then Claude when unsure** | **75.9%** | **$0.86** | **0.3 s** |
| Claude Opus 5.5 alone | 80.3% | $2.55 | 2.1 s |

**What I'd do with this:** use the two-step setup when volume is high or someone is waiting for the answer. For a one-time list, use Claude alone, because the savings are too small to justify building anything.

**What surprised me:** the rules mattered more than the handoff. Rewording one instruction and adding a simple funding check in code raised Jev from 57.6% to 69.5%. Adding Claude raised it to 75.9%.

**My role:** I set the question and the rules, directed Claude Code to build the benchmark, and checked the results. The code is AI-written.

Built by [Evan Foster](https://github.com/evanenergy-dev), founder of [Fosterwerks](https://fosterwerks.com).

**Limits:** the "right" answers come from an earlier triage done by Claude agents using a written rubric, and Claude also did the second pass that rechecked 29 of the 290. No person checked the answer key. Accuracy here mostly means agreement with that triage, which may favor Claude. The source data names real businesses, so it isn't included and the results can't be reproduced from this repo alone.

[Plain-English write-up](https://fosterwerks.com/work/triage-benchmark)

Full results and method follow.

## Results (test split, 203 items)

| | Accuracy | Contact precision | Contact recall | Cost / 1k items | Median latency |
|---|---|---|---|---|---|
| Rules baseline | 51.2% | 70.7% | 89.2% | $0 | ~0 ms |
| Jev (jev-1.13.0, prompt v2) | 69.5% | 81.1% | 92.3% | $0.04 | 216 ms |
| Jev, escalate to Claude below 0.70 | 75.9% | 82.2% | 92.3% | $0.86 | 253 ms |
| Jev, escalate to Claude below 0.80 | 79.3% | 84.7% | 93.8% | $1.14 | 278 ms |
| Claude Opus 5.5 (effort low) | 80.3% | 84.7% | 93.8% | $2.55 | 2,058 ms |

The 0.70 threshold was chosen on the dev split; 0.80 is shown for reference. At 0.70 the cascade
sends 32% of items to Claude and keeps 94% of Claude's accuracy at a third of the cost.
"Contact" means tier A or B, the decision that actually triggers outreach.

What moved Jev from 57.6% to 69.5%: v1 said "when the evidence is thin, choose B", and Jev read it
literally, sending thin one-person and defunct entities to B. v2 scopes that rule to A versus B
and asks for a concrete sign of paid staff or revenue before B. It also adds a rule in code: a B with
a low funding score drops to Jev's best lower tier. Both changed together. Tuned on dev only.

Caveats: 203 test items (about 20 rechecked by Claude, none by a person), so differences of a couple of points are noise.
Cost and latency gaps are large enough to hold. Whole study cost under $1 in API calls.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m bench.dataset --source DIR # builds data/dataset.jsonl from the private triage files
```

## Run

```bash
.venv/bin/python -m bench.run --provider baseline --split all          # free, offline, checks the harness
.venv/bin/python -m bench.run --provider claude --split dev --limit 20  # small paid sample first
.venv/bin/python -m bench.run --provider claude --split test           # Claude baseline
.venv/bin/python -m bench.run --provider jev --split dev --limit 20     # needs TYPESAFE_API_KEY; ~$0.00004/item
.venv/bin/python -m bench.run --provider jev --split test              # pinned to jev-1.13.0
.venv/bin/python -m bench.evaluate --split test --fast jev__jev-1.13.0 --strong claude__claude-opus-5-5__low
```

`--model` and `--effort` compare Claude settings (e.g. `--model claude-haiku-4-5`). Every run
records cost and latency per item; reruns skip finished items.

## Method

- **Task:** from the evidence gathered for an entity, predict its tier and whether it's worth contacting (A or B).
- **Labels:** the triage tiers after the calibration pass. Claude agents did both the triage and that pass, which
  rechecked 29 items. Accuracy on those items is reported separately.
- **No leakage:** the triage rationale, confidence and notes are excluded from the inputs.
- **Split:** stratified by tier, 30% dev for prompt work, 70% test for the headline numbers. Seed 7.
- **Cascade:** simulated from saved runs, so every threshold is compared at no extra cost.

## Privacy

`data/` and raw `results/*.jsonl` are gitignored: they name real businesses. Publish only
`results/report.html` or aggregate tables.
