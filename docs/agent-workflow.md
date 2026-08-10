# Test Generation Agent — How It Actually Works

Owner: QA Platform
Last updated: 10 Aug 2026
Status: Living doc. Edit it when the system changes, don't write a new one.

> **Note on this document.** This is an *illustrative example*, not a record of a
> system that was built and run. The architecture, failure modes and trade-offs
> described here are real and generally applicable; the specific metrics, dates
> and incidents are invented to show what a working team's internal doc looks
> like. Treat it as a template and a writing sample, not as a case study.

---

## Why this doc exists

Every time someone new joins, they ask the same question in standup: "so what does the agent actually *do*?" The README answers "generates tests from requirements," which is true and useless. This is the long version.

Read the whole thing once. After that just use the section index.

---

## What the agent is

It takes a requirement — a Jira ticket, an acceptance criterion, a paragraph someone pasted into Slack — and produces runnable test cases. It also runs them, looks at what failed, and decides whether the failure is worth surfacing to a human.

It is not a magic box. It's a loop around an LLM with about six tools attached and a fair amount of unglamorous glue code. Most of what makes it work is the glue, not the model.

Some numbers as of last week's sample (400 tickets):

- 71% of generated tests are merged with no edits
- 18% are merged after a human tweaks something small (usually a selector or a fixture name)
- 11% are thrown away

That 11% is not evenly distributed. See "Where it falls over."

---

## The loop, step by step

### 1. Intake

A webhook fires when a ticket moves to `Ready for QA`. We pull:

- Ticket title, description, acceptance criteria
- Linked PR diff, if there is one
- Parent epic, for context on what the feature is for
- Any comments — people put important constraints in comments constantly, and ignoring them was one of our earliest mistakes

Everything gets normalised into a single `RequirementBundle` object. This step is boring and there is no LLM involved, which is exactly why it rarely breaks.

**One thing worth knowing:** we truncate the diff at 800 lines. Bigger than that and the agent's output quality drops noticeably — it starts writing generic tests that could apply to any codebase. If a PR is bigger than 800 lines we flag it for manual test design instead. Yes, this means very large PRs skip the agent. That was a deliberate call; the alternative was worse.

### 2. Retrieval

Before the agent writes anything, we pull context it will need:

- Existing tests for the same module (so it doesn't duplicate coverage)
- The team's test conventions doc
- Page objects / fixtures available in the repo
- Recent bugs filed against this area

This is a vector search over a Chroma index we rebuild nightly. Top 8 chunks, roughly 4k tokens.

The retrieval step is where the most damage gets done when it goes wrong, and it goes wrong quietly. If retrieval pulls the wrong module's page objects, the agent writes tests that look completely plausible and reference selectors that don't exist. The tests fail at runtime and everyone blames the model. It's almost never the model.

We added a retrieval assertion after the third time this happened: if none of the retrieved chunks come from the same directory as the changed files, we log a warning and lower the confidence score. Crude, effective.

### 3. Planning

The agent gets the bundle plus retrieved context and is asked to produce a *plan* first — a list of test cases in plain English, with a one-line rationale each. No code yet.

Example output for a password reset ticket:

```
1. Happy path — valid email receives reset link          [functional]
2. Unregistered email — generic success message, no leak [security]
3. Expired token — rejected with clear error             [functional]
4. Token reuse — second use rejected                     [security]
5. Rate limit — 6th request in 10 min throttled          [functional]
6. Email casing — MixedCase@x.com matches mixedcase@x.com [edge]
```

Splitting planning from code generation was the single biggest quality improvement we made. Before that, the agent would write three excellent tests and stop, because it had spent its attention on syntax. Now it plans breadth first, then fills in.

The plan is also what a human reviews if they want to intervene early. Reviewing six English sentences takes fifteen seconds. Reviewing six test functions takes ten minutes.

### 4. Generation

For each planned case, a separate call generates the actual code. Separate calls, not one big call — this costs more and is worth it. One long generation degrades toward the end; you get a strong first test and a lazy sixth one.

The generation prompt includes:

- The single test case being written
- The relevant page object / fixture source, verbatim
- Two example tests from the same repo, as style anchors
- The framework version, because it will otherwise write for whatever was most common in training data

That last point cost us a week. The agent kept writing Playwright syntax from an older major version. It was not hallucinating — that syntax was real, just outdated. Pinning the version in the prompt fixed it entirely.

### 5. Static validation

Before anything runs, we check:

- Does it parse?
- Do all imported symbols exist?
- Do referenced selectors appear anywhere in the codebase?
- Does it duplicate an existing test's assertions?

Failures here go back to the generation step with the specific error attached. Two retries maximum. After two, we give up and mark the case as `needs_human`.

We tried three retries. The third retry succeeded 4% of the time and produced bizarre code when it did. Two is the number.

### 6. Execution

Tests run in an ephemeral container against a seeded environment. Nothing special here, it's the same runner the CI uses.

Results split three ways:

- **Passes** → candidate for merge
- **Fails** → go to triage
- **Flakes** (pass on rerun) → quarantined, never auto-merged

Flake detection is three runs. Anything non-deterministic across three runs is quarantined regardless of how it fails. We do not let the agent merge a flaky test, ever, even a flaky test that found a real bug. Flaky tests poison a suite faster than missing coverage hurts it.

### 7. Triage

A failing generated test means one of two things, and telling them apart is the entire value of this step:

- The test is wrong
- The product is wrong

The agent gets the failure output, the test source, the requirement, and the diff, and argues for one of the two with a confidence score. Then:

| Verdict | Confidence | Action |
|---|---|---|
| Test is wrong | high | Regenerate, once |
| Test is wrong | low | Send to human queue |
| Product is wrong | any | **Always** send to human queue, draft bug attached |

Note the asymmetry. The agent is never allowed to auto-file a bug, no matter how confident. Early on we let it, and it filed eleven bugs in one afternoon against a staging environment that was simply misconfigured. Engineering was not delighted. Now it drafts, a human sends.

Confidence scores from the model are not well calibrated and we don't pretend otherwise. We treat "high confidence" as a weak hint, not a guarantee. The real gate is the verdict type.

### 8. Output

Passing, non-flaky, human-approved tests land as a PR against the test repo, one PR per ticket, linked back to the ticket. Standard review from there.

---

## Where it falls over

Being honest about this matters more than the success numbers.

**Anything involving money or dates.** The agent writes tests that pass but don't test the thing that matters. It'll check that an invoice total is a number rather than checking it's the *right* number, because computing the right number requires understanding the business rule, which was never written down anywhere it could retrieve. We route billing tickets to humans by default now.

**Multi-step stateful flows.** Anything past about four steps of state setup, the agent loses track of what's already been done and re-does it, or assumes state that doesn't exist. Onboarding flows are the worst case.

**Requirements that are wrong.** If the acceptance criteria contradict the implementation, the agent picks one — usually the criteria — and writes confident tests for a feature that doesn't exist. It never says "these two things disagree." We've tried prompting for it. It'll comply for a while and then stop noticing. This remains unsolved and is the thing I'd most like to fix.

**Very short tickets.** "Fix the login bug." Nothing to work with, so it invents a plausible login bug and tests that. Garbage in, confident garbage out. We now reject bundles under 40 words of substantive description.

---

## Things we tried that didn't work

Keeping this section so people stop re-proposing them.

- **One giant prompt for the whole workflow.** Quality collapsed past the planning stage. The step separation isn't bureaucracy, it's load bearing.
- **Letting the agent choose its own tools freely.** It got stuck in loops — search, read, search the same thing again. Constraining the order fixed it. Some of this may be a model-generation problem that ages out, worth retesting occasionally.
- **Fine-tuning on our test corpus.** Marginal gain on style, no gain on correctness, and it made the model worse at reasoning about failures. Not worth the pipeline. Better prompts and better retrieval beat it comfortably.
- **Auto-merging high-confidence passes without review.** Worked for six weeks, then merged a test that asserted the wrong thing and gave everyone false confidence for a sprint. Never again.

---

## What to check when it misbehaves

In rough order of likelihood:

1. **Look at what was retrieved.** Logged on every run. Wrong context explains most bad output and it's the first thing to rule out.
2. **Check the plan, not the code.** If the plan was bad, the code was never going to be good. Fix upstream.
3. **Check whether the ticket was actually adequate.** Often it wasn't.
4. **Then look at the model.** Rarely the answer, but occasionally something changed under us.

---

## Open questions

- Contradiction detection between requirements and implementation. No good approach yet.
- Whether the nightly index rebuild is frequent enough. It probably isn't for fast-moving modules.
- Cost per ticket is currently around $0.40. Fine at our volume, would need attention at 10x.
