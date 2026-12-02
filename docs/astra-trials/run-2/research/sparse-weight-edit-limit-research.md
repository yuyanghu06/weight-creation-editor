# Research on the proposed Run 2 sparse-edit allowance

November 18, 2026. Research only: no edit limit, weight scope, runtime, checkpoint or running process was changed.

## Recommendation

The proposed **0.02% shared allowance can be a reasonable experiment choice, but neither linked study proves that number is optimal or sufficient to preserve abilities**. Use an exact count of individual scalar entries, not columns or tensor files. Keep one original delivered checkpoint as the reference across all five Run 2 experiments. Retention still needs the plan's earlier-task and final-model retests.

Before implementation, settle whether the shared allowance counts the distinct positions ever actually changed across experiments, or only positions different from the original in the currently selected model. Also settle whether the currently protected movement head becomes editable. Those are substantive choices, not facts resolved by either paper.

## The two actual posts were retrieved

Direct X fetch returned 403 for both supplied URLs. X's own public oEmbed endpoint returned the root posts and authors. Jack's full root text matched a public mirror; Nathan's official embed truncates its long text, whose full version was read through a public mirror and checked against his own linked article/code. No unseen reply text is treated as verified.

- [Jack Lu, November 10](https://x.com/Jacklu_me/status/2120217064073830401) discusses **Deletion Tuning**, setting a very small proportion of pretrained entries to zero. His root post says less than 0.1%; the linked work gives the more precise less-than 0.05% result. [Official embed endpoint](https://publish.twitter.com/oembed?url=https://twitter.com/jacklu_me/status/2120217064073830401).
- [Nathan Barry, November 9](https://x.com/nathanrs/status/2119845893755351417) discusses replacing Astra's search for an anti-loop edit with a linear-program solve, taking less time and changing fewer entries. [Official embed endpoint](https://publish.twitter.com/oembed?url=https://twitter.com/nathanrs/status/2119845893755351417), [author's article](https://nathan.rs/posts/weight-space-lp/).

Neither retrieved root post specifies 0.02% as a shared lifetime allowance across multiple experiments.

## What the MIT/Astra and Nathan results count

Clarification from the original released setup and explanations: the original Astra search was not pre-restricted to layers 15 and 19 or only FFN output matrices. It could explore internal language weights and did try attention edits; the two FFN sites describe its final successful 50-pass edit. Its recorded explanation says those sites substantially amplified the repetition-associated signal. Nathan reused Astra's selected sites. This is evidence for investigating layer activity before selection, not a universal two-layer architecture rule. [Original setup](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math), [Astra's recorded explanations](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/runs/p50c/explanations.md).

MIT's original result targets 64 columns in each of two language MLP output matrices, layers 15 and 19. Each column contains 1,024 scalars, making 131,072 targeted entries; the article describes this as 0.016% of the model's nominal 0.8billion weights. This is one successful anti-loop edit, not a multi-task or lifetime budget rule. [Original MIT account](https://rikiyat.github.io/blog/weight-space-programming/).

Nathan's reproduction counts **actual changed BF16 entries relative to the original model**:130,188 for the reproduced Astra edit and16,291 for his LP edit using Astra's direction. His comparison uses the same small Qwen model and loop-removal behavior. It improves math and instruction-following outcomes, but the author explicitly limits generalization to other behaviors/models. [Primary results and limitations](https://nathan.rs/posts/weight-space-lp/), [full technical write-up](https://github.com/nathanrs/weight-space-lp/blob/a7de510b204cf5263780bf481198567225ded4c8/docs/WRITEUP.md).

The LP edit selects eight columns per layer, so its possible touched positions total16,384. The saved metadata records8,149 plus8,142 actual differences after BF16 rounding. Its export code constructs the candidate at high precision, casts it to BF16, and compares it with the original BF16 tensor. This explains why requested/touched and realized counts differ. [Export implementation](https://github.com/nathanrs/weight-space-lp/blob/a7de510b204cf5263780bf481198567225ded4c8/src/wslp/edits.py), [saved edit metadata](https://github.com/nathanrs/weight-space-lp/blob/a7de510b204cf5263780bf481198567225ded4c8/edits/shift_k8.json).

Neither the number of columns nor the number of independent direction coefficients equals the number of changed scalar weights. A rank-one update can contain many changed matrix entries. The LP's sparse selection is found for that fit; it is not evidence for choosing one universal fixed subset before unrelated robot tasks.

## What Deletion Tuning establishes

Deletion Tuning learns one binary keep/delete choice per eligible gate-projection weight. The pretrained values remain frozen; inference either retains an original value or uses zero. The candidate family is the language MLP gate projections. It does not edit arbitrary attention matrices, LoRA factors or a robot movement head. Its mask choices are learned through gradient-based post-training, rather than Astra manually editing numerical values. [Official method/code overview](https://github.com/agentic-learning-ai-lab/deleting-weights/blob/94f0340ebb574f95bb41d844165253a6785e215e/README.md), [training targets](https://github.com/agentic-learning-ai-lab/deleting-weights/blob/94f0340ebb574f95bb41d844165253a6785e215e/src/train_sft.py).

The paper's headline denominator is **all model parameters**. Its six reported GRPO runs end with 0.0347%–0.0459% of all parameters deleted. This is the final saved mask for each run, not an allowance summed over independent tasks. The initialization setting 1/2048 instead refers to a fraction of eligible gate-projection entries; it is not a 0.0488% cap over the whole model. The final learned fraction can change. The paper explicitly describes a sequence-of-tasks continual-learning test as future work. [Paper, especially Sections4–5 and AppendixB](https://arxiv.org/html/2611.10866v1).

The code's saved-mask statistics divide deleted positions by **masked positions**, which is a different denominator from the paper's all-model fraction. A caller must not label that statistic as a whole-model percentage. The mask stores one bit per eligible scalar; adapter file size is another distinct measure. [Mask statistics/storage implementation](https://github.com/agentic-learning-ai-lab/deleting-weights/blob/94f0340ebb574f95bb41d844165253a6785e215e/src/learnable_sparsity/sparse_linear.py).

The retention evidence is encouraging but does not support a generic claim that changing few weights prevents forgetting. Its prior-task results are from a language benchmark suite while training on math, not sequential robot tasks. The paper's random sparse-update comparison changes a similarly tiny fraction and still loses prior-task accuracy. The authors argue deletion itself matters. Our ordinary arbitrary-value edits do not automatically inherit that result. [Authors' retention analysis](https://agenticlearning.ai/deleting-weights/#retention).

## Mapping the ideas to this project's actual model

The [verified architecture](../../../../milestones/astra-weight-editor-agent-20261116/architecture-facts.json) has 24 shared language blocks, width 1,024 and MLP width 3,584, plus vision and a separate nine-output movement head. The [current Astra role](../../../../.codex/agents/astra_weight_editor.toml) permits internal language weights and internal adapters; it protects vision, movement head, embeddings/output, token adapter and final normalization.

There is no separate set of “reasoning-only” parameters. The same language blocks process observations, generate reasoning/markers and supply the feature consumed by the numerical head. Changing a language weight may affect both reasoning and motor proposals.

“Final vector output” needs a precise scope decision. The movement head predicts six motor changes, two stop controls and one return choice. Its final layer therefore affects more than just joint movement, and it is currently protected. Neither linked study tested changing this robot head. Do not silently unlock it or silently choose only some output rows.

For a literal percentage of total model parameters, count the actual delivered/loaded model once: every unique learned scalar, including frozen parts; count tied aliases once; exclude optimizer state, caches and training-only mask logits. Do not substitute the nominal 0.8B product name, an adapter-only checkpoint's entry count or only trainable parameters. Root is deriving the exact architecture count separately. For illustration only, 0.02% of exactly 800,000,000 would be 160,000 entries; that is not the verified Run2 allowance.

Root's verified historical Run 1 loaded architecture has **858,662,985 unique scalar parameters**, making a rounded-down 0.02% allowance **171,732**. This includes 100,592,896 vision parameters and 264,713 movement-head parameters. The architecture record SHA256 is `ddf8bb29191a08fd6b19714e21d1abfef8cbdaa73c7f44951f6364f89dc76be3`. It is evidence for Run 1, not proof of the delivered Phase2 v2 model; recount that model before using an allowance. [Historical loaded architecture](../../run-1/2026-11-17_G05/runner-01/service/architecture.json).

This also shows why edit scope matters separately from the whole-model percentage: 171,732 positions would be about 65% of this small movement head, even though it is 0.02% of the full model. A whole-model count alone does not make a head change small within that component.

Internal LoRA factors need special care. A few changed factor entries can change many entries of the effective dense matrix after merging. Counting native factor entries is a valid chosen rule, but is not directly comparable to Nathan's realized base-matrix differences. If comparable sparsity is the goal, either keep new LoRA edits out of scope or count effective merged differences as well. This is a recommendation to make the definition explicit, not an added restriction.

For native language tensors, compare the candidate after its actual BF16/float32 conversion with the original delivered tensor. Repeatedly modifying the same position should not be confused with changing a new position. Tiny requested changes that round back to the original are not realized differences under Nathan's count. No magnitude cap follows from these studies.

## Three meanings of a shared allowance

| Rule | What it permits | Consequence |
| --- | --- | --- |
| Current model differences | At mostKpositions differ from the original in the current candidate/model. | Restoring a position can free capacity for another one. Many more thanKdifferent positions may be tried over time. |
| Distinct positions ever changed | The union of positions actually changed across the entire batch has size at mostK. | Restoring one does not free a new position; revising an already-used position uses no new slot. Must specify whether rejected/test candidates count. |
| Fixed eligible subset | Choose at mostKallowed addresses, then write only there. | Strongest advance restriction; individual addresses must be chosen before trying alternatives elsewhere. Neither source establishes this as universally best. |

The user's “total across experiments” clearly argues against refilling the allowance per trial, but it does not by itself distinguish the first two rules or the treatment of rejected candidates. A persistent shared ledger would implement the chosen meaning; it must anchor every experiment to the same original checkpoint rather than resetting the reference to the incoming edited model.

## Practical recommendation for the decision

Use the proposed 0.02% as an explicitly user-chosen **single batch allowance**, calculated from the exact unique model count, with realized scalar differences and a clear shared reference. Keep current protected components unless the user expressly changes the movement-head scope. Prefer measured earlier-task retention over relying on the percentage as a guarantee. The existing general editing method can include zeroing a candidate without adopting Deletion Tuning's training machinery.

The actual choices still needing confirmation are: (1) current differences versus distinct-ever positions, including rejected candidates; (2) whether the numerical movement head becomes editable; (3) whether LoRA factor entries remain eligible under native-entry counting or need effective-matrix accounting. No choice or number was implemented by this research pass.

Subsequent user decisions supersede that earlier open-choice state: count only current native differences against original B0, restoring values frees positions, and keep adapters/LoRA plus movement output fixed. The user then required five unedited diagnostic experiments and a shared two-language-layer selection from that evidence before editing. The 0.02% calculation is unchanged. [Recorded approval](../preparation/approved-edit-policy.json), [current plan](../so-101-four-object-bin-plan.md).

## Source maturity and dependencies

Inspected Nathan code at commit`a7de510b204cf5263780bf481198567225ded4c8`:MIT license, 35 commits, GitHub API last push November 9 and no open issues. It uses Python 3.11–3.12, PyTorch, recent Transformers, SciPy/HiGHS and optional GPU evaluation dependencies. The small research code targets this particular anti-loop experiment; it is not a ready robot editor. [Repository](https://github.com/nathanrs/weight-space-lp), [dependency declaration](https://github.com/nathanrs/weight-space-lp/blob/a7de510b204cf5263780bf481198567225ded4c8/pyproject.toml).

Inspected Deletion Tuning at commit`94f0340ebb574f95bb41d844165253a6785e215e`:MIT license, single release commit last pushed November 10. Its one open issue requests evaluation verification rather than documenting a reproduced correctness defect. The release has separate SFT/GRPO/SDFT environments and training integrations; do not install those dependencies into the current Qwen or simulator environment for a simple edit-count rule. [Repository](https://github.com/agentic-learning-ai-lab/deleting-weights), [SFT requirements](https://github.com/agentic-learning-ai-lab/deleting-weights/blob/94f0340ebb574f95bb41d844165253a6785e215e/requirements_sft.txt).
