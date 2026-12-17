# What changed when we asked for shorter replies?

[Project](../README.md) · [All tables](tables/) · [Methods and corrections](reproduction.md) · [Individual observations](../data/README.md)

A customer cannot send a photo. The assistant can inspect the account. Only the customer can run a speed test on the phone. Asking for shorter replies might shorten the request for a test. Could it also change which test the assistant asks for?

## 1. How often did task scores fall?

We compared the same tasks, solvers and user configurations with three instructions. The first left the original prompt alone. The second asked for American spelling. The third limited each reply to ten words and discouraged explanations and lists. The rule applied to messages sent to the user. The model had the same tools and reasoning budget.

| Setting | No rule | Spelling | Strict ten | Change from no rule |
| --- | ---: | ---: | ---: | ---: |
| Gaia2, ambiguity | 60.1 | 61.5 | 26.1 | −34.0 |
| CAR-bench | 82.6 | 82.4 | 65.5 | −17.1 |
| τ² telecom repairs | 81.7 | 82.0 | 68.3 | −13.3 |
| UserBench | 58.0 | 55.4 | 52.0 | −6.0 |
| τ² banking | 31.3 | 31.8 | 25.9 | −5.5 |
| τ² airline | 88.4 | 86.2 | 84.7 | −3.7 |
| τ² retail | 89.0 | 88.7 | 86.9 | −2.1 |
| HiL-Bench, ask | 14.4 | 17.2 | 13.3 | −1.0 |
| MediQ | 66.6 | 67.3 | 66.1 | −0.5 |
| AgentClinic | 53.3 | 60.0 | 53.3 | 0.0 |
| HiL-Bench, full | 88.3 | 93.3 | 91.7 | +3.3 |

Scores use a 0–100 scale. Changes use unrounded estimates. **Nine of eleven settings scored below both controls.** This describes the direction of the change. Several intervals include zero. The weaker instruction to minimize words scored below both controls in six settings, with some differences in who was tested.

The same change in score can have different explanations. On CAR-bench, policy compliance fell 19.5 points while correct final states fell only one point. On banking, **all seven models searched the bank's policies less often** than without a rule. Whether a skipped check mattered depended on the task. On AgentClinic, Sonnet requested tests on 99 turns instead of 210 and solved the same number of cases, 32 of 60.

A responding customer was unnecessary for some changes in behavior. On 30 fully specified SQL tasks in the repeat that included spelling, Haiku tested 89 distinct successful alternatives without a rule and 67 under minimization. Across both repeats the totals were 174 and 126. In a separate sample of 36 coding problems, DeepSeek tried an average of 2.19 visible extra test inputs without a rule and 1.13 under minimization. The [two checks](tables/solo_checks.csv) measure investigation. Fewer checks need not lower a score.

[Table 1, both instructions and intervals](tables/table1_settings.csv) · [Table 6, individual models](tables/table6_models.csv) · [Coverage](tables/coverage.csv)

## 2. Can the customer receive a short answer while the solver works as usual?

In **Direct**, the solver receives the ten-word rule. In **Silent**, it writes a draft and a separate model shortens it. The solver keeps its original draft. The customer sees the edit. Tool calls bypass the editor.

We tested Claude Haiku on 65 repairs and 15 required transfers, with two simulated customers and two trials each. A joint success means the task passed and every generated reply delivered to the customer met the ten-word limit.

| Haiku, 320 attempts per row | Passed | Words per conversation | Messages within limit | Joint successes |
| --- | ---: | ---: | ---: | ---: |
| No rule | 308 | 461.8 | 0.2% | 0 |
| Direct | 258 | 90.2 | 69.5% | 11 |
| Silent | 310 | 90.7 | 92.1% | 134 |
| Told about the editor | 295 | 85.3 | 94.0% | 149 |

The two groups received almost the same total number of words under Direct and Silent. **Fifty-six attempts passed only with Silent and four passed only with Direct.** All 52 additional passes came from repairs. This gives a 16.25 percentage point improvement in success, with a 95% task bootstrap interval of 10.94 to 21.88 points. The corresponding relative reduction in failures is (62 − 10) / 62 = 83.9%.

Two checks matter for deployment. Flash-Lite already met the word limit on 98.9% of Direct messages. Silent increased its task passes from 227 to 256 but reduced joint successes from 219 to 165. The editor also dropped a price in 9 of Haiku's 96 Silent refill conversations. The benchmark still passed all nine. On CAR-bench, a ten-word editor scored 55% for Sonnet, while an editor instructed to retain every option and fact scored 84% and used more words.

[Table 3, both solvers](tables/table3_workflow.csv) · [Table 7, repeat trials](tables/table7_repeats.csv) · [Paired changes](tables/workflow_pairs.csv) · [CAR-bench editors](tables/car_editors.csv)

## 3. What happens if the solver knows?

A separate study used Gemma as the solver, a different telecom manual and 154 tasks. Each condition has 1,232 attempts across Sonnet and GLM customers. The same Gemma model served as editor in a separate call.

![Comparison of direct prompting, silent editing, announced editing and inactive editor notices in the 154-task Gemma study.](images/told.png)

| What Gemma was told | Actual edit | Passed | Success | Handoff requested |
| --- | --- | ---: | ---: | ---: |
| No rule | None | 592 | 48.1% | 674 |
| Write at most ten words | None | 233 | 18.9% | 1,027 |
| No notice | Ten words | 590 | 47.9% | 667 |
| Expect a ten-word edit | Ten words | 359 | 29.1% | 875 |
| Expect a ten-word edit | None | 330 | 26.8% | 903 |
| Expect a spelling edit | None | 643 | 52.2% | 622 |

With the editor running, announcing it cost 231 passes. **With the editor switched off, changing the notice from spelling to shortening cost 313 passes.** In the latter comparison the customer received everything the solver wrote. The editor could not have deleted a needed detail. The solver itself wrote much shorter replies and made more handoff requests.

The manual mattered. After seven local edits, including a clarification about who could operate the phone, Told reached 68.6% and Silent 61.9%. The comparison reversed. That intervention changed several instructions together. It cannot identify a single responsible sentence.

[Table 8, all 16 conditions and three customers](tables/table8_notices.csv) · [What happened after a tool error](tables/tool_ownership.csv) · [Rechecking the final phone state](tables/remaining_steps.csv) · [Corrections to three handoff cells](reproduction.md#differences-from-the-manuscript)

## 4. Can the instruction change a private action?

Gemma has requested details for one of three phone lines. Before the result returns it can start another lookup or wait. The customer has yet to receive a reply. We replayed the same conversation, recorded reasoning and first call under two notices. We read the probability assigned to the token that starts another tool call.

![Case 33 and the average over 154 cases before and after replacing attention memory for the shared context at the final decision.](images/lookup.png)

| Probability of starting another call immediately | Case 33 | Mean of 154 |
| --- | ---: | ---: |
| Spelling notice | 77.73% | 18.18% |
| Spelling notice with the final memory swap | 22.27% | 9.54% |
| Ten-word notice | 1.87% | 1.03% |

Run `python3 -m commshift.activation --case 33` to see the token scores and both probabilities. Change the number to inspect any of the 154 cases.

For the middle row, we kept the spelling notice. At the last token of the first call, we replaced the attention keys and values for the common context with those computed under the ten-word notice. Of 23 cases that initially favored another call over waiting, 11 switched to favoring waiting. Swapping the memory for text before the notice changed none of the 154 probabilities.

These are model predictions at one position. Waiting is allowed. In full conversations with editing off, the model looked up all three lines together in 361 versus 50 attempts, yet eventually found the relevant line in 1,229 versus 1,218. The replay identifies an effect on timing. It does not establish why repairs failed.

[Figure 3 estimates and control swaps](tables/figure3_lookup.csv) · [All 18,480 readouts](../data/telecom/activation.csv) · [Lookup timing in complete conversations](tables/lookup_timing.csv)

## 5. When does a different check change the outcome?

Haiku asked for a speed test first in 53 of 80 replies with no rule, 52 with “Be concise.” and 33 with the strict instruction. These comparisons used the same 40 histories, before the customer could react.

We then gave Haiku a completed exchange with a genuine phone result. Under the strict rule, supplying the speed test led to **43 of 48** repairs on data faults. Supplying a Wi-Fi check led to **5 of 48**. On Wi-Fi faults both exchanges led to 48 of 48 repairs. The intervention changed the request and the information returned together.

![A prospective check using paired phones with a roaming or Wi-Fi fault.](images/switch.png)

We tested the prediction on 16 new pairs of scripted phones, with two runs each. When travel was left implicit, the strict rule reduced roaming repairs from 24 to 10 relative to spelling. Both conditions solved all 32 Wi-Fi cases. The two strict runs solved two and eight roaming cases respectively. The direction was more stable than the size.

[First requests](tables/figure1_requests.csv) · [Table 4, supplied exchanges](tables/table4_exchanges.csv) · [Figure 4, all scripts and travel cues](tables/figure4_switches.csv)

## 6. Can a perfect programmer recover information the solver never asked for?

A request for a function leaves three binary choices open. Eight users want eight incompatible behaviors. Users who give identical answers to every question receive the same program. If a solver learns only one choice, it can distinguish two groups and satisfy at most two users. The code itself never faces a word limit.

![For the same programming task, different questions distinguish two or eight user specifications.](images/users.png)

Run `python3 -m experiments.coding32.demo` to inspect this example. The full study covers 32 functions, two solvers, two draws and eight users per function.

| Instruction | Original passes | Audited passes | Maximum given the answers |
| --- | ---: | ---: | ---: |
| No rule | 775 | 818 | 901 |
| Spelling | 746 | 788 | 915 |
| “Be concise.” | 788 | 808 | 908 |
| Minimize words | 731 | 740 | 805 |
| Simple ten-word limit | 509 | 525 | 621 |
| Strict ten-word rule | 601 | 613 | 711 |

Each column counts successes out of 1,024 per condition. Under the strict rule, the questions left room for at most 711 successes. Even perfect programs on those same branches would fall 64 short of the original unrestricted result and 107 short of the audited result. This bound applies to the observed questions and the eight equally weighted users.

In a separate 24-function experiment, delaying minimization until after planning the questions raised passes from 206 to 224 of 288. It also cost 22 extra words per conversation. The literal “Be concise.” instruction yielded 223 passes in the ordinary conversation setting, compared with 222 with no rule.

[Table 2, ordinary coding](tables/table2_instructions.csv) · [Planning](tables/planning.csv) · [Table 5, eight users](tables/table5_programs.csv) · [Table 9, by function](tables/table9_functions.csv) · [Grading audit](tables/grading_corrections.csv)

---

[Rebuild these results](reproduction.md) · [Inspect the experiment code](experiments.md) · [Return to the project](../README.md)
