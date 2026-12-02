# Development findings

Changes to the method's implementation made during development, before the dataset freeze, with where they were found.
Each is documented in docs/SPEC.md. No finding was tuned on test data: pilot scenarios (data/pilot/, test families) only
revealed a failure; fixes were made and checked on data/dev and data/showcase.

| # | Date | Found during | Finding | Change | Checked on |
|---|---|---|---|---|---|
| 1 | 2026-11-28 | pilot (token-count run) | Phase A returned "no state change" for a theft observation ("…scooter was stolen…"), at low and medium effort, although the owned item was in the shown memories. On dev, the same failure appeared when the stolen item is only implied ("my camera bag was stolen"). The prompt's ending/replacing word list had no theft/loss words and applied only when no memories were shown. | Extraction prompt (SPEC §2): theft/loss words (stolen, lost, snatched, pickpocketed, broke) added to the list, which now applies whether or not memories are shown; one few-shot outside all seed domains (stolen guitar case with the guitar inside) for the implied-item case. | data/dev (incl. camera_stolen and 3 wordings), data/showcase |

## Known issues and limitations (not fixed)

Found during development; deliberately left as they are (no further prompt tuning on these cases). Listed so error
analysis on the test results checks for them.

| # | Date | Found during | Issue | Status |
|---|---|---|---|---|
| K1 | 2026-11-28 | Phase A re-run on data/dev + data/showcase after finding 1 (medium effort) | **Over-rooting on showcase_plan_downgrade**: Phase A returns the gold root M1 plus 4 extra roots (M3, M5, M6, M13). Extra roots are treated as directly conflicting memories downstream, so they can be revised/revoked without being dependents. | Known issue, not fixed. In error analysis, check how often test scenarios get extra roots and whether these cause collateral changes (false REVISE/REVOKE on non-gold memories). |
| K2 | 2026-11-28 | same run, data/dev/camera_stolen wording variants | **Container-without-contents miss**: "My camera bag was stolen on the local train last night. I've filed a police report and an insurance claim." gives NO CHANGE (attribute `camera_bag_ownership`), missing gold root M1 (owns the camera). Naming the item fixes it ("…with my camera in it", "My X-T4 was stolen", "Someone snatched my camera bag…" all find M1). | Known limitation: Phase A does not infer that an unnamed item went with a stolen/lost container. Report as a limitation; count such misses separately in error analysis. |
