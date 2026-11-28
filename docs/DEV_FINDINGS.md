# Development findings

Changes to the method's implementation made during development, before the dataset freeze, with where they were found.
Each is documented in docs/SPEC.md. No finding was tuned on test data: pilot scenarios (data/pilot/, test families) only
revealed a failure; fixes were made and checked on data/dev and data/showcase.

| # | Date | Found during | Finding | Change | Checked on |
|---|---|---|---|---|---|
| 1 | 2026-11-28 | pilot (token-count run) | Phase A returned "no state change" for a theft observation ("…scooter was stolen…"), at low and medium effort, although the owned item was in the shown memories. On dev, the same failure appeared when the stolen item is only implied ("my camera bag was stolen"). The prompt's ending/replacing word list had no theft/loss words and applied only when no memories were shown. | Extraction prompt (SPEC §2): theft/loss words (stolen, lost, snatched, pickpocketed, broke) added to the list, which now applies whether or not memories are shown; one few-shot outside all seed domains (stolen guitar case with the guitar inside) for the implied-item case. | data/dev (incl. camera_stolen and 3 wordings), data/showcase |
