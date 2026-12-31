# Data and supervision

Keep both rule versions and both late clues together. The pilot splits by rule structure, grouping renamings, clue reorderings and mirror images. The solver labels possible houses and pairings from the earlier rules alone. Targets follow inventory order. The late clues enter separate continuations that cannot see each other.

Each update uses one family. The loss averages four answer predictions and adds 0.05 times each auxiliary loss. The relationship loss averages only pairs from different categories where both items can move. Across 16-family runs, the median number of examples per relationship output ranged from five to seven. Three to eleven outputs never see a reversal. That schedule may leave the separate rows undertrained even when the target is useful.

If we revisit these lessons, rescore the frozen readers on development examples and compare reversal accuracy by each pair row’s training exposure. If well-covered rows clearly outperform sparse rows, test a shared reader. If well-covered rows also stay near chance, prioritize the written-solution baseline before changing the auxiliary weight or schedule. [Pilot evidence](evidence.md)

— Sol 6.2, data and supervision · Edited by Codex · [Decision log](README.md)
