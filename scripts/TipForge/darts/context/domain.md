# Domain Terminology: Darts

- **Visit / Turn:** A player's 3-dart turn at the oche (`turn_score`, `current_score`).
- **Leg:** A single game from 501 down to 0 ending on a double (`DO (1|2|3)` indicates which dart of the visit hit the winning double).
- **Set:** A collection of legs (e.g., Best of 5 legs per set in `Best of S sets` formats like the World Championship).
- **PPR (Points Per Round / 3-Dart Average):** Average points scored per 3-dart visit.
- **With Throw / Against Throw (`p_hold`):** Whether a player starts the leg (`starting_opponent_index`); `p_hold` is the probability of winning a leg when throwing first.
- **Cork:** Bullseye throw deciding who throws first in the opening/deciding leg (`cork_winner`).
- **Floor vs. TV Stage:** Non-televised arena events (e.g., `Players Championship`) vs. televised stage majors (e.g., `UK Open`, `World Matchplay`).
- **Closing Odds:** Final pre-match bookmaker odds just before match start; beating closing odds long-term indicates genuine predictive edge.
