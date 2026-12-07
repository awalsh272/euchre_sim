"""Rule options for two-handed euchre."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TwoHandedEuchreConfig"]

_FIRST_LEAD = ("non_dealer", "caller", "dealer")
_FLIP = ("after_trick", "immediate")
_SCORING = ("standard", "per_trick")


@dataclass(frozen=True)
class TwoHandedEuchreConfig:
    """Rule options for two-handed euchre.

    Each player receives 4 face-down cards, 4 face-up cards on top of them, and a
    4-card hand. All 24 cards are dealt.

    Parameters
    ----------
    first_lead : {"non_dealer", "caller", "dealer"}, default "non_dealer"
        Who leads the first trick.
    flip_timing : {"after_trick", "immediate"}, default "after_trick"
        When a face-down card is turned up after the card above it is played.
    stick_the_dealer : bool, default True
        If ``True`` the dealer must call trump after the non-dealer passes. If
        ``False`` the dealer may also pass, and the hand scores nothing.
    tricks_to_make : int, default 7
        Tricks the caller needs to score.
    total_tricks : int, default 12
        Tricks per hand (fixed by the 4/4/4 layout; exposed for clarity).
    scoring : {"standard", "per_trick"}, default "standard"
        ``"standard"``: caller scores ``points_make`` for making it,
        ``points_march`` for taking every trick, and the defender scores
        ``points_euchre`` if the caller fails. ``"per_trick"``: each player scores one
        point per trick, but a euchred caller scores 0 and the defender scores all
        ``total_tricks``.
    points_make : int, default 1
        Points for making the call.
    points_march : int, default 2
        Points for taking every trick.
    points_euchre : int, default 2
        Points the defender scores when the caller is euchred.
    target_score : int, default 10
        Game target (used by match-level analysis; per-hand analysis ignores it).
    """

    first_lead: str = "non_dealer"
    flip_timing: str = "after_trick"
    stick_the_dealer: bool = True
    tricks_to_make: int = 7
    total_tricks: int = 12
    scoring: str = "standard"
    points_make: int = 1
    points_march: int = 2
    points_euchre: int = 2
    target_score: int = 10

    def __post_init__(self) -> None:
        if self.first_lead not in _FIRST_LEAD:
            raise ValueError(f"first_lead must be one of {_FIRST_LEAD}")
        if self.flip_timing not in _FLIP:
            raise ValueError(f"flip_timing must be one of {_FLIP}")
        if self.scoring not in _SCORING:
            raise ValueError(f"scoring must be one of {_SCORING}")
        if self.total_tricks != 12:
            raise ValueError("total_tricks is fixed at 12 by the 4/4/4 layout")
        if not 1 <= self.tricks_to_make <= self.total_tricks:
            raise ValueError("tricks_to_make must be between 1 and total_tricks")

    def score(self, caller_tricks: int) -> tuple[int, int]:
        """Return ``(caller_points, defender_points)`` for a finished hand.

        Parameters
        ----------
        caller_tricks : int
            Tricks taken by the player who called trump.

        Returns
        -------
        tuple of int
            Points for the caller and for the defender.
        """
        made = caller_tricks >= self.tricks_to_make
        if self.scoring == "per_trick":
            if made:
                return caller_tricks, self.total_tricks - caller_tricks
            return 0, self.total_tricks
        if not made:
            return 0, self.points_euchre
        if caller_tricks == self.total_tricks:
            return self.points_march, 0
        return self.points_make, 0

    def caller_value(self, caller_tricks: int) -> int:
        """Return the zero-sum value of a hand from the caller's side.

        Parameters
        ----------
        caller_tricks : int
            Tricks taken by the caller.

        Returns
        -------
        int
            ``caller_points - defender_points``.
        """
        c, d = self.score(caller_tricks)
        return c - d
