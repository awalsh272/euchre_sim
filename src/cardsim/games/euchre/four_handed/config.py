"""Rule options for four-handed (partnership) euchre."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FourHandedEuchreConfig"]


@dataclass(frozen=True)
class FourHandedEuchreConfig:
    """Rule options for four-handed partnership euchre.

    Seats 0 and 2 are partners, as are 1 and 3. Each seat is dealt 5 cards and the
    other 4 form the kitty, whose top card is turned up. The maker's side needs 3 of
    the 5 tricks.

    Parameters
    ----------
    stick_the_dealer : bool, default True
        If ``True`` the dealer must name trump when everyone passes twice. If
        ``False`` the dealer may pass too, and the hand scores nothing.
    allow_alone : bool, default True
        Whether the maker may go alone (the maker's partner sits the hand out).
        Defenders never go alone.
    tricks_to_make : int, default 3
        Tricks the makers need to score.
    points_make : int, default 1
        Points for making it (3 or 4 tricks), alone or not.
    points_march : int, default 2
        Points for taking all 5 tricks with a partner.
    points_alone_march : int, default 4
        Points for taking all 5 tricks alone.
    points_euchre : int, default 2
        Points the defenders score when the makers are euchred.
    target_score : int, default 10
        Game target (used by match-level analysis and the web game).
    """

    stick_the_dealer: bool = True
    allow_alone: bool = True
    tricks_to_make: int = 3
    points_make: int = 1
    points_march: int = 2
    points_alone_march: int = 4
    points_euchre: int = 2
    target_score: int = 10

    total_tricks = 5
    """int: Tricks per hand (fixed by the 5-card deal)."""

    def __post_init__(self) -> None:
        if not 1 <= self.tricks_to_make <= self.total_tricks:
            raise ValueError("tricks_to_make must be between 1 and 5")
        for name in ("points_make", "points_march", "points_alone_march", "points_euchre"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.target_score < 1:
            raise ValueError("target_score must be positive")

    def score(self, maker_tricks: int, alone: bool = False) -> tuple[int, int]:
        """Return ``(maker_points, defender_points)`` for a finished hand.

        Parameters
        ----------
        maker_tricks : int
            Tricks taken by the makers' side.
        alone : bool, default False
            Whether the maker went alone.

        Returns
        -------
        tuple of int
            Points for the makers' side and for the defenders' side.
        """
        if maker_tricks < self.tricks_to_make:
            return 0, self.points_euchre
        if maker_tricks == self.total_tricks:
            return (self.points_alone_march if alone else self.points_march), 0
        return self.points_make, 0

    def maker_value(self, maker_tricks: int, alone: bool = False) -> int:
        """Return the zero-sum value of a hand from the makers' side.

        Parameters
        ----------
        maker_tricks : int
            Tricks taken by the makers' side.
        alone : bool, default False
            Whether the maker went alone.

        Returns
        -------
        int
            ``maker_points - defender_points``.
        """
        m, d = self.score(maker_tricks, alone)
        return m - d
