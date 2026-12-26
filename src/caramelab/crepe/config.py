"""Typed configuration and validated presets for Crepe."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, fields

from .resolution import METHODS, check_resolution

PRESETS = {
    # 7-day and 1-day contexts, 10 retrieved days, calendar-type matching, no level shift.
    'default': dict(reconstruction='none'),
    # The default plus a damped level shift of each retrieved day towards the current level.
    'level_shift': dict(reconstruction='damped'),
}


@dataclass
class CrepeConfig:
    """All settings of a Crepe model.

    Use :meth:`from_preset` to start from a preset; every field can be passed to ``Crepe(...)`` or ``set_params``.

    Parameters
    ----------
    resolution_weights : tuple of 3 floats, default=(0.0, 0.5, 0.5)
        Weights of the 28-day, 7-day and 1-day context distances.
    distance : str, default='hybrid'
        'hybrid' (raw values + statistics + normalised shape + day-part groups) or 'raw'.
    n_analogues : int, default=10
        Past days whose continuations are averaged.
    calendar_match : str, default='daytype'
        'daytype' (weekday / Saturday / Sunday-or-holiday), 'weekday' or 'none': retrieved days whose
        continuation falls on a different calendar type are penalised.
    calendar_penalty : float, default=5.0
        That penalty: distance x (1 + calendar_penalty).
    max_missing_context_days : int, default=3
        Missing days tolerated in a 28-day context (the last day must be complete).
    reconstruction : str, default='none'
        'none' (average continuations as they were) or 'damped' (shift each towards today's level by alpha =
        damping_floor + (1 - damping_floor) x retrieval confidence).
    damping_floor : float, default=0.5
        Lowest alpha of the damped shift.
    peak_tolerance : int, default=2
        +/- hours of the window whose probability the peak decision maximises.
    refit_months : int, default=3
        Months of new data after which update() re-normalises the features.
    fallback : bool, default=True
        Fill days the model cannot forecast with the persistence ensemble (flagged in output).
    fallback_days : int, default=7
        Days averaged by the persistence ensemble.
    exog_weight : float, default=0.25
        Weight of the target-day external distance added to the retrieval distance (0 = off).
    exog_relevance : bool, default=True
        Weight each retrieval variable by how its daily mean tracks the daily total.
    exog_min_rho : float, default=0.1
        Below this absolute Spearman correlation a retrieval variable gets weight 0.
    exog_correction : bool, default=True
        Gated multiplicative correction of the daily level from external daily features.
    exog_correction_alpha : float, default=30.0
        Ridge penalty of that correction.
    exog_correction_window : int, default=365
        Days of the model's own past forecasts the correction is fitted on.
    exog_correction_min_days : int, default=60
        Fewest such days needed to correct at all.
    exog_gate_window : int, default=56
        Days over which corrected and uncorrected errors are compared (adaptive gate).
    exog_gate_min_days : int, default=14
        Fewest days needed for that comparison.
    exog_backtest_days : int, default=365
        Days before the fit cut forecast at fit time to train the correction.
    exog_calendar : bool, default=True
        Add holiday / day-before / day-after / bridge-day flags to the correction features when holidays are
        given.
    exog_correction_leads : int, default=6
        Which keeps the retrieval term only).
    exog_runup_weight : float, default=0.0
        Sustained conditions: weight of the distance between the issued daily inputs over the days before
        the target and the candidate's (0 = off; opt-in, see the guide).
    exog_category_weight : float, default=0.25
        Weight of binary / categorical / cyclical retrieval variables (only those named in
        retrieval_variables; none are used by default).
    target_resolution : None, float or 'auto', default=None
        0.1 or 0.001, or 'auto' (inferred from the last 7 days of observations only, at fit and again at
        every update; an explicit value always wins).
    resolution_reconcile : str, default='horizon'
        'day' (round each day on its own), or for comparison 'stream' / 'nearest'.
    resolution_allocation : str, default='shape'
        'shape' (closest to the continuous profile) or 'analogue' (closest, in expected absolute deviation,
        to the retrieved past continuations: keeps their zero / timing pattern).
    lower_bound : float, default=0.0
        Hard bounds of every hourly value (upper None = unbounded); also applied to the continuous forecast.
    upper_bound : float or None, default=None
        Hard bounds of every hourly value (upper None = unbounded); also applied to the continuous forecast.
    output_dtype : str, default='float64'
        'float64' (default, for every resolution) or 'Int64' (integer resolutions only; nullable pandas
        integers).
    annual_memory : str, default='off'
        'off' (default: the native model, bit-identical), 'auto' (fit establishes per lead group whether the
        annual retrieval expert helps on the last annual_selection_days; if not, the native retrieval is
        kept) or 'force' (annual_weight as given, chosen by you).
    annual_weight : float or sequence of 7 floats, default=0.0
        Share of the forecast given to the annual expert ('force'; float or 7 per-lead values).
    annual_radius : int, default=28
        +/- days around the target 364k days earlier whose continuations form the annual pool.
    annual_years : int, default=2
        Prior years in the pool.
    annual_reconstruction : str, default='ratio'
        'ratio' (rescale annual continuations to the current 7-day level, clipped [0.5, 2]) or 'none' (as
        observed).
    annual_min_candidates : int, default=5
        Fewest annual candidates needed on a day (else that day is native).
    annual_grid : tuple of float, default=(0.15, 0.3, 0.5)
        Candidate weights tried by 'auto'.
    annual_selection_days : int, default=365
        Days of completed history (before the fit end) the establishment scores.
    annual_min_gain : float, default=0.03
        Smallest daily-total gain accepted (0.03 = 3%).
    annual_max_nmae_loss : float, default=0.01
        Largest hourly NMAE loss accepted (0.01 = 1%).
    annual_max_peak_loss : float, default=0.02
        Largest peak-hit loss accepted (0.02 = 2 percentage points).
    annual_min_days : int, default=60
        Fewest eligible validation days needed to establish anything.
    annual_min_fold_wins : int, default=3
        Quarterly folds (of 4) the candidate must win; 3 of 4 halves the accepted weight.
    annual_reestablish_months : int, default=12
        Months after which update(refit) repeats the establishment.

    Notes
    -----
    The fields by topic:

    - **Retrieval**: ``resolution_weights``, ``distance``, ``n_analogues``, ``calendar_match``,
      ``calendar_penalty``, ``max_missing_context_days``
    - **Reconstruction**: ``reconstruction``, ``damping_floor``
    - **Peak**: ``peak_tolerance``
    - **Refit and fallback**: ``refit_months``, ``fallback``, ``fallback_days``
    - **External inputs (used only when fit() is given exog=...; see crepe.exog)**: ``exog_weight``,
      ``exog_relevance``, ``exog_min_rho``, ``exog_correction``, ``exog_correction_alpha``,
      ``exog_correction_window``, ``exog_correction_min_days``, ``exog_gate_window``, ``exog_gate_min_days``,
      ``exog_backtest_days``, ``exog_calendar``, ``exog_correction_leads``, ``exog_runup_weight``,
      ``exog_category_weight``
    - **Target resolution (see crepe.resolution; off by default)**: ``target_resolution``,
      ``resolution_reconcile``, ``resolution_allocation``, ``lower_bound``, ``upper_bound``, ``output_dtype``
    - **Adaptive annual memory (see crepe.annual; off by default, opt in)**: ``annual_memory``,
      ``annual_weight``, ``annual_radius``, ``annual_years``, ``annual_reconstruction``,
      ``annual_min_candidates``, ``annual_grid``, ``annual_selection_days``, ``annual_min_gain``,
      ``annual_max_nmae_loss``, ``annual_max_peak_loss``, ``annual_min_days``, ``annual_min_fold_wins``,
      ``annual_reestablish_months``
    """
    resolution_weights: tuple = (0.0, 0.5, 0.5)
    distance: str = 'hybrid'
    n_analogues: int = 10
    calendar_match: str = 'daytype'
    calendar_penalty: float = 5.0
    max_missing_context_days: int = 3
    reconstruction: str = 'none'
    damping_floor: float = 0.5
    peak_tolerance: int = 2
    refit_months: int = 3
    fallback: bool = True
    fallback_days: int = 7
    exog_weight: float = 0.25
    exog_relevance: bool = True
    exog_min_rho: float = 0.1
    exog_correction: bool = True
    exog_correction_alpha: float = 30.0
    exog_correction_window: int = 365
    exog_correction_min_days: int = 60
    exog_gate_window: int = 56
    exog_gate_min_days: int = 14
    exog_backtest_days: int = 365
    exog_calendar: bool = True
    exog_correction_leads: int = 6
    exog_runup_weight: float = 0.0
    exog_category_weight: float = 0.25
    target_resolution: object = None
    resolution_reconcile: str = 'horizon'
    resolution_allocation: str = 'shape'
    lower_bound: float = 0.0
    upper_bound: object = None
    output_dtype: str = 'float64'
    annual_memory: str = 'off'
    annual_weight: object = 0.0
    annual_radius: int = 28
    annual_years: int = 2
    annual_reconstruction: str = 'ratio'
    annual_min_candidates: int = 5
    annual_grid: tuple = (0.15, 0.3, 0.5)
    annual_selection_days: int = 365
    annual_min_gain: float = 0.03
    annual_max_nmae_loss: float = 0.01
    annual_max_peak_loss: float = 0.02
    annual_min_days: int = 60
    annual_min_fold_wins: int = 3
    annual_reestablish_months: int = 12

    def validate(self) -> 'CrepeConfig':
        """Check every field and normalise sequences to tuples.

        Returns
        -------
        CrepeConfig
            The configuration itself.

        Raises
        ------
        ValueError
            Listing every invalid field.
        """
        err = []
        w = tuple(float(x) for x in self.resolution_weights)
        if len(w) != 3 or any(x < 0 for x in w) or sum(w) <= 0:
            err.append('resolution_weights needs three non-negative values with a positive sum')
        if self.distance not in ('hybrid', 'raw'):
            err.append("distance must be 'hybrid' or 'raw'")
        if not (isinstance(self.n_analogues, int) and not isinstance(self.n_analogues, bool) and self.n_analogues >= 1):
            err.append('n_analogues must be an integer >= 1')
        if self.calendar_match not in ('daytype', 'weekday', 'none'):
            err.append("calendar_match must be 'daytype', 'weekday' or 'none'")
        if self.calendar_penalty < 0:
            err.append('calendar_penalty must be >= 0')
        if not (isinstance(self.max_missing_context_days, int) and 0 <= self.max_missing_context_days <= 14):
            err.append('max_missing_context_days must be an integer from 0 to 14')
        if self.reconstruction not in ('none', 'damped'):
            err.append("reconstruction must be 'none' or 'damped'")
        if not 0 <= self.damping_floor <= 1:
            err.append('damping_floor must be between 0 and 1')
        if not (isinstance(self.peak_tolerance, int) and 0 <= self.peak_tolerance <= 6):
            err.append('peak_tolerance must be an integer from 0 to 6')
        if not self.exog_weight >= 0:
            err.append('exog_weight must be >= 0')
        if not (self.exog_runup_weight >= 0 and self.exog_category_weight >= 0):
            err.append('exog_runup_weight and exog_category_weight must be >= 0')
        if isinstance(self.exog_correction_leads, bool) or not isinstance(self.exog_correction_leads, int) \
                or not 1 <= self.exog_correction_leads <= 7:
            err.append('exog_correction_leads must be an integer from 1 to 7')
        if not 0 <= self.exog_min_rho < 1:
            err.append('exog_min_rho must be in [0, 1)')
        if not self.exog_correction_alpha > 0:
            err.append('exog_correction_alpha must be > 0')
        if (isinstance(self.exog_correction_min_days, int) and isinstance(self.exog_correction_window, int)
                and self.exog_correction_min_days > self.exog_correction_window):
            err.append('exog_correction_min_days cannot exceed exog_correction_window')
        for k in ('refit_months', 'fallback_days', 'exog_correction_window', 'exog_correction_min_days',
                  'exog_gate_window', 'exog_gate_min_days', 'exog_backtest_days'):
            v = getattr(self, k)
            if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
                err.append(f'{k} must be an integer >= 1')
        err += check_resolution(self.target_resolution, self.lower_bound, self.upper_bound)
        if self.resolution_reconcile not in METHODS:
            err.append(f'resolution_reconcile must be one of {METHODS}')
        if self.resolution_allocation not in ('shape', 'analogue'):
            err.append("resolution_allocation must be one of ('shape', 'analogue')")
        if self.output_dtype not in ('float64', 'Int64'):
            err.append("output_dtype must be 'float64' or 'Int64'")
        elif self.output_dtype == 'Int64' and self.target_resolution is None:
            err.append("output_dtype='Int64' needs an integer target_resolution")
        elif (self.output_dtype == 'Int64' and isinstance(self.target_resolution, (int, float))
              and not float(self.target_resolution).is_integer()):
            err.append("output_dtype='Int64' needs an integer target_resolution (got a fractional increment)")
        if self.annual_memory not in ('off', 'auto', 'force'):
            err.append("annual_memory must be 'off', 'auto' or 'force'")
        aw = self.annual_weight
        ws = [aw] if isinstance(aw, (int, float)) and not isinstance(aw, bool) else list(aw) if isinstance(aw, (list, tuple)) else None
        if ws is None or not ws or len(ws) > 7 or any(not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in ws):
            err.append('annual_weight must be a weight in [0, 1] or up to 7 per-lead weights')
        if self.annual_reconstruction not in ('ratio', 'none'):
            err.append("annual_reconstruction must be 'ratio' or 'none'")
        for k, lo in dict(annual_radius=1, annual_years=1, annual_min_candidates=1, annual_selection_days=90,
                          annual_min_days=14, annual_reestablish_months=1).items():
            v = getattr(self, k)
            if not (isinstance(v, int) and not isinstance(v, bool)) or v < lo:
                err.append(f'{k} must be an integer >= {lo}')
        if isinstance(self.annual_years, int) and self.annual_years > 5:
            err.append('annual_years must be at most 5')
        g = tuple(self.annual_grid)
        if not g or any(not 0 < x <= 1 for x in g):
            err.append('annual_grid must hold weights in (0, 1]')
        if not (isinstance(self.annual_min_fold_wins, int) and 1 <= self.annual_min_fold_wins <= 4):
            err.append('annual_min_fold_wins must be an integer from 1 to 4')
        for k in ('annual_min_gain', 'annual_max_nmae_loss', 'annual_max_peak_loss'):
            if not 0 <= getattr(self, k) < 1:
                err.append(f'{k} must be in [0, 1)')
        if err:
            raise ValueError('invalid Crepe configuration: ' + '; '.join(err))
        self.resolution_weights = w
        self.annual_grid = g
        if isinstance(self.annual_weight, list):
            self.annual_weight = tuple(self.annual_weight)
        return self

    @classmethod
    def from_preset(cls, preset='default', **overrides) -> 'CrepeConfig':
        """Configuration of a preset with optional overrides.

        Parameters
        ----------
        preset : str, default='default'
            Name of a preset in ``PRESETS``.
        **overrides
            Fields that replace the preset's values.

        Returns
        -------
        CrepeConfig
            The validated configuration.

        Raises
        ------
        ValueError
            If the preset or a field name is unknown, or a value is invalid.
        """
        if preset not in PRESETS:
            raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
        names = {f.name for f in fields(cls)}
        bad = sorted(set(overrides) - names)
        if bad:
            raise ValueError(f'unknown parameter(s) {bad}; valid: {sorted(names)}')
        return cls(**{**PRESETS[preset], **overrides}).validate()

    def to_dict(self) -> dict:
        """Configuration as a JSON-compatible dict (sequences as lists).

        Returns
        -------
        dict
        """
        d = dataclasses.asdict(self)
        d['resolution_weights'] = list(d['resolution_weights'])
        d['annual_grid'] = list(d['annual_grid'])
        if isinstance(d['annual_weight'], tuple):
            d['annual_weight'] = list(d['annual_weight'])
        return d

    def to_json(self) -> str:
        """Configuration as a JSON string (sorted keys), as stored by ``save``.

        Returns
        -------
        str
        """
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)

    @classmethod
    def from_dict(cls, d) -> 'CrepeConfig':
        """Configuration from a dict as produced by :meth:`to_dict`.

        Parameters
        ----------
        d : dict
            Field values; lists are accepted for sequence fields.

        Returns
        -------
        CrepeConfig
            The validated configuration.
        """
        d = dict(d)
        for k in ('resolution_weights', 'annual_grid', 'annual_weight'):
            if isinstance(d.get(k), list):
                d[k] = tuple(d[k])
        return cls(**d).validate()
