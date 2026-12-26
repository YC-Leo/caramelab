"""Typed configuration and validated presets for Affogato."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, fields

from .resolution import METHODS, check_resolution

PRESETS = {
    # Correction kept for all 7 days, shape from similar past days only, no annual terms, residual half-life 14 days.
    'default': dict(switch_lead=8, shape_ewma_weight=0.0, use_season=False, resid_halflife=14),
    # Corrected regression for days 1-2, then a smoothed recent profile (ignores the day of the week) for days 3-7.
    'smooth_profile': dict(switch_lead=3, shape_ewma_weight=0.5, use_season=True, resid_halflife=28),
    # The default with monthly refits and a smaller minimum training set, for series with about 3 months of history.
    'short_history': dict(switch_lead=8, shape_ewma_weight=0.0, use_season=False, resid_halflife=14,
                          min_train_rows=20, refit_months=1),
}


@dataclass
class AffogatoConfig:
    """All settings of an Affogato model.

    Use :meth:`from_preset` to start from a preset; every field can be passed to ``Affogato(...)`` or ``set_params``.

    Parameters
    ----------
    alpha : float, default=20.0
        Ridge regularisation strength.
    train_window_days : int, default=365
        Days of history each refit uses.
    min_train_rows : int, default=60
        Fewest usable training days for a refit (fewer -> no model, fallback rows).
    refit_months : int, default=3
        Months between scheduled refits when update() adds data (3 = quarterly).
    use_weekday : bool, default=True
        Day-of-week indicators of the target day.
    use_season : bool, default=False
        Annual sine/cosine terms of the target day.
    use_history : bool, default=True
        Recent-history features (log totals over 3-56 days, four-hour blocks, level, trend).
    use_holidays : bool, default=False
        Holiday flag of the target day (needs holidays= in fit).
    shape_ewma_weight : float, default=0.0
        Weight of the smoothed recent profile; the rest comes from similar past days.
    n_analogues : int, default=20
        Similar past days averaged into the shape.
    shape_halflife : float, default=7.0
        Half-life (days) of the smoothed recent profile.
    analogue_library_days : int, default=365
        How far back similar days are searched.
    resid_halflife : float, default=14.0
        Half-life (days) of the weighting of past errors at the same lead.
    resid_window : int, default=112
        Days of past errors considered.
    resid_min_obs : int, default=7
        Fewest past errors needed before correcting.
    switch_lead : int, default=8
        First lead (day) served by the smoothed profile instead; 8 = never.
    long_halflife : float, default=7.0
        Half-life and window (days) of that smoothed profile.
    long_window : int, default=56
        Half-life and window (days) of that smoothed profile.
    quantiles : tuple of float, default=(0.1, 0.5, 0.9)
        Quantile levels of the day-part intervals.
    quantile_window : int, default=112
        Days of past day-part errors used.
    quantile_min_obs : int, default=28
        Fewest past errors needed for an interval.
    fallback : bool, default=True
        Fill days the model cannot forecast with the persistence ensemble (flagged in output).
    fallback_days : int, default=7
        Days averaged by the persistence ensemble.
    exog_alpha : float, default=200.0
        Ridge penalty of the external block (the native features keep alpha).
    exog_relevance : bool, default=True
        Leave out continuous variables whose day-to-day changes do not track the daily total's.
    exog_min_rho : float, default=0.1
        Relevance threshold (absolute Spearman correlation).
    exog_calendar : bool, default=True
        Add holiday / day-before / day-after / bridge-day flags when holidays are given.
    target_resolution : None, float or 'auto', default=None
        0.1 or 0.001, or 'auto' (inferred from the last 7 days of observations only, at fit and again at
        every update; an explicit value always wins).
    resolution_reconcile : str, default='horizon'
        'day' (round each day on its own), or for comparison 'stream' / 'nearest'.
    resolution_allocation : str, default='shape'
        'shape': the day's units go to the hours closest to the continuous magnitude x shape profile
        (minimum squared distortion; Affogato's only allocation).
    lower_bound : float, default=0.0
        Hard bounds of every hourly value (upper None = unbounded); also applied to the continuous forecast.
    upper_bound : float or None, default=None
        Hard bounds of every hourly value (upper None = unbounded); also applied to the continuous forecast.
    output_dtype : str, default='float64'
        'float64' (default, for every resolution) or 'Int64' (integer resolutions only; nullable pandas
        integers).
    annual_memory : str, default='off'
        'off' (default: the native model, bit-identical), 'auto' (fit establishes, per lead group and
        component, whether the prior-year magnitude and/or shape expert helps on the last
        annual_selection_days; anything that fails stays native) or 'force' (use the weights below as given,
        chosen by you).
    annual_magnitude_weight : float or sequence of 7 floats, default=0.0
        Blend weight of the annual magnitude expert ('force'; a float or 7 per-lead values).
    annual_shape_weight : float or sequence of 7 floats, default=0.0
        Blend weight of the annual shape template ('force'; a float or 7 per-lead values).
    annual_years : int, default=2
        Prior years pooled (recent years weigh more).
    annual_grid : tuple of float, default=(0.15, 0.3, 0.5)
        Candidate weights tried by 'auto' (staged: magnitude first, then shape).
    annual_selection_days : int, default=365
        Days of completed history (before the fit end) the establishment scores.
    annual_min_gain : float, default=0.03
        Magnitude: smallest daily-total gain accepted (0.03 = 3%).
    annual_min_shape_gain : float, default=0.01
        Shape: smallest hourly NMAE gain accepted (the shape cannot change daily totals).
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

    - **Daily total (ridge regression per lead)**: ``alpha``, ``train_window_days``, ``min_train_rows``,
      ``refit_months``, ``use_weekday``, ``use_season``, ``use_history``, ``use_holidays``
    - **Hourly shape**: ``shape_ewma_weight``, ``n_analogues``, ``shape_halflife``, ``analogue_library_days``
    - **Error correction**: ``resid_halflife``, ``resid_window``, ``resid_min_obs``, ``switch_lead``,
      ``long_halflife``, ``long_window``
    - **Uncertainty**: ``quantiles``, ``quantile_window``, ``quantile_min_obs``
    - **Fallback**: ``fallback``, ``fallback_days``
    - **External inputs (used only when fit() is given exog=...; see affogato.exog)**: ``exog_alpha``,
      ``exog_relevance``, ``exog_min_rho``, ``exog_calendar``
    - **Target resolution (see affogato.resolution; off by default)**: ``target_resolution``,
      ``resolution_reconcile``, ``resolution_allocation``, ``lower_bound``, ``upper_bound``, ``output_dtype``
    - **Adaptive annual memory (see affogato.annual; off by default, opt in)**: ``annual_memory``,
      ``annual_magnitude_weight``, ``annual_shape_weight``, ``annual_years``, ``annual_grid``,
      ``annual_selection_days``, ``annual_min_gain``, ``annual_min_shape_gain``, ``annual_max_nmae_loss``,
      ``annual_max_peak_loss``, ``annual_min_days``, ``annual_min_fold_wins``, ``annual_reestablish_months``
    """
    alpha: float = 20.0
    train_window_days: int = 365
    min_train_rows: int = 60
    refit_months: int = 3
    use_weekday: bool = True
    use_season: bool = False
    use_history: bool = True
    use_holidays: bool = False
    shape_ewma_weight: float = 0.0
    n_analogues: int = 20
    shape_halflife: float = 7.0
    analogue_library_days: int = 365
    resid_halflife: float = 14.0
    resid_window: int = 112
    resid_min_obs: int = 7
    switch_lead: int = 8
    long_halflife: float = 7.0
    long_window: int = 56
    quantiles: tuple = (0.1, 0.5, 0.9)
    quantile_window: int = 112
    quantile_min_obs: int = 28
    fallback: bool = True
    fallback_days: int = 7
    exog_alpha: float = 200.0
    exog_relevance: bool = True
    exog_min_rho: float = 0.1
    exog_calendar: bool = True
    target_resolution: object = None
    resolution_reconcile: str = 'horizon'
    resolution_allocation: str = 'shape'
    lower_bound: float = 0.0
    upper_bound: object = None
    output_dtype: str = 'float64'
    annual_memory: str = 'off'
    annual_magnitude_weight: object = 0.0
    annual_shape_weight: object = 0.0
    annual_years: int = 2
    annual_grid: tuple = (0.15, 0.3, 0.5)
    annual_selection_days: int = 365
    annual_min_gain: float = 0.03
    annual_min_shape_gain: float = 0.01
    annual_max_nmae_loss: float = 0.01
    annual_max_peak_loss: float = 0.02
    annual_min_days: int = 60
    annual_min_fold_wins: int = 3
    annual_reestablish_months: int = 12

    def validate(self) -> 'AffogatoConfig':
        """Check every field and normalise sequences to tuples.

        Returns
        -------
        AffogatoConfig
            The configuration itself.

        Raises
        ------
        ValueError
            Listing every invalid field.
        """
        err = []
        pos = ['alpha', 'shape_halflife', 'resid_halflife', 'long_halflife']
        for k in pos:
            if not getattr(self, k) > 0:
                err.append(f'{k} must be > 0')
        ints = dict(train_window_days=30, min_train_rows=10, refit_months=1, n_analogues=1, analogue_library_days=28,
                    resid_window=7, resid_min_obs=1, long_window=7, quantile_window=14, quantile_min_obs=5, fallback_days=1)
        for k, lo in ints.items():
            v = getattr(self, k)
            if not (isinstance(v, int) and not isinstance(v, bool)) or v < lo:
                err.append(f'{k} must be an integer >= {lo}')
        if not 0 <= self.shape_ewma_weight <= 1:
            err.append('shape_ewma_weight must be between 0 and 1')
        if not (isinstance(self.exog_alpha, (int, float)) and self.exog_alpha > 0):
            err.append('exog_alpha must be > 0')
        if not (0 <= self.exog_min_rho < 1):
            err.append('exog_min_rho must be in [0, 1)')
        if not (isinstance(self.switch_lead, int) and 2 <= self.switch_lead <= 8):
            err.append('switch_lead must be an integer from 2 to 8 (8 = never switch)')
        if self.min_train_rows > self.train_window_days:
            err.append('min_train_rows cannot exceed train_window_days')
        q = tuple(self.quantiles)
        if not q or any(not 0 < x < 1 for x in q) or list(q) != sorted(q):
            err.append('quantiles must be increasing values strictly between 0 and 1')
        if not (self.use_weekday or self.use_season or self.use_history or self.use_holidays):
            err.append('switch on at least one of use_weekday, use_season, use_history, use_holidays')
        err += check_resolution(self.target_resolution, self.lower_bound, self.upper_bound)
        if self.resolution_reconcile not in METHODS:
            err.append(f'resolution_reconcile must be one of {METHODS}')
        if self.resolution_allocation not in ('shape',):
            err.append("resolution_allocation must be one of ('shape',)")
        if self.output_dtype not in ('float64', 'Int64'):
            err.append("output_dtype must be 'float64' or 'Int64'")
        elif self.output_dtype == 'Int64' and self.target_resolution is None:
            err.append("output_dtype='Int64' needs an integer target_resolution")
        elif (self.output_dtype == 'Int64' and isinstance(self.target_resolution, (int, float))
              and not float(self.target_resolution).is_integer()):
            err.append("output_dtype='Int64' needs an integer target_resolution (got a fractional increment)")
        if self.annual_memory not in ('off', 'auto', 'force'):
            err.append("annual_memory must be 'off', 'auto' or 'force'")
        for k in ('annual_magnitude_weight', 'annual_shape_weight'):
            w = getattr(self, k)
            ws = [w] if isinstance(w, (int, float)) and not isinstance(w, bool) else list(w) if isinstance(w, (list, tuple)) else None
            if ws is None or not ws or len(ws) > 7 or any(not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in ws):
                err.append(f'{k} must be a weight in [0, 1] or up to 7 per-lead weights')
        if self.annual_memory != 'off' and self.use_season:
            err.append('annual_memory cannot be combined with the sine/cosine season terms (use_season=True)')
        if not (isinstance(self.annual_years, int) and 1 <= self.annual_years <= 5):
            err.append('annual_years must be an integer from 1 to 5')
        g = tuple(self.annual_grid)
        if not g or any(not 0 < x <= 1 for x in g):
            err.append('annual_grid must hold weights in (0, 1]')
        for k, lo in dict(annual_selection_days=90, annual_min_days=14, annual_reestablish_months=1).items():
            v = getattr(self, k)
            if not (isinstance(v, int) and not isinstance(v, bool)) or v < lo:
                err.append(f'{k} must be an integer >= {lo}')
        if not (isinstance(self.annual_min_fold_wins, int) and 1 <= self.annual_min_fold_wins <= 4):
            err.append('annual_min_fold_wins must be an integer from 1 to 4')
        for k in ('annual_min_gain', 'annual_min_shape_gain', 'annual_max_nmae_loss', 'annual_max_peak_loss'):
            if not 0 <= getattr(self, k) < 1:
                err.append(f'{k} must be in [0, 1)')
        if err:
            raise ValueError('invalid Affogato configuration: ' + '; '.join(err))
        self.quantiles = q
        self.annual_grid = g
        for k in ('annual_magnitude_weight', 'annual_shape_weight'):
            if isinstance(getattr(self, k), list):
                setattr(self, k, tuple(getattr(self, k)))
        return self

    @classmethod
    def from_preset(cls, preset='default', **overrides) -> 'AffogatoConfig':
        """Configuration of a preset with optional overrides.

        Parameters
        ----------
        preset : str, default='default'
            Name of a preset in ``PRESETS``.
        **overrides
            Fields that replace the preset's values.

        Returns
        -------
        AffogatoConfig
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
        d['quantiles'] = list(d['quantiles'])
        d['annual_grid'] = list(d['annual_grid'])
        for k in ('annual_magnitude_weight', 'annual_shape_weight'):
            if isinstance(d[k], tuple):
                d[k] = list(d[k])
        return d

    def to_json(self) -> str:
        """Configuration as a JSON string (sorted keys), as stored by ``save``.

        Returns
        -------
        str
        """
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)

    @classmethod
    def from_dict(cls, d) -> 'AffogatoConfig':
        """Configuration from a dict as produced by :meth:`to_dict`.

        Parameters
        ----------
        d : dict
            Field values; lists are accepted for sequence fields.

        Returns
        -------
        AffogatoConfig
            The validated configuration.
        """
        d = dict(d)
        for k in ('quantiles', 'annual_grid', 'annual_magnitude_weight', 'annual_shape_weight'):
            if isinstance(d.get(k), list):
                d[k] = tuple(d[k])
        return cls(**d).validate()
