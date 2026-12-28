"""Data contracts and provenance safety checks; never silently coerce types."""

from collections.abc import Mapping, Sequence
import numpy as np
import pandas as pd


def numeric(s):
    return pd.api.types.is_numeric_dtype(s) and (not pd.api.types.is_bool_dtype(s))


def finite(s):
    return s.to_numpy(dtype=float, na_value=np.nan)


def missing(s):
    return ~np.isfinite(finite(s)) if numeric(s) else s.isna().to_numpy()


def cat(s):
    return s.astype("string")


def datetime_values(s, name, *, errors="raise"):
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        raise ValueError(f"{name}: timestamps must be datetime or ISO strings, not numeric epochs")
    try:
        return pd.to_datetime(s, errors=errors, utc=True, format="mixed")
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid timestamp column {name}") from e


def validate_scalar(s, name, *, label=False):
    if (
        pd.api.types.is_complex_dtype(s)
        or pd.api.types.is_timedelta64_dtype(s)
        or pd.api.types.is_datetime64_any_dtype(s)
    ):
        raise ValueError(f"{name}: unsupported feature/target dtype; convert explicitly or declare metadata")
    if numeric(s):
        if pd.api.types.is_integer_dtype(s) and (s.dropna().gt(2**53).any() or s.dropna().lt(-(2**53)).any()):
            raise ValueError(f"{name}: integer exceeds exact binary64 range; explicitly rescale or declare metadata")
        return
    vals = s.dropna()
    if len(vals):
        types = {type(v).__name__ for v in vals}
        if not all((isinstance(v, (str, bool, np.bool_)) for v in vals)) or len(types) > 1:
            raise ValueError(f"{name}: categorical values must use a homogeneous string or boolean dtype")


def mapping(v, name):
    if v is None:
        return {}
    if not isinstance(v, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(v)


def names(v, name):
    if isinstance(v, (str, bytes)) or not isinstance(v, (Sequence, np.ndarray, pd.Index)):
        raise ValueError(f"{name} must be a sequence of column names")
    z = list(v)
    if any((not isinstance(i, str) or not i for i in z)) or len(set(z)) != len(z):
        raise ValueError(f"invalid {name}")
    return z


def validate_availability(a, features, time_cols, df, origin, label):
    out = mapping(a, label)
    for key, s in out.items():
        if key not in features:
            raise ValueError(f"{label}: {key} is not a feature")
        if not isinstance(s, Mapping) or not set(s) <= {"available_at", "post_outcome"} or (not s):
            raise ValueError(f"{label}: invalid declaration for {key}")
        if "post_outcome" in s and (not isinstance(s["post_outcome"], (bool, np.bool_))):
            raise ValueError("post_outcome must be boolean")
        if "available_at" in s:
            v = s["available_at"]
            if not isinstance(v, str) or v not in time_cols or origin is None:
                raise ValueError(f"{label}: {key} needs a valid available_at column and prediction origin")
            datetime_values(df[v], v, errors="coerce")
    return out


def check_availability(df, features, declarations, origin_values):
    """All observed features reported, including unknown ones; no implicit clearance."""
    rows = []
    for n in features:
        spec = declarations.get(n, {})
        present = ~missing(df[n])
        known = np.zeros(len(df), bool)
        late = known.copy()
        if "available_at" in spec:
            t = datetime_values(df[spec["available_at"]], spec["available_at"], errors="coerce")
            known = present & t.notna().to_numpy() & origin_values.notna().to_numpy()
            late = known & (t > origin_values).to_numpy()
        post = bool(spec.get("post_outcome", False))
        rows.append(
            dict(
                feature=n,
                checked=int(known.sum()),
                late=int(late.sum()),
                unknown=int((present & ~known).sum()),
                post_outcome=post,
                provenance_status="unsafe"
                if post or late.any()
                else "unknown"
                if (present & ~known).any()
                else "checked"
                if known.any()
                else "no_values",
            )
        )
    return rows
