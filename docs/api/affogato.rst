caramelab.affogato
==================

.. module:: caramelab.affogato

.. autoclass:: caramelab.affogato.Affogato
   :members: fit, update, predict, predict_quantiles, predict_peak, predict_bundle, forecast_diagnostics, exog_diagnostics, describe_series, annual_report, save, load, get_params, set_params

.. autoclass:: caramelab.affogato.AffogatoConfig
   :members: from_preset, validate, to_dict, to_json, from_dict

.. autofunction:: caramelab.affogato.forecast_many

.. autoclass:: caramelab.affogato.ForecastBundle

Exceptions
----------

.. autoexception:: caramelab.affogato.InputError

.. autoexception:: caramelab.affogato.NotFittedError
