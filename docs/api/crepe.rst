caramelab.crepe
===============

.. module:: caramelab.crepe

.. autoclass:: caramelab.crepe.Crepe
   :members: fit, update, predict, predict_scenarios, predict_peak, predict_bundle, forecast_diagnostics, exog_diagnostics, describe_series, annual_report, save, load, get_params, set_params

.. autoclass:: caramelab.crepe.CrepeConfig
   :members: from_preset, validate, to_dict, to_json, from_dict

.. autofunction:: caramelab.crepe.forecast_many

.. autoclass:: caramelab.crepe.ForecastBundle

.. autofunction:: caramelab.crepe.weighted_scenario_bounds

Exceptions
----------

.. autoexception:: caramelab.crepe.InputError

.. autoexception:: caramelab.crepe.NotFittedError
