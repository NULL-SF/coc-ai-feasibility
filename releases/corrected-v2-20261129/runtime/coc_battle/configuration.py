"""Scenario authoring without importing visualization or starting Android.

The returned audit is partial: known bounds are enforced, complete native
layout legality is not yet recovered. Never infer official legality from it.
"""
from ._legacy import NATIVE
from defense_configuration import inspect as inspect_defense
from defense_configuration import edit as edit_defense
from full_configuration import prepare as full_configuration, choices as full_configuration_options
from level_configuration import prepare as input_configuration, configuration_choices as input_configuration_options

__all__ = ['inspect_defense', 'edit_defense', 'input_configuration', 'input_configuration_options', 'full_configuration', 'full_configuration_options']
