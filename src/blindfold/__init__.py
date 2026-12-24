"""Blindfold: metadata-only agents that keep a multi-platform ETL healthy.

The agents never read rows. They see schemas, contracts, statistics, check
results and table history, and they change the pipeline only through a fixed,
typed, audited operation catalog (see ``blindfold.ops``).
"""

__version__ = "0.1.0"
