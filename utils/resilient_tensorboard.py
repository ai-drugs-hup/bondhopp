"""A TensorBoard logger that survives transient filesystem I/O errors on the event file.

On the first OSError from the TensorBoard writer, this logger logs the failure once at ERROR and disables
further TensorBoard writes while allowing training and CSV logging to continue. Non-I/O exceptions still propagate.
"""
import logging

from pytorch_lightning.loggers import TensorBoardLogger

LOG = logging.getLogger(__name__)


def _is_io_failure(exc):
    """True if `exc`, or anything it was raised from, is an OSError (Lightning wraps them in a ValueError)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, OSError):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


class ResilientTensorBoardLogger(TensorBoardLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.disabled = False

    def _guarded(self, what, call, *args, **kwargs):
        if self.disabled:
            return None
        try:
            return call(*args, **kwargs)
        except Exception as exc:
            if not _is_io_failure(exc):
                raise
            self.disabled = True
            LOG.error("TensorBoard %s failed with an I/O error (%r); TensorBoard logging is switched off for the "
                      "rest of this run. The CSV loggers keep recording.", what, exc.__cause__ or exc)
            return None

    def log_metrics(self, *args, **kwargs):
        return self._guarded("log_metrics", super().log_metrics, *args, **kwargs)

    def log_hyperparams(self, *args, **kwargs):
        return self._guarded("log_hyperparams", super().log_hyperparams, *args, **kwargs)

    def save(self):
        return self._guarded("save", super().save)

    def finalize(self, *args, **kwargs):
        return self._guarded("finalize", super().finalize, *args, **kwargs)
