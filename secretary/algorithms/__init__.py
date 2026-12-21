from .blind_trust import BlindTrust
from .dynkin import Dynkin
from .fujii_yoshida import FujiiYoshida, FujiiYoshidaRefined
from .karisani import Karisani
from .prophet import Prophet, median_of_max
from .prophet_variants import HalfEmax, ProphetSecretaryEHLM, ProphetSecretarySingle, RobustProphet
from .predicted_prior import PredictedPriorMaxProb
from .ordinal_class import OrdinalClassRule


def learning_augmented():
    """The plug-ins that use point predictions, with their published parameters."""
    return [Dynkin(), BlindTrust(), FujiiYoshida(), FujiiYoshidaRefined(),
            Karisani.rosp(), Karisani.cosp()]


def prophet_rules():
    """Distribution-based plug-ins (scored as E[ALG]/E[max], a stochastic benchmark)."""
    return [Prophet(), HalfEmax(), ProphetSecretarySingle(), ProphetSecretaryEHLM()]
