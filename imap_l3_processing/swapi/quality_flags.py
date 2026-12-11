from imap_processing.quality_flags import CommonFlags, FlagNameMixin


class SwapiL3Flags(FlagNameMixin):
    NONE = CommonFlags.NONE
    BAD_FIT = 2**2
    FIT_ERROR = 2**3
    PRELIMINARY_MAG = 2**4
    PREDICTIVE_EPHEMERIS = 2**15

# TODO import these from imap_processing.quality_flags once the new SWAPI L1a flags
#  are merged into that file
class SwapiL1aFlags(FlagNameMixin):
    NONE = CommonFlags.NONE
    PCEM_RATE_MITIGATION_ST = 2 ** 15
    SCEM_RATE_MITIGATION_ST = 2 ** 16
    MACRO_RUNNING = 2 ** 17


SWEEP_INVALIDATING_L1A_FLAGS = (
    SwapiL1aFlags.PCEM_RATE_MITIGATION_ST
    | SwapiL1aFlags.SCEM_RATE_MITIGATION_ST
    | SwapiL1aFlags.MACRO_RUNNING
)
