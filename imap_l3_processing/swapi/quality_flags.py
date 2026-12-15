from imap_processing.quality_flags import CommonFlags, FlagNameMixin, SWAPIFlags


class SwapiL3Flags(FlagNameMixin):
    NONE = CommonFlags.NONE
    BAD_FIT = 2**2
    FIT_ERROR = 2**3
    PRELIMINARY_MAG = 2**4
    INST_STATE_OFF_NOMINAL = 2**5
    PREDICTIVE_EPHEMERIS = 2**15

# TODO import these from imap_processing.
class SwapiL1aFlags(FlagNameMixin):
    NONE = CommonFlags.NONE
    PCEM_RATE_MITIGATION_ST = 2**15
    SCEM_RATE_MITIGATION_ST = 2**16
    MACRO_RUNNING = 2**17


SWEEP_INVALIDATING_L1A_FLAGS = int(SwapiL1aFlags.MACRO_RUNNING)

INST_STATE_OFF_NOMINAL_L1A_FLAGS = int(
    SwapiL1aFlags.PCEM_RATE_MITIGATION_ST | SwapiL1aFlags.SCEM_RATE_MITIGATION_ST
) | int(
    SWAPIFlags.OVR_T_ST
    | SWAPIFlags.UND_T_ST
    | SWAPIFlags.PCEM_CNT_ST
    | SWAPIFlags.SCEM_CNT_ST
    | SWAPIFlags.PCEM_V_ST
    | SWAPIFlags.PCEM_I_ST
    | SWAPIFlags.PCEM_INT_ST
    | SWAPIFlags.SCEM_V_ST
    | SWAPIFlags.SCEM_I_ST
    | SWAPIFlags.SCEM_INT_ST
)
