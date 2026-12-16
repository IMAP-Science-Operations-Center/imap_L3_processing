from imap_processing.quality_flags import CommonFlags, FlagNameMixin, SWAPIFlags


class SwapiL3Flags(FlagNameMixin):
    NONE = CommonFlags.NONE
    BAD_FIT = 2**2
    FIT_ERROR = 2**3
    PRELIMINARY_MAG = 2**4
    INST_STATE_OFF_NOMINAL = 2**5
    PREDICTIVE_EPHEMERIS = 2**15

SWEEP_INVALIDATING_L1A_FLAGS = int(SWAPIFlags.MACRO_RUNNING)

INST_STATE_OFF_NOMINAL_L1A_FLAGS = int(
    SWAPIFlags.PCEM_RATE_MITIGATION_ST | SWAPIFlags.SCEM_RATE_MITIGATION_ST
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
